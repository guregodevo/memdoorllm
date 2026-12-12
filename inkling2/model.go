package inkling2

import (
	"container/list"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"sort"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

const prefix = "model.language_model."

// Model is the Inkling 2 text stack.
type Model struct {
	Cfg       Config
	Embed     *qwen.QuantEmbedding
	EmbedNorm *qwen.RMSNorm
	Layers    []*Layer
	// MessageQueryT are the looped layers' queries into the pass before:
	// one [hidden, 4] per core layer.
	MessageQueryT []engine.Tensor
	FinalQueryT   engine.Tensor
	Norm          *qwen.RMSNorm
	Head          projection

	// draft is the draft head, nil without one: with it a session's caches
	// end with a DraftCache and its decoding is speculative.
	draft *Draft

	// images are the rows that stand in for the image tokens of the prompt
	// being read, and imageAt the positions of those tokens, in order.
	images  engine.Tensor
	imageAt []int

	c *ctx
}

// SetImages gives the rows [n, hidden] to read in place of the embeddings
// of the tokens at positions (ascending, n of them) of the prompts read
// from now on; nil rows clears them. The rows live until the next call.
// messageMix is MEMDOORLLM_INKLING_MESSAGE_MIX=1 (a default for Inkling 2 on
// CUDA, finding 207): a looped layer's message
// is depthAttentionRMS of the pass before's bank and final state, the mix
// llama.cpp builds (src/models/inkling2-loop.cpp, mix(bank, bank_out,
// msg_query)) and ggml-cuda runs as one kernel, not depthAttention of the
// state normed apart: on a prompt, a product, adds and a concat a query.
func messageMix() bool { return envvar.Getenv("MEMDOORLLM_INKLING_MESSAGE_MIX") == "1" }

func (m *Model) SetImages(rows engine.Tensor, positions []int) {
	sw, _ := m.c.Backend.(engine.Sweeper)
	if sw != nil && m.images != nil {
		sw.Unpin(m.images)
	}
	m.images, m.imageAt = rows, positions
	if sw != nil && rows != nil {
		sw.Pin(rows)
	}
}

// splice replaces, in the embeddings h of the tokens at pos.., the rows of
// the image tokens.
func (m *Model) splice(h engine.Tensor, pos, L int) engine.Tensor {
	c := m.c
	first := sort.SearchInts(m.imageAt, pos)
	if m.images == nil || first == len(m.imageAt) || m.imageAt[first] >= pos+L {
		return h
	}
	var out engine.Tensor
	add := func(piece engine.Tensor) {
		if out == nil {
			out = piece
		} else {
			out = c.Concat(out, piece, 1)
		}
	}
	at := 0 // tokens of h already placed
	for k := first; k < len(m.imageAt) && m.imageAt[k] < pos+L; {
		run := k
		for run+1 < len(m.imageAt) && m.imageAt[run+1] == m.imageAt[run]+1 && m.imageAt[run+1] < pos+L {
			run++
		}
		i := m.imageAt[k] - pos
		if i > at {
			add(c.Slice(h, 1, at, i))
		}
		n := run - k + 1
		add(c.model(c.Reshape(c.Slice(m.images, 0, k, k+n), 1, n, m.Cfg.Hidden)))
		at, k = i+n, run+1
	}
	if at < L {
		add(c.Slice(h, 1, at, L))
	}
	return out
}

// LoadModel loads the text stack. The backend must have engine.LoopOps.
func LoadModel(b engine.Backend, st *safetensors.File, cfg Config) (*Model, error) {
	ops, ok := b.(engine.LoopOps)
	if !ok {
		return nil, fmt.Errorf("%s needs operations this backend does not have; it runs on MLX (Apple Silicon)", cfg.ModelType)
	}
	if _, _, err := st.Info("language_model.model.embed_norm.weight"); err == nil {
		cfg.AltLayout = true
	}
	names := loader{st: st, cfg: cfg}
	dt, _, err := st.Info(names.name(prefix + "embed_norm.weight"))
	if err != nil {
		return nil, err
	}
	c := &ctx{Backend: b, ops: ops, ones: map[int]engine.Tensor{}}
	switch dt {
	case "F32":
		c.dtype = engine.F32
	case "F16":
		c.dtype = engine.F16
	case "BF16":
		c.dtype = engine.BF16
	default:
		return nil, fmt.Errorf("embed_norm.weight is %s, not a float", dt)
	}
	if c.rel, _ = b.(engine.RelAttention); c.rel != nil {
		// Such a backend computes in float32 whatever the checkpoint holds:
		// a cast to the checkpoint's dtype and back is two copies a use.
		c.dtype = engine.F32
		if rowsOn() {
			c.rows, _ = b.(engine.RelRows)
		}
	}
	c.scaled, _ = b.(engine.ScaledExperts)
	c.one = b.FromFloats([]float32{1}, 1)
	if cfg.StreamExperts {
		c.experts = &expertCache{budget: cfg.ExpertCacheBytes, lru: list.New()}
	}
	for _, n := range []int{cfg.Hidden, cfg.HeadDim, cfg.SWAHeadDim} {
		if c.ones[n] == nil {
			ones := make([]float32, n)
			for i := range ones {
				ones[i] = 1
			}
			c.ones[n] = b.FromFloats(ones, n)
		}
	}

	m := &Model{Cfg: cfg, c: c}
	ld := loader{c: c, st: st, cfg: cfg}
	if m.Embed, err = qwen.LoadQuantEmbedding(b, st, ld.name(prefix+"embed_tokens"), cfg.GroupSize, ld.bits(prefix+"embed_tokens")); err != nil {
		return nil, err
	}
	m.EmbedNorm = ld.norm(prefix + "embed_norm")
	m.Norm = ld.norm(prefix + "norm")
	m.FinalQueryT = ld.queries(prefix + "final_input.query")
	m.Head = ld.linear("lm_head")
	if core := cfg.CoreEnd - cfg.CoreStart; core > 0 && cfg.Passes > 1 {
		all := ld.f32(prefix + "message_input.query") // [core, 4, hidden]
		for i := 0; i < core && all != nil; i++ {
			q := c.Reshape(c.Slice(all, 0, i, i+1), 4, cfg.Hidden)
			m.MessageQueryT = append(m.MessageQueryT, c.Transpose(q, 1, 0))
		}
	}
	if ld.err != nil {
		return nil, ld.err
	}
	m.Layers = make([]*Layer, cfg.Layers)
	for i := range m.Layers {
		if m.Layers[i], err = loadLayer(c, st, i, cfg); err != nil {
			return nil, err
		}
	}
	if c.rel != nil {
		// The weights the load computed (a transpose, a cast) are computed
		// now: the backend makes what it needs of a weight once, from its
		// values.
		b.Eval()
	}
	return m, nil
}

// hidden runs the decoder on L tokens at positions pos.. and returns the
// state the head reads, [1, L, hidden] in the model dtype. caches has one
// VisitCache per layer visit, in the order of the visits. trace, when set,
// sees the output of every visit.
func (m *Model) hidden(ids engine.Tensor, L, pos int, caches []qwen.LayerCache, trace func(visit int, h engine.Tensor)) engine.Tensor {
	return m.hiddenRows(ids, L, []int{pos}, [][]qwen.LayerCache{caches}, trace)
}

// hiddenRows is hidden for a forward of several conversations: with one,
// its L tokens at pos[0]..; with B, ids holds one token of each,
// conversation j at position pos[j] on caches[j], and the state returned
// is [1, B, hidden], conversation j's at j. Every token-wise part of the
// model (the embedding, the norms, the projections, the depth attentions,
// the gates, the experts) reads the B tokens at once; the attention and
// the short convolutions read each conversation's own caches. A forward
// of several conversations reads no images and feeds no draft head.
func (m *Model) hiddenRows(ids engine.Tensor, L int, pos []int, caches [][]qwen.LayerCache, trace func(visit int, h engine.Tensor)) engine.Tensor {
	c, cfg := m.c, m.Cfg
	c.stacks = nil
	defer func() { c.stacks = nil }()
	rows := len(caches)
	masks := make([]*maskMaker, rows)
	for j := range masks {
		masks[j] = &maskMaker{c: c, cfg: cfg}
	}
	h := m.EmbedNorm.Forward(c, c.Reshape(m.Embed.Forward(c, ids), 1, L, cfg.Hidden))
	if rows == 1 {
		h = m.splice(h, pos[0], L)
	}
	if trace != nil {
		trace(-1, h)
	}

	// The draft head reads the model's state entering some visits, and the
	// final one.
	var dc *DraftCache
	var taps []engine.Tensor
	if m.draft != nil && rows == 1 && len(caches[0]) == cfg.Visits()+1 {
		dc, _ = caches[0][cfg.Visits()].(*DraftCache)
	}
	tap := func(visit int, h engine.Tensor) {
		if dc == nil {
			return
		}
		for _, t := range m.draft.Cfg.Targets {
			if t == visit {
				taps = append(taps, h)
			}
		}
	}

	visit := 0
	var blocks []engine.Tensor
	run := func(from, to int, bank []engine.Tensor, last, lastNormed engine.Tensor) {
		for i := from; i < to; i++ {
			var messages engine.Tensor
			if last != nil {
				if messageMix() {
					messages = c.depthAttentionRMS(bank, last, m.MessageQueryT[i-from])
				} else {
					messages = c.depthAttention(bank, lastNormed, m.MessageQueryT[i-from])
				}
			}
			tap(visit, h)
			vcs := make([]*VisitCache, rows)
			for j := range vcs {
				vcs[j] = caches[j][visit].(*VisitCache)
			}
			h, blocks = m.Layers[i].forwardRows(c, h, blocks, vcs, pos, messages, masks)
			if trace != nil {
				trace(visit, h)
			}
			visit++
		}
	}

	run(0, cfg.CoreStart, nil, nil, nil)
	// Every pass starts from the prelude's output. From the second on, each
	// core layer also reads a message: its own mix of the blocks the pass
	// before closed inside the core and of that pass's final state.
	preH, preBlocks := h, blocks
	for pass := 0; pass < cfg.Passes; pass++ {
		var bank []engine.Tensor
		var last, lastNormed engine.Tensor
		if pass > 0 {
			if from := len(preBlocks) + 1; from < len(blocks) {
				bank = blocks[from:]
			}
			last = c.f32(h)
			if !messageMix() {
				lastNormed = c.rms(last, defaultEps)
			}
			h, blocks = preH, preBlocks
		}
		run(cfg.CoreStart, cfg.CoreEnd, bank, last, lastNormed)
	}
	run(cfg.CoreEnd, cfg.Layers, nil, nil, nil)

	out := c.pick(c.depthAttentionRMS(blocks, c.f32(h), m.FinalQueryT), 0)
	final := c.model(m.Norm.Forward(c, out))
	tap(visit, final)
	if dc != nil && len(taps) == len(m.draft.Cfg.Targets) {
		states := taps[0]
		for _, t := range taps[1:] {
			states = c.Concat(states, t, 2)
		}
		dc.record(c, states)
	}
	return final
}

// logits is the head: the softly capped scores of the real vocabulary.
// PrefillRows reads the prompts of several conversations, none of which
// holds a token, in one forward (qwen.RowsPrefiller): each prompt padded at
// its end to the longest with its last token, which no token of the prompt
// reads; each conversation's caches keep its own tokens (ctx.lens). 20
// prompts of 150 tokens were read in 686 ms together against 2,015 one at
// a time (RTX 5090). False, nothing read, for one prompt, a cache that
// holds tokens, or a backend without RelAttention.
func (m *Model) PrefillRows(b engine.Backend, caches [][]qwen.LayerCache, prompts [][]int32) bool {
	c := m.c
	B := len(prompts)
	if B < 2 || c.rel == nil || len(caches) != B {
		return false
	}
	n := 0
	for j, p := range prompts {
		if len(p) == 0 || len(caches[j]) != m.Cfg.Visits() {
			return false
		}
		for _, x := range caches[j] {
			if v, ok := x.(*VisitCache); !ok || v.steps > 0 || v.K != nil || v.lent != nil {
				return false
			}
		}
		n = max(n, len(p))
	}
	ids := make([]int32, 0, B*n)
	lens := make([]int, B)
	for j, p := range prompts {
		ids = append(ids, p...)
		for range n - len(p) {
			ids = append(ids, p[len(p)-1])
		}
		lens[j] = len(p)
	}
	c.lens = lens
	defer func() { c.lens = nil }()
	m.hiddenRows(c.FromInt32(ids, B*n), B*n, make([]int, B), caches, nil)
	var ts []engine.Tensor
	for _, cs := range caches {
		for _, x := range cs {
			v := x.(*VisitCache)
			v.last = nil // a pass of n padded tokens, not this conversation's
			ts = append(ts, v.K, v.V)
			for _, w := range v.Conv {
				if w != nil {
					ts = append(ts, w)
				}
			}
		}
	}
	b.Eval(ts...)
	return true
}

// PrefillTurns reads the next tokens of several conversations that hold
// tokens, as many of each, in one forward (qwen.TurnsPrefiller):
// conversation j's at position pos[j] on caches[j]. The token-wise parts
// of the model read every conversation's tokens at once; the attention
// and the short convolutions each conversation's own caches, as a forward
// of one. False, nothing read, for one conversation, tokens of different
// counts, a cache lent to a batch, or a backend without RelAttention.
func (m *Model) PrefillTurns(b engine.Backend, caches [][]qwen.LayerCache, tokens [][]int32, pos []int) bool {
	c := m.c
	B := len(tokens)
	if B < 2 || c.rel == nil || len(caches) != B || len(pos) != B {
		return false
	}
	n := len(tokens[0])
	for j, t := range tokens {
		if len(t) != n || n == 0 || len(caches[j]) != m.Cfg.Visits() {
			return false
		}
		for _, x := range caches[j] {
			if v, ok := x.(*VisitCache); !ok || v.lent != nil || v.steps != pos[j] {
				return false
			}
		}
	}
	ids := make([]int32, 0, B*n)
	for _, t := range tokens {
		ids = append(ids, t...)
	}
	m.hiddenRows(c.FromInt32(ids, B*n), B*n, pos, caches, nil)
	var ts []engine.Tensor
	for _, cs := range caches {
		for _, x := range cs {
			v := x.(*VisitCache)
			ts = append(ts, v.K, v.V)
			for _, w := range v.Conv {
				if w != nil {
					ts = append(ts, w)
				}
			}
		}
	}
	b.Eval(ts...)
	return true
}

var _ qwen.RowsPrefiller = (*Model)(nil)
var _ qwen.TurnsPrefiller = (*Model)(nil)

var _ qwen.CacheKeeper = (*BatchDecoder)(nil)

func (m *Model) logits(h engine.Tensor) engine.Tensor {
	c := m.c
	out := c.f32(m.Head.Forward(c, h))
	if cap := m.Cfg.HeadCap; cap > 0 {
		out = c.ScalarMul(c.Tanh(c.ScalarMul(out, 1/cap)), cap)
	}
	return c.Slice(out, 2, 0, m.Cfg.UnpaddedVocab)
}

// forwardAllT is forwardCachedT for every position: [1, seqLen, vocab].
func (m *Model) forwardAllT(_ engine.Backend, ids engine.Tensor, seqLen, offset int, caches []qwen.LayerCache) engine.Tensor {
	return m.logits(m.hidden(ids, seqLen, offset, caches, nil))
}

// forwardCachedT is the session's ForwardFunc: the logits [1, 1, vocab] of
// the last of seqLen tokens.
func (m *Model) forwardCachedT(_ engine.Backend, ids engine.Tensor, seqLen, offset int, caches []qwen.LayerCache) engine.Tensor {
	h := m.hidden(ids, seqLen, offset, caches, nil)
	return m.logits(m.c.Slice(h, 1, seqLen-1, seqLen))
}

func (m *Model) newCaches() []qwen.LayerCache {
	caches := make([]qwen.LayerCache, m.Cfg.Visits())
	for i := range caches {
		caches[i] = &VisitCache{rel: m.c.rel}
	}
	return caches
}

// NewSession returns a session on the shared generate loop, with one cache
// per layer visit.
func (m *Model) NewSession() *qwen.Session { return m.newSession(m.draft != nil) }

// NewBatchSession is NewSession without the draft head, for a session that
// decodes in a batch (BatchDecoder): a step of several conversations reads
// one token of each and feeds no draft cache.
func (m *Model) NewBatchSession() *qwen.Session { return m.newSession(false) }

// newSession is a session on the shared generate loop, speculative with
// draft.
func (m *Model) newSession(draft bool) *qwen.Session {
	// With the experts on disk a chunk of prompt reads the union of its
	// tokens' experts for every visit; one token at a time reads 8.
	chunk := 0
	if m.Cfg.StreamExperts {
		chunk = 1
	}
	s := &qwen.Session{
		PrefillChunk: chunk,
		NLayers:      m.Cfg.Visits(),
		Vocab:        m.Cfg.UnpaddedVocab,
		Forward:      m.forwardCachedT,
		NewCache:     func(int) qwen.LayerCache { return &VisitCache{rel: m.c.rel} },
	}
	if rel := m.c.rel; rel != nil && chunk == 0 {
		s.ChunkFor = func(tokens int) int {
			return rel.PrefillFit(m.chunkBytes(), m.chunkContextBytes(), m.cachedBytes(), tokens)
		}
	}
	if draft {
		visits := m.Cfg.Visits()
		s.NLayers = visits + 1
		s.NewCache = func(i int) qwen.LayerCache {
			if i == visits {
				return &DraftCache{}
			}
			return &VisitCache{rel: m.c.rel}
		}
		s.Speculator, s.ForwardAll = m.draft, m.forwardAllT
	}
	return s
}

// chunkBytes is what a prompt chunk's forward holds for each of its tokens:
// the routed experts' activations at their widest (TopK rows of twice the
// intermediate size, a dozen such tensors through the MLP) and the states
// the pass keeps to its end (the block outputs and the streams, two
// hundred of hidden floats): 2.6 MiB on the published model. On an RTX
// 5000 Ada with 8 GB free a 3.2k-token prompt fit at 1,024 by this count
// and ran out of room at 2,048 (2026-11-27).
func (m *Model) chunkBytes() int64 {
	cfg := m.Cfg
	return 4 * int64(12*cfg.TopK*2*cfg.Intermediate+200*cfg.Hidden)
}

// chunkContextBytes is what a chunk token holds for each token of the
// context: its row of the attention's distances and of its mask. The
// scores themselves the backend bounds, taking the queries in pieces.
func (m *Model) chunkContextBytes() int64 { return 8 }

// cachedBytes is what a token of the context keeps in the caches of a
// backend that keeps every layer's keys and values whole, in f16.
func (m *Model) cachedBytes() int64 {
	cfg := m.Cfg
	return int64(cfg.Visits()) * 2 * 2 * int64(max(cfg.KVHeads*cfg.HeadDim, cfg.SWAKVHeads*cfg.SWAHeadDim))
}

// Warm runs one token through the model and drops it, once the weights
// are pinned: a backend that repacks a weight at its first use (ggml: the
// quantized projections, the experts, what it makes of a weight once) does
// all of it now, at the load, where the first request paid for it (15 s on
// the published 4-bit model) and counted its prefill window on memory the
// repacks then took. Nothing on a backend without those repacks, or with
// the experts read from disk.
func (m *Model) Warm() {
	if m.c.rel == nil || m.Cfg.StreamExperts {
		return
	}
	b := m.c.Backend
	b.Floats(m.logits(m.hidden(b.FromInt32([]int32{0}, 1), 1, 0, m.newCaches(), nil)))
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Sweep()
	}
}

// WarmRows reads two prompts of tokens/2 together and drops them, on a
// device: ggml-cuda's memory pool, which flash attention and the quantized
// matmuls take their scratch from, grows to a prompt read's peak now and
// keeps it (it is never unmapped). Grown later, on a full device, the pool
// cannot fail softly as a graph's buffers do: ggml aborts the process. A
// burst of 40 prompts then 16 agents grew it 6 times after the load (4 to
// 32 MiB, Inkling 2 Mini on an RTX 5090) and aborted 2 runs in 7; read at
// the load at the prompt budget, it grew 0 times. vLLM reads a forward of
// max_num_batched_tokens at its start for the same reason (profile_run).
// Nothing on the CPU, or where PrefillRows reads nothing.
func (m *Model) WarmRows(tokens int) {
	b := m.c.Backend
	if dm, ok := b.(engine.DeviceMemory); !ok || dm.DeviceFree() < 0 || m.c.rel == nil || m.Cfg.StreamExperts || tokens < 2 {
		return
	}
	caches := [][]qwen.LayerCache{m.newCaches(), m.newCaches()}
	prompts := [][]int32{make([]int32, tokens/2), make([]int32, tokens/2)}
	m.PrefillRows(b, caches, prompts)
	for _, cs := range caches {
		for _, x := range cs {
			x.Truncate(b, 0)
		}
	}
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Sweep()
	}
}

// ExpertIO is what reading experts from disk has cost so far: bytes read
// and the time spent waiting for them. Zero when the experts are resident.
func (m *Model) ExpertIO() (bytes int64, dur time.Duration) {
	var nanos int64
	for _, l := range m.Layers {
		for _, e := range l.MLP.stacks() {
			bytes += e.readBytes
			nanos += e.readNanos
		}
	}
	return bytes, time.Duration(nanos)
}

// ExpertCache is how the cache of streamed experts has served: the experts
// found on the device, the ones read from disk, and the bytes it holds.
func (m *Model) ExpertCache() (hits, misses, bytes int64) {
	if m.c.experts == nil {
		return 0, 0, 0
	}
	return m.c.experts.hits, m.c.experts.misses, m.c.experts.bytes
}
