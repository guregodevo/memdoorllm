package qwen4

import (
	"fmt"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Layer is one decoder layer on the streams h [1, S, HC*d]: the n-gram
// embedding where the config adds one, then the delta net or the attention
// on a mix of the streams, its output added back into each, then the same
// for the experts.
type Layer struct {
	PLE    *PLE
	AttnHC *GatedResidual
	Linear *qwen35.GatedDeltaNet // set on linear-attention layers
	Attn   *Attention            // set on full-attention layers
	MLPHC  *GatedResidual
	MLP    *MoE
}

// Model is Qwen4's text stack. There is no final norm: the last
// hyper-connection norms the streams as it mixes them.
type Model struct {
	Embed   *qwen.QuantEmbedding
	Layers  []*Layer
	Mixer   *GatedResidual
	LMHead  *qwen.QuantLinear
	Cfg     Config
	Experts *qwen.ExpertStore

	// A conversation's caches (cache.go): kinds[i] is what cache i holds,
	// the layers' first; idxAt, tailAt and histAt are, by layer, where its
	// indexer's keys, its convolution's tail and its tokens are.
	kinds                 []cacheKind
	of                    []int // the layer a cache past the layers' belongs to
	idxAt, tailAt, histAt map[int]int
}

// layout lists a conversation's caches.
func (m *Model) layout() {
	m.idxAt, m.tailAt, m.histAt = map[int]int{}, map[int]int{}, map[int]int{}
	m.kinds, m.of = make([]cacheKind, len(m.Layers)), make([]int, len(m.Layers))
	add := func(k cacheKind, layer int) int {
		m.kinds, m.of = append(m.kinds, k), append(m.of, layer)
		return len(m.kinds) - 1
	}
	for i, l := range m.Layers {
		m.of[i] = i
		if l.Attn != nil {
			m.idxAt[i] = add(kindIdx, i)
		}
	}
	for i, l := range m.Layers {
		if l.PLE != nil {
			m.tailAt[i], m.histAt[i] = add(kindTail, i), add(kindHist, i)
		}
	}
}

// LoadModel loads the text stack of an MLX conversion in the text-only
// layout (model.*, lm_head.*: mlx-community/Qwen4-35B-A3B-4bit-text).
func LoadModel(b engine.Backend, st *safetensors.File, cfg Config) (*Model, error) {
	// Its attention and n-gram embedding need them (engine.LoopOps): refused
	// here, not at the first forward.
	if _, ok := b.(engine.LoopOps); !ok {
		return nil, fmt.Errorf("qwen4: the backend has no Sqrt, Div and Minimum (engine.LoopOps)")
	}
	if _, _, err := st.Info("model.embed_tokens.weight"); err != nil {
		return nil, fmt.Errorf("qwen4: no model.embed_tokens: the text-only MLX conversions are read (…-text)")
	}
	base := cfg.Base
	gs, bits := base.QuantFor("model.embed_tokens")
	emb, err := qwen.LoadQuantEmbedding(b, st, "model.embed_tokens", gs, bits)
	if err != nil {
		return nil, err
	}
	m := &Model{Embed: emb, Cfg: cfg, Experts: qwen.NewExpertStore(b, st, base.GroupSize, base.Bits, expertBudget())}
	for i := 0; i < base.Layers; i++ {
		lp := fmt.Sprintf("model.layers.%d", i)
		l := &Layer{}
		if index, ok := cfg.IsPLE(i); ok {
			if l.PLE, err = loadPLE(b, st, lp+".ple", cfg, index); err != nil {
				return nil, err
			}
		}
		if l.AttnHC, err = loadGatedResidual(b, st, lp+".attn_hyper_connection", cfg, true); err != nil {
			return nil, err
		}
		if l.MLPHC, err = loadGatedResidual(b, st, lp+".mlp_hyper_connection", cfg, true); err != nil {
			return nil, err
		}
		if cfg.IsLinear(i) {
			if l.Linear, err = qwen35.LoadGatedDeltaNet(b, st, lp+".linear_attn", base); err != nil {
				return nil, err
			}
			l.Linear.SigmoidGate = cfg.SigmoidGate
		} else if l.Attn, err = loadAttention(b, st, lp+".self_attn", cfg); err != nil {
			return nil, err
		}
		if l.MLP, err = loadMoE(b, st, i, cfg, m.Experts); err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, l)
	}
	if m.Mixer, err = loadGatedResidual(b, st, "model.hyper_connection_mixer", cfg, false); err != nil {
		return nil, err
	}
	if !base.TieWordEmbeddings {
		gs, bits := base.QuantFor("lm_head")
		if m.LMHead, err = qwen.LoadQuantLinear(b, st, "lm_head", gs, bits, false); err != nil {
			return nil, err
		}
	}
	m.layout()
	return m, nil
}

// expertBudget bounds the experts kept on the device when they are streamed
// (MEMDOORLLM_MOE_CACHE_MB, as Qwen3's experts).
func expertBudget() int64 {
	if mb, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MOE_CACHE_MB")); mb > 0 {
		return int64(mb) << 20
	}
	return 2500 << 20
}

// streams runs ids (S tokens at offset, on caches) through the layers and
// returns the streams [1, S, HC*d]. each, when set, sees the embedding
// (layer -1) and the streams after every layer.
func (m *Model) streams(b engine.Backend, idsT engine.Tensor, S, offset int, caches []qwen.LayerCache, each func(layer int, h engine.Tensor)) engine.Tensor {
	var ids []int32
	for _, l := range m.Layers {
		if l.PLE != nil {
			ids = b.Ints(idsT) // the n-grams are hashed on the host
			break
		}
	}
	x := b.Reshape(m.Embed.Forward(b, idsT), 1, S, m.Cfg.Base.Hidden)
	if each != nil {
		each(-1, x)
	}
	h := tile(b, x, m.Cfg.HC)
	for i, l := range m.Layers {
		if l.PLE != nil {
			h = l.PLE.Forward(b, h, ids, []int{offset}, false,
				[]*histCache{caches[m.histAt[i]].(*histCache)}, []*qwen35.LinearCache{caches[m.tailAt[i]].(*qwen35.LinearCache)}, nil)
		}
		mix, inject := l.AttnHC.Forward(b, h)
		var y engine.Tensor
		if l.Linear != nil {
			y = l.Linear.Forward(b, mix, caches[i].(*qwen35.LinearCache))
		} else {
			y = l.Attn.Forward(b, mix, caches[i].(*qwen.KVCache), caches[m.idxAt[i]].(*qwen.KVCache), offset)
		}
		h = l.AttnHC.injectInto(b, h, y, inject)
		mix, inject = l.MLPHC.Forward(b, h)
		h = l.MLPHC.injectInto(b, h, l.MLP.Forward(b, mix), inject)
		if each != nil {
			each(i, h)
		}
	}
	return h
}

// RecordsAt reports whether a batched step with row j at offsets[j] is the
// step before it (qwen35.BatchForward): every row under the indexer's
// budget. Past it a row's keys are picked on the host.
func (m *Model) RecordsAt(offsets []int) bool {
	for _, o := range offsets {
		if o+1 > m.Cfg.IdxBudget {
			return false
		}
	}
	return true
}

// ForwardBatchT is the logits [1, B, vocab] of B conversations' next
// tokens idsT [B], row j at offsets[j] on caches[j] (qwen35.BatchForward):
// the mixers, the projections, the experts and the n-gram embedding once
// over the B rows, the recurrent states in stacks and the keys in pools,
// as Qwen3.5's. With a row past the indexer's budget each row is computed
// on its own.
func (m *Model) ForwardBatchT(b engine.Backend, idsT engine.Tensor, offsets []int, caches [][]qwen.LayerCache, held *qwen35.RowsOn) engine.Tensor {
	B := len(offsets)
	ids := b.Ints(idsT)
	if !m.RecordsAt(offsets) {
		return m.rowsAlone(b, ids, offsets, caches, held)
	}
	linear := func(at int) []*qwen35.LinearCache {
		col := make([]*qwen35.LinearCache, B)
		for j := range caches {
			col[j] = caches[j][at].(*qwen35.LinearCache)
		}
		return col
	}
	kv := func(at int) []*qwen.KVCache {
		col := make([]*qwen.KVCache, B)
		for j := range caches {
			col[j] = caches[j][at].(*qwen.KVCache)
		}
		return col
	}
	x := b.Reshape(m.Embed.Forward(b, idsT), 1, B, m.Cfg.Base.Hidden)
	h := tile(b, x, m.Cfg.HC)
	for i, l := range m.Layers {
		if l.PLE != nil {
			hists := make([]*histCache, B)
			for j := range caches {
				hists[j] = caches[j][m.histAt[i]].(*histCache)
			}
			h = l.PLE.Forward(b, h, ids, offsets, true, hists, linear(m.tailAt[i]), held)
		}
		mix, inject := l.AttnHC.Forward(b, h)
		var y engine.Tensor
		if l.Linear != nil {
			y = l.Linear.ForwardBatch(b, mix, linear(i), held)
		} else {
			y = l.Attn.ForwardBatch(b, mix, kv(i), kv(m.idxAt[i]), offsets)
		}
		h = l.AttnHC.injectInto(b, h, y, inject)
		mix, inject = l.MLPHC.Forward(b, h)
		h = l.MLPHC.injectInto(b, h, l.MLP.Forward(b, mix), inject)
	}
	mixed, _ := m.Mixer.Forward(b, h)
	return m.head(b, mixed)
}

// PrefillRows reads the prompts of several conversations in one forward,
// each after the tokens its caches hold (qwen.RowsPrefiller): the tokens
// of every prompt laid end to end, no row padded, the mixers, the
// projections and the experts once over all of them, and each
// conversation's recurrence, attention and n-gram rows on its own caches,
// as its own forward runs them. A prompt of 100 tokens read alone is 3,600
// kernels and a graph built for it, 50 ms where its kernels' work is under
// 10: 40 of them took 2.0 s (RTX 5090). False, nothing read, with a prompt
// that passes the indexer's budget, whose keys are picked on the host.
func (m *Model) PrefillRows(b engine.Backend, caches [][]qwen.LayerCache, prompts [][]int32) bool {
	B := len(prompts)
	lens, offs := make([]int, B), make([]int, B)
	var ids []int32
	for j, p := range prompts {
		lens[j], offs[j] = len(p), caches[j][0].Len()
		if len(p) == 0 || offs[j]+len(p) > m.Cfg.IdxBudget {
			return false
		}
		ids = append(ids, p...)
	}
	for j := range caches {
		// A conversation that goes on has its states and keys back as its
		// own: its rows are not read on a batch's stacks and pools.
		for _, c := range caches[j] {
			switch c := c.(type) {
			case *qwen35.LinearCache:
				c.Carry()
			case *qwen.KVCache:
				c.Own()
			}
		}
	}
	T := len(ids)
	// each is f over every conversation's rows of t [1, T, ·], side by side
	// again.
	each := func(t engine.Tensor, f func(j int, rows engine.Tensor) engine.Tensor) engine.Tensor {
		var out engine.Tensor
		at := 0
		for j, n := range lens {
			y := f(j, b.Slice(t, 1, at, at+n))
			if out == nil {
				out = y
			} else {
				out = b.Concat(out, y, 1)
			}
			at += n
		}
		return out
	}
	x := b.Reshape(m.Embed.Forward(b, b.FromInt32(ids, T)), 1, T, m.Cfg.Base.Hidden)
	h := tile(b, x, m.Cfg.HC)
	for i, l := range m.Layers {
		if l.PLE != nil {
			h = each(h, func(j int, rows engine.Tensor) engine.Tensor {
				return l.PLE.Forward(b, rows, prompts[j], []int{offs[j]}, false,
					[]*histCache{caches[j][m.histAt[i]].(*histCache)}, []*qwen35.LinearCache{caches[j][m.tailAt[i]].(*qwen35.LinearCache)}, nil)
			})
		}
		mix, inject := l.AttnHC.Forward(b, h)
		var y engine.Tensor
		if l.Linear != nil {
			col := make([]*qwen35.LinearCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*qwen35.LinearCache)
			}
			y = l.Linear.ForwardPrompts(b, mix, col, lens)
		} else {
			y = each(mix, func(j int, rows engine.Tensor) engine.Tensor {
				return l.Attn.Forward(b, rows, caches[j][i].(*qwen.KVCache), caches[j][m.idxAt[i]].(*qwen.KVCache), offs[j])
			})
		}
		h = l.AttnHC.injectInto(b, h, y, inject)
		mix, inject = l.MLPHC.Forward(b, h)
		h = l.MLPHC.injectInto(b, h, l.MLP.Forward(b, mix), inject)
	}
	// The caches are what is kept; the streams after the last layer are
	// read by no one (each reply's first token is its next step's).
	var kept []engine.Tensor
	for j := range caches {
		for _, c := range caches[j] {
			kept = append(kept, c.Tensors()...)
		}
	}
	b.Eval(kept...)
	return true
}

var _ qwen.RowsPrefiller = (*Model)(nil)

// PromptBytes is the device memory a forward of n tokens of prompts read
// together takes: their caches and the forward's own results
// (Config.promptWorkBytes). A caller asks the device for it first.
func (m *Model) PromptBytes(n int) int64 {
	return int64(n) * (m.Cfg.CacheBytesPerToken() + m.Cfg.promptWorkBytes())
}

// rowsAlone is ForwardBatchT a conversation at a time, a held row's logits
// zeros: the step of a batch with a row past the indexer's budget.
func (m *Model) rowsAlone(b engine.Backend, ids []int32, offsets []int, caches [][]qwen.LayerCache, held *qwen35.RowsOn) engine.Tensor {
	var on []float32
	if held != nil {
		on = held.On(b)
	}
	var out engine.Tensor
	for j, o := range offsets {
		var row engine.Tensor
		if on != nil && on[j] == 0 {
			row = engine.Zeros(b, 1, 1, m.Cfg.Base.Vocab)
		} else {
			// The row's states and keys back as its own: a conversation's
			// own step does not read a batch's stacks and pools.
			for _, c := range caches[j] {
				switch c := c.(type) {
				case *qwen35.LinearCache:
					c.Carry()
				case *qwen.KVCache:
					c.Own()
				}
			}
			row = b.Cast(m.forwardCachedT(b, b.FromInt32(ids[j:j+1], 1), 1, o, caches[j]), engine.F32)
		}
		if out == nil {
			out = row
		} else {
			out = b.Concat(out, row, 1)
		}
	}
	return out
}

// JoinLayers is, for each cache of a conversation, the layer whose sizes
// stack or pool it (qwen35.BatchForward).
func (m *Model) JoinLayers() []qwen35.JoinLayer {
	out := make([]qwen35.JoinLayer, len(m.kinds))
	for at, k := range m.kinds {
		l := m.Layers[m.of[at]]
		switch k {
		case kindLayer:
			out[at] = qwen35.JoinLayer{Linear: l.Linear}
			if l.Attn != nil {
				out[at] = qwen35.JoinLayer{Attn: l.Attn.Base}
			}
		case kindIdx:
			out[at] = qwen35.JoinLayer{Attn: &qwen35.Attention{NKVHeads: 1, HeadDim: l.Attn.Idx.Dim}}
		case kindTail:
			out[at] = qwen35.JoinLayer{Linear: qwen35.TailLayer((l.PLE.Kernel-1)*l.PLE.Dilation, l.PLE.HC*l.PLE.D)}
		}
	}
	return out
}

// NewBatchDecoder decodes several conversations' steps together, on
// Qwen3.5's decoder.
func (m *Model) NewBatchDecoder() *qwen35.BatchDecoder { return qwen35.NewBatchDecoderFor(m) }

func (m *Model) head(b engine.Backend, x engine.Tensor) engine.Tensor {
	if m.LMHead != nil {
		return m.LMHead.Forward(b, x)
	}
	return m.Embed.AsLinear(b, x)
}

// forwardCachedT is the session's forward: the logits [1, 1, vocab] of the
// last of S tokens.
func (m *Model) forwardCachedT(b engine.Backend, idsT engine.Tensor, S, offset int, caches []qwen.LayerCache) engine.Tensor {
	mixed, _ := m.Mixer.Forward(b, m.streams(b, idsT, S, offset, caches, nil))
	return m.head(b, b.Slice(mixed, 1, S-1, S))
}

// forwardAllT is forwardCachedT for every position: [1, S, vocab].
func (m *Model) forwardAllT(b engine.Backend, idsT engine.Tensor, S, offset int, caches []qwen.LayerCache) engine.Tensor {
	mixed, _ := m.Mixer.Forward(b, m.streams(b, idsT, S, offset, caches, nil))
	return m.head(b, mixed)
}

func (m *Model) newCaches() []qwen.LayerCache {
	caches := make([]qwen.LayerCache, len(m.kinds))
	for i := range caches {
		caches[i] = m.newCache(i)
	}
	return caches
}

func (m *Model) newCache(at int) qwen.LayerCache {
	switch m.kinds[at] {
	case kindIdx:
		return &qwen.KVCache{}
	case kindTail:
		return &qwen35.LinearCache{}
	case kindHist:
		return &histCache{eos: m.Cfg.NGramEOS}
	}
	if m.Layers[at].Linear != nil {
		return &qwen35.LinearCache{}
	}
	return &qwen.KVCache{}
}

// NewSession returns a prefix-reusing session on the shared generate loop.
// Streamed experts are prefilled a token at a time, as Qwen3's
// (qwen.Model.NewSession); experts kept on the device
// (MEMDOORLLM_MOE_RESIDENT=1) take the backend's chunks.
func (m *Model) NewSession() *qwen.Session {
	s := &qwen.Session{
		NLayers:  len(m.kinds),
		Vocab:    m.Cfg.Base.Vocab,
		Forward:  m.forwardCachedT,
		NewCache: m.newCache,
		// Past the indexer's budget a step's keys are picked on the host.
		ReplaysAt: func(offset int) bool { return offset < m.Cfg.IdxBudget },
	}
	if !m.Experts.IsResident() {
		s.PrefillChunk = 1
		if n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MOE_PREFILL_CHUNK")); n > 0 {
			s.PrefillChunk = n
		}
	}
	return s
}
