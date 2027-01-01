package qwen35

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// A stack on parallel streams (blocks.Model.HC, Qwen4's): the embedding
// copied into each stream, each layer's blocks reading a mix of them
// through its hyper-connections and adding their outputs back
// (blocks.HyperConnection), an n-gram embedding added before some layers
// (blocks.NGramEmbedding), indexers choosing an attention's keys past their
// budget (blocks.Indexer), and the streams mixed into the stream the head
// reads in the final norm's place.
//
// A conversation's caches are a flat list of the kinds the shared session
// and the batched decoder already keep: a LinearCache or a qwen.KVCache for
// each layer, then, past the layers, a qwen.KVCache of the indexer's raw
// keys for each indexed attention layer, and for each layer that adds an
// n-gram embedding a LinearCache whose tail is the rows its convolution
// reads again and a histCache of the conversation's tokens. Stacking,
// pooling, marks, moves between rows and recorded steps are theirs.

// hyperStack is a model's streams and its caches past the layers.
type hyperStack struct {
	n     int
	mixer *GatedResidual
	// kinds[i] is what cache i holds, the layers' first; of[i] the layer a
	// cache belongs to; idxAt, tailAt and histAt are, by layer, where its
	// indexer's keys, its convolution's tail and its tokens are.
	kinds                 []cacheKind
	of                    []int
	idxAt, tailAt, histAt map[int]int
	// rowsAt and rowKeysAt are, by source layer, its compressed rows and
	// their index keys; rows what a forward's layers share of them, nil
	// for a model with none.
	rowsAt, rowKeysAt map[int]int
	rows              *rowPass
	// budget is the indexers' (blocks.IndexerDims.Budget), 0 for none.
	budget int
	// sink: the hyper-connections are Sinkhorn's (blocks.SinkhornHyperConnection,
	// rank.go): no mixer, the head reads the streams by the last block's
	// weights, then the final norm.
	sink bool
}

// loadHyperStack loads the streams' mixer and the layers' n-gram
// embeddings, and lays out a conversation's caches; nil when d has one
// stream.
func loadHyperStack(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, d blocks.Model, layers []*Block, place []int) (*hyperStack, error) {
	if d.HC == 0 {
		return nil, nil
	}
	if _, ok := b.(engine.LoopOps); !ok {
		return nil, fmt.Errorf("qwen35: streams on a backend with no Sqrt, Div and Minimum (engine.LoopOps)")
	}
	h := &hyperStack{n: d.HC}
	var err error
	if d.HCSinkhorn > 0 {
		if d.Rows != nil {
			h.rows = &rowPass{rows: map[int]engine.Tensor{}, keys: map[int]engine.Tensor{}, picks: map[int]engine.Tensor{}, place: place}
			for i, l := range d.Layers {
				if l.Ratio == 0 {
					continue
				}
				placeOn(b, place, i)
				if err := loadRows(b, st, prefix, cfg, d, i, layers[i].Attn, h.rows); err != nil {
					return nil, err
				}
			}
		}
		index := 0
		for i, l := range d.Layers {
			if l.Engram.Kind == "" {
				continue
			}
			placeOn(b, place, i)
			if layers[i].engram, err = loadEngram(b, st, prefix+l.Engram.Path, prefix+d.EngramTable.Path+".weight", d, cfg, index); err != nil {
				return nil, err
			}
			if index == 0 {
				warmTable(prefix+d.EngramTable.Path+".weight", layers[i].engram.table.m)
			}
			index++
		}
		h.sink = true
		h.layout(layers)
		return h, nil
	}
	if h.mixer, err = loadGatedResidual(b, st, prefix+d.HCMixer.Path, d, cfg, false); err != nil {
		return nil, err
	}
	if d.Indexer != nil {
		h.budget = d.Indexer.Budget
	}
	index := 0
	for i, l := range d.Layers {
		if l.NGram.Kind == "" {
			continue
		}
		placeOn(b, place, i)
		if layers[i].ple, err = loadPLE(b, st, prefix+l.NGram.Path, d, cfg, index); err != nil {
			return nil, err
		}
		index++
	}
	placeOn(b, place, len(layers))
	h.layout(layers)
	return h, nil
}

// layout lists a conversation's caches.
func (h *hyperStack) layout(layers []*Block) {
	h.idxAt, h.tailAt, h.histAt = map[int]int{}, map[int]int{}, map[int]int{}
	h.rowsAt, h.rowKeysAt = map[int]int{}, map[int]int{}
	h.kinds, h.of = make([]cacheKind, len(layers)), make([]int, len(layers))
	add := func(k cacheKind, layer int) int {
		h.kinds, h.of = append(h.kinds, k), append(h.of, layer)
		return len(h.kinds) - 1
	}
	for i, l := range layers {
		h.of[i] = i
		if l.indexed != nil {
			h.idxAt[i] = add(kindIdx, i)
		}
	}
	for i, l := range layers {
		if l.ple != nil {
			h.tailAt[i], h.histAt[i] = add(kindTail, i), add(kindHist, i)
		}
		if l.engram != nil {
			h.histAt[i] = add(kindHist, i)
		}
		if l.Attn != nil && l.Attn.rows != nil && l.Attn.rows.WKV != nil {
			h.rowsAt[i], h.rowKeysAt[i] = add(kindRows, i), add(kindRowKeys, i)
		}
	}
}

// hyperCache is cache at of a conversation of m.
func (m *Model) hyperCache(at int) qwen.LayerCache {
	h := m.hc
	switch h.kinds[at] {
	case kindIdx, kindRows, kindRowKeys:
		return &qwen.KVCache{}
	case kindTail:
		return &LinearCache{}
	case kindHist:
		if m.Desc.NGram == nil {
			return &histCache{eos: -1} // a lookup's: no token before the first
		}
		return &histCache{eos: m.Desc.NGram.EOS}
	}
	if m.Blocks[at].Linear != nil {
		return &LinearCache{}
	}
	return &qwen.KVCache{}
}

// hyperMixer is a layer's mixer on its mix of the streams, one
// conversation's S tokens at offset.
func (m *Model) hyperMixer(b engine.Backend, i int, mix engine.Tensor, caches []qwen.LayerCache, offset int) engine.Tensor {
	l := m.Blocks[i]
	if l.Linear != nil {
		return l.Linear.Forward(b, mix, caches[i].(*LinearCache))
	}
	if l.indexed != nil {
		return l.indexed.Forward(b, mix, caches[i].(*qwen.KVCache), caches[m.hc.idxAt[i]].(*qwen.KVCache), offset)
	}
	if l.Attn.rows != nil {
		var rows, keys *qwen.KVCache
		if at, ok := m.hc.rowsAt[i]; ok {
			rows, keys = caches[at].(*qwen.KVCache), caches[m.hc.rowKeysAt[i]].(*qwen.KVCache)
		}
		return l.Attn.forwardRows(b, mix, caches[i].(*qwen.KVCache), rows, keys, offset)
	}
	return l.Attn.Forward(b, mix, caches[i].(*qwen.KVCache), offset)
}

// hyperFFN is a layer's feed-forward block on a mix of the streams.
func (l *Block) hyperFFN(b engine.Backend, mix engine.Tensor) engine.Tensor {
	if l.Experts != nil {
		return l.Experts.Forward(b, mix)
	}
	return l.FFN.Forward(b, mix)
}

// hyperStreams runs ids (S tokens at offset, on caches) through the layers
// and returns the streams [1, S, HC*d]. each, when set, sees the embedding
// (layer -1) and the streams after every layer.
func (m *Model) hyperStreams(b engine.Backend, idsT engine.Tensor, S, offset int, caches []qwen.LayerCache, each func(layer int, h engine.Tensor)) engine.Tensor {
	var ids []int32
	for _, l := range m.Blocks {
		if l.ple != nil {
			ids = b.Ints(idsT) // the n-grams are hashed on the host
			break
		}
	}
	placeOn(b, m.place, 0)
	x := b.Reshape(m.embed(b, idsT), 1, S, m.Cfg.Hidden)
	if each != nil {
		each(-1, x)
	}
	if m.hc.sink {
		h, _ := m.sinkStreams(b, x, m.lookupOne(b, idsT, offset, caches), func(i int, in engine.Tensor) engine.Tensor { return m.hyperMixer(b, i, in, caches, offset) }, each)
		return h
	}
	h := tile(b, x, m.hc.n)
	for i, l := range m.Blocks {
		placeOn(b, m.place, i)
		if l.ple != nil {
			h = l.ple.Forward(b, h, ids, []int{offset}, false,
				[]*histCache{caches[m.hc.histAt[i]].(*histCache)}, []*LinearCache{caches[m.hc.tailAt[i]].(*LinearCache)}, nil)
		}
		mix, inject := l.mixHC.Forward(b, h)
		h = l.mixHC.injectInto(b, h, m.hyperMixer(b, i, mix, caches, offset), inject)
		mix, inject = l.ffnHC.Forward(b, h)
		h = l.ffnHC.injectInto(b, h, l.hyperFFN(b, mix), inject)
		if each != nil {
			each(i, h)
		}
	}
	return h
}

// lookupOne is the lookups of one conversation's tokens idsT at offset on
// caches, for sinkStreams: layer i's added to the streams h.
func (m *Model) lookupOne(b engine.Backend, idsT engine.Tensor, offset int, caches []qwen.LayerCache) func(i int, h engine.Tensor) engine.Tensor {
	var ids []int32
	return func(i int, h engine.Tensor) engine.Tensor {
		if ids == nil {
			ids = b.Ints(idsT) // the n-grams are hashed on the host
		}
		return m.Blocks[i].engram.Forward(b, h, ids, []int{offset}, false, []*histCache{caches[m.hc.histAt[i]].(*histCache)})
	}
}

// hyperForward is the logits of the last of S tokens [1, 1, vocab], or of
// every one [1, S, vocab] with all.
func (m *Model) hyperForward(b engine.Backend, idsT engine.Tensor, S, offset int, caches []qwen.LayerCache, all bool) engine.Tensor {
	if m.hc.sink {
		placeOn(b, m.place, 0)
		x := b.Reshape(m.embed(b, idsT), 1, S, m.Cfg.Hidden)
		h, pre := m.sinkStreams(b, x, m.lookupOne(b, idsT, offset, caches), func(i int, in engine.Tensor) engine.Tensor { return m.hyperMixer(b, i, in, caches, offset) }, nil)
		return m.sinkHead(b, h, pre, all)
	}
	streams := m.hyperStreams(b, idsT, S, offset, caches, nil)
	if c := m.draftCache(caches); c != nil {
		m.mtp.follow(b, m, idsT, streams, S, offset, c)
	}
	mixed, _ := m.hc.mixer.Forward(b, streams)
	if !all {
		mixed = b.Slice(mixed, 1, S-1, S)
	}
	return m.head(b, mixed)
}

// RecordsAt reports whether a batched step with row j at offsets[j] is the
// step before it (BatchForward): every row under the indexers' budget, or
// the picks made on b's device (RowsPastBudget). Else past it a row's keys
// are picked on the host.
func (m *Model) RecordsAt(b engine.Backend, offsets []int) bool {
	if m.Desc.Rows != nil && !RowsBatched(b) {
		// Compressed rows on a backend that does not pick or gather on the
		// device: each conversation's step is a forward of its own.
		return false
	}
	if m.Desc.Rows != nil && m.cells != nil {
		// Compressed rows on the store of cells: the step of several
		// conversations gathers each row's window from a pool's rows
		// (forwardRowsBatch), which the store does not hold. Until it reads
		// the cells, each conversation's step is a forward of its own:
		// DeepSeek V4.1 Flash with MEMDOORLLM_CELLS=auto ended at its first
		// step, "index out of range [0] with length 0" (finding 492, #603).
		return false
	}
	if m.hc == nil || m.cells != nil || RowsPastBudget(b) {
		return true
	}
	return RecordsUnder(m.hc.budget, offsets)
}

// RecordsUnder is RecordsAt's rule for indexers of budget tokens whose
// picks are made on the host (0: no indexer, every step is the step before
// it): every row's next token under the budget. The rule a step runs by
// and a plan made before the model loads reads (llm.Explain).
func RecordsUnder(budget int, offsets []int) bool {
	if budget == 0 {
		return true
	}
	for _, o := range offsets {
		if o+1 > budget {
			return false
		}
	}
	return true
}

// hyperBatch is forwardBatchT on streams: the logits [1, B, vocab] of B
// conversations' next tokens idsT [B], row j at offsets[j] on caches[j]:
// the mixers, the projections, the experts and the n-gram embedding once
// over the B rows, the recurrent states in stacks and the keys in pools.
// With a row past the indexers' budget each row is computed on its own,
// unless the backend picks each row's keys on the device (RowsPastBudget).
func (m *Model) hyperBatch(b engine.Backend, idsT engine.Tensor, offsets []int, caches [][]qwen.LayerCache, held *RowsOn) engine.Tensor {
	B := len(offsets)
	ids := b.Ints(idsT)
	if !m.RecordsAt(b, offsets) {
		return m.hyperRowsAlone(b, ids, offsets, caches, held)
	}
	linear := func(at int) []*LinearCache {
		col := make([]*LinearCache, B)
		for j := range caches {
			col[j] = caches[j][at].(*LinearCache)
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
	placeOn(b, m.place, 0)
	x := b.Reshape(m.embed(b, idsT), 1, B, m.Cfg.Hidden)
	if m.hc.sink {
		lookup := func(i int, h engine.Tensor) engine.Tensor {
			hists := make([]*histCache, B)
			for j := range caches {
				hists[j] = caches[j][m.hc.histAt[i]].(*histCache)
			}
			return m.Blocks[i].engram.Forward(b, h, ids, offsets, true, hists)
		}
		rows := &rowBatch{rows: map[int]engine.Pool{}, keys: map[int]engine.Pool{}, picks: map[int]engine.Tensor{}, mask: map[int]engine.Tensor{}}
		h, pre := m.sinkStreams(b, x, lookup, func(i int, in engine.Tensor) engine.Tensor {
			a := m.Blocks[i].Attn
			if a.rows == nil {
				return a.ForwardBatch(b, in, kv(i), offsets)
			}
			var rowsC, keysC []*qwen.KVCache
			if at, ok := m.hc.rowsAt[i]; ok {
				rowsC, keysC = kv(at), kv(m.hc.rowKeysAt[i])
			}
			return a.forwardRowsBatch(b, in, kv(i), rowsC, keysC, offsets, rows)
		}, nil)
		return m.sinkHead(b, h, pre, true)
	}
	h := tile(b, x, m.hc.n)
	for i, l := range m.Blocks {
		placeOn(b, m.place, i)
		if l.ple != nil {
			hists := make([]*histCache, B)
			for j := range caches {
				hists[j] = caches[j][m.hc.histAt[i]].(*histCache)
			}
			h = l.ple.Forward(b, h, ids, offsets, true, hists, linear(m.hc.tailAt[i]), held)
		}
		mix, inject := l.mixHC.Forward(b, h)
		var y engine.Tensor
		switch {
		case l.Linear != nil:
			y = l.Linear.ForwardBatch(b, mix, linear(i), held)
		case l.indexed != nil:
			y = l.indexed.ForwardBatch(b, mix, kv(i), kv(m.hc.idxAt[i]), offsets)
		default:
			y = l.Attn.ForwardBatch(b, mix, kv(i), offsets)
		}
		h = l.mixHC.injectInto(b, h, y, inject)
		mix, inject = l.ffnHC.Forward(b, h)
		h = l.ffnHC.injectInto(b, h, l.hyperFFN(b, mix), inject)
	}
	mixed, _ := m.hc.mixer.Forward(b, h)
	return m.head(b, mixed)
}

// PrefillRows reads the prompts of several conversations in one forward,
// each after the tokens its caches hold (qwen.RowsPrefiller): the tokens
// of every prompt laid end to end, no row padded, the mixers, the
// projections and the experts once over all of them, and each
// conversation's recurrence, attention and n-gram rows on its own caches,
// as its own forward runs them. A prompt of 100 tokens read alone is 3,600
// kernels and a graph built for it, 50 ms where its kernels' work is under
// 10: 40 of them took 2.0 s (Qwen4-35B-A3B, RTX 5090). False, nothing
// read, on one stream, or with a prompt that passes the indexers' budget,
// whose keys are picked on the host.
func (m *Model) PrefillRows(b engine.Backend, caches [][]qwen.LayerCache, prompts [][]int32) bool {
	if m.hc == nil || m.hc.sink { // Sinkhorn's streams read a prompt a conversation
		return false
	}
	B := len(prompts)
	lens, offs := make([]int, B), make([]int, B)
	var ids []int32
	for j, p := range prompts {
		lens[j], offs[j] = len(p), caches[j][0].Len()
		if len(p) == 0 || m.hc.budget > 0 && offs[j]+len(p) > m.hc.budget {
			return false
		}
		ids = append(ids, p...)
	}
	for j := range caches {
		// A conversation that goes on has its states and keys back as its
		// own: its rows are not read on a batch's stacks and pools.
		for _, c := range caches[j] {
			switch c := c.(type) {
			case *LinearCache:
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
	placeOn(b, m.place, 0)
	x := b.Reshape(m.embed(b, b.FromInt32(ids, T)), 1, T, m.Cfg.Hidden)
	h := tile(b, x, m.hc.n)
	for i, l := range m.Blocks {
		placeOn(b, m.place, i)
		if l.ple != nil {
			h = each(h, func(j int, rows engine.Tensor) engine.Tensor {
				return l.ple.Forward(b, rows, prompts[j], []int{offs[j]}, false,
					[]*histCache{caches[j][m.hc.histAt[i]].(*histCache)}, []*LinearCache{caches[j][m.hc.tailAt[i]].(*LinearCache)}, nil)
			})
		}
		mix, inject := l.mixHC.Forward(b, h)
		var y engine.Tensor
		if l.Linear != nil {
			col := make([]*LinearCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*LinearCache)
			}
			y = l.Linear.ForwardPrompts(b, mix, col, lens)
		} else {
			y = each(mix, func(j int, rows engine.Tensor) engine.Tensor {
				return m.hyperMixer(b, i, rows, caches[j], offs[j])
			})
		}
		h = l.mixHC.injectInto(b, h, y, inject)
		mix, inject = l.ffnHC.Forward(b, h)
		h = l.ffnHC.injectInto(b, h, l.hyperFFN(b, mix), inject)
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
// (promptWorkBytes). A caller asks the device for it first.
func (m *Model) PromptBytes(n int) int64 {
	// Compressed rows' scores at the least: the conversation is no shorter
	// than the tokens read (RowScores).
	return int64(n)*(m.Desc.TokenBytes()+m.promptWorkBytes()) + RowsPromptBytes(m.Desc, m.Cfg.NHeads, n, n)
}

// promptWorkBytes is the device memory a token of a forward of prompts
// takes while it runs, beside its caches: the streams, their normed copy
// and their gates in f32 (3 x streams x hidden x 4 bytes) and a delta net
// layer's projection, with as much again for what the allocator keeps
// between layers.
func (m *Model) promptWorkBytes() int64 {
	n := int64(1)
	if m.hc != nil {
		n = int64(m.hc.n)
	}
	return 2 * (3*n*int64(m.Cfg.Hidden)*4 + 6*int64(m.Cfg.Hidden)*4)
}

// hyperRowsAlone is hyperBatch a conversation at a time, a held row's
// logits zeros: the step of a batch with a row past the indexers' budget.
func (m *Model) hyperRowsAlone(b engine.Backend, ids []int32, offsets []int, caches [][]qwen.LayerCache, held *RowsOn) engine.Tensor {
	var on []float32
	if held != nil {
		on = held.On(b)
	}
	var out engine.Tensor
	for j, o := range offsets {
		var row engine.Tensor
		if on != nil && on[j] == 0 {
			row = engine.Zeros(b, 1, 1, m.Cfg.Vocab)
		} else {
			// The row's states and keys back as its own: a conversation's
			// own step does not read a batch's stacks and pools.
			for _, c := range caches[j] {
				switch c := c.(type) {
				case *LinearCache:
					c.Carry()
				case *qwen.KVCache:
					c.Own()
				}
			}
			row = b.Cast(m.hyperForward(b, b.FromInt32(ids[j:j+1], 1), 1, o, caches[j], false), engine.F32)
		}
		if out == nil {
			out = row
		} else {
			out = b.Concat(out, row, 1)
		}
	}
	return out
}

// hyperJoinLayers is JoinLayers on streams: for each cache of a
// conversation, the layer whose sizes stack or pool it.
func (m *Model) hyperJoinLayers() []JoinLayer {
	out := make([]JoinLayer, len(m.hc.kinds))
	for at, k := range m.hc.kinds {
		l := m.Blocks[m.hc.of[at]]
		switch k {
		case kindLayer:
			out[at] = JoinLayer{Linear: l.Linear, Attn: l.Attn}
		case kindIdx:
			out[at] = JoinLayer{Attn: &Attention{NKVHeads: 1, HeadDim: l.indexed.Idx.Dim, KeysOnly: true, cells: l.indexed.Idx.cells}}
		case kindRows:
			out[at] = JoinLayer{Attn: &Attention{NKVHeads: 1, HeadDim: l.Attn.HeadDim, KeysOnly: true}}
		case kindRowKeys:
			out[at] = JoinLayer{Attn: &Attention{NKVHeads: 1, HeadDim: l.Attn.rows.keysWidth, KeysOnly: true}}
		case kindTail:
			out[at] = JoinLayer{Linear: TailLayer((l.ple.Kernel-1)*l.ple.Dilation, l.ple.HC*l.ple.D)}
		}
	}
	return out
}

// ReadsEndToEnd reports whether PrefillRows reads prompts together, their
// tokens end to end: a model on streams.
func (m *Model) ReadsEndToEnd() bool { return m.hc != nil }

// KeysBudget is the tokens past which the indexers pick a query's keys on
// the host, 0 for no indexer.
func (m *Model) KeysBudget() int {
	if m.hc == nil {
		return 0
	}
	return m.hc.budget
}
