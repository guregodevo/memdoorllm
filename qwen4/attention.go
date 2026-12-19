package qwen4

import (
	"math"
	"sort"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Indexer picks the keys a full attention layer's query reads once the
// context passes Budget tokens: the keys' own small projection is pooled in
// blocks of Ratio tokens, a query scores the blocks wholly in its past
// (the sum over its heads of relu(q.k)), and reads the Budget/Ratio best
// with its own unfinished block.
type Indexer struct {
	QK            *qwen.QuantLinear // index_qk_proj: Heads queries then one key, Dim each
	QNorm, KNorm  *qwen.RMSNorm
	Heads, Dim    int
	Budget, Ratio int
	RopeDims      int
	RopeBase      float32
}

func loadIndexer(b engine.Backend, st *safetensors.File, prefix string, cfg Config) (*Indexer, error) {
	x := &Indexer{
		Heads: cfg.IdxHeads, Dim: cfg.IdxDim, Budget: cfg.IdxBudget, Ratio: cfg.IdxRatio,
		// The rotated dimensions are the attention head's, as the reference's.
		RopeDims: int(float32(cfg.Base.HeadDim) * cfg.Base.PartialRotary),
		RopeBase: cfg.Base.RopeBase,
	}
	var err error
	gs, bits := cfg.Base.QuantFor(prefix + ".index_qk_proj")
	if x.QK, err = qwen.LoadQuantLinear(b, st, prefix+".index_qk_proj", gs, bits, false); err != nil {
		return nil, err
	}
	if x.QNorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_layernorm", cfg.Base.RMSEps); err != nil {
		return nil, err
	}
	if x.KNorm, err = qwen.LoadRMSNorm(b, st, prefix+".k_layernorm", cfg.Base.RMSEps); err != nil {
		return nil, err
	}
	return x, nil
}

// blocks are the keys of the nb blocks finished in raw [1, 1, T, Dim], the
// indexer's cache of every token's raw key: the mean of each block's raw
// keys in f32, normed, rotated at the block's first token (block n at
// n*Ratio) -> [1, nb, Dim]. They are made when a query has more blocks than
// it reads, from the raw keys: a step under the budget only adds its key.
func (x *Indexer) blocks(b engine.Backend, raw engine.Tensor, nb int, like engine.Tensor) engine.Tensor {
	r := x.Ratio
	rows := b.Reshape(b.Slice(raw, 2, 0, nb*r), 1, nb, r, x.Dim)
	mean := b.Mean(b.Cast(rows, engine.F32), 2)
	if rr, ok := b.(engine.RawReader); ok {
		mean = b.Cast(mean, rr.DTypeOf(like))
	}
	keys := x.KNorm.Forward(b, mean)
	keys = b.RoPE(b.Reshape(keys, 1, 1, nb, x.Dim), x.RopeDims, false, x.RopeBase, float32(r), 0)
	return b.Reshape(keys, 1, nb, x.Dim)
}

// Select adds x's L rows at offset to the cache st (the raw keys, kept as a
// KV cache keeps keys: a step writes its own in place) and returns the mask
// of the keys each reads, [L, offset+L] of 0 and -Inf, or nil when every
// key fits the budget and plain causal attention is the answer. A step
// being recorded holds until the budget (engine.StepLimiter): past it the
// blocks are scored and picked on the host.
func (x *Indexer) Select(b engine.Backend, h engine.Tensor, st *qwen.KVCache, offset, L int) engine.Tensor {
	r := x.Ratio
	qk := x.QK.Forward(b, h)
	split := x.Heads * x.Dim
	raw := b.Reshape(b.Slice(qk, 2, split, split+x.Dim), 1, 1, L, x.Dim)
	all, _ := st.Update(b, raw, raw)
	T := offset + L
	if T <= x.Budget {
		if sl, ok := b.(engine.StepLimiter); ok {
			sl.StepLimit(x.Budget)
		}
		return nil
	}
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen4: the backend has no Minimum (engine.LoopOps)")
	}
	nb := T / r
	blocks := x.blocks(b, all, nb, qk)
	q := b.Reshape(b.Slice(qk, 2, 0, split), 1, L, x.Heads, x.Dim)
	q = b.Transpose(x.QNorm.Forward(b, q), 0, 2, 1, 3) // [1, Heads, L, Dim]
	q = b.Cast(b.RoPE(q, x.RopeDims, false, x.RopeBase, 1.0, offset), engine.F32)
	kt := b.Transpose(b.Cast(blocks, engine.F32), 0, 2, 1) // [1, Dim, nb]
	s := b.MatMul(b.Reshape(q, 1, x.Heads*L, x.Dim), kt)   // [1, Heads*L, nb]
	s = b.Add(s, b.ScalarMul(lo.Minimum(s, b.ScalarMul(s, 0)), -1))
	s = b.ScalarMul(b.Mean(b.Reshape(s, x.Heads, L, nb), 0), float32(float64(x.Heads)/math.Sqrt(float64(x.Dim))))
	scores := b.Floats(s) // [L, nb]

	k := min(x.Budget/r, nb)
	inf := float32(math.Inf(-1))
	mask := make([]float32, L*T)
	for i := range mask {
		mask[i] = inf
	}
	order := make([]int, 0, nb)
	for l := 0; l < L; l++ {
		p := offset + l
		done := (p + 1) / r // the blocks wholly in the query's past
		row := scores[l*nb : (l+1)*nb]
		order = order[:0]
		for n := 0; n < done; n++ {
			order = append(order, n)
		}
		if done > k {
			sort.SliceStable(order, func(a, c int) bool { return row[order[a]] > row[order[c]] })
			order = order[:k]
		}
		m := mask[l*T : (l+1)*T]
		for _, n := range order {
			for t := n * r; t < (n+1)*r; t++ {
				m[t] = 0
			}
		}
		for t := done * r; t <= p; t++ { // its own unfinished block
			m[t] = 0
		}
	}
	return b.FromFloats(mask, L, T)
}

// Attention is Qwen3.5's gated attention with the indexer's choice of keys.
type Attention struct {
	Base *qwen35.Attention
	Idx  *Indexer
}

func loadAttention(b engine.Backend, st *safetensors.File, prefix string, cfg Config) (*Attention, error) {
	base, err := qwen35.LoadAttention(b, st, prefix, cfg.Base)
	if err != nil {
		return nil, err
	}
	idx, err := loadIndexer(b, st, prefix+".indexer", cfg)
	if err != nil {
		return nil, err
	}
	return &Attention{Base: base, Idx: idx}, nil
}

// Forward runs the layer on x [1, L, hidden] at offset with its keys and
// values kv and the indexer's keys idx.
func (a *Attention) Forward(b engine.Backend, x engine.Tensor, kv, idx *qwen.KVCache, offset int) engine.Tensor {
	L := x.Shape()[1]
	mask := a.Idx.Select(b, x, idx, offset, L)
	if mask == nil {
		return a.Base.Forward(b, x, kv, offset)
	}
	return a.Base.ForwardMasked(b, x, kv, offset, mask)
}

// ForwardBatch runs B conversations' next tokens x [1, B, hidden], row j
// at offsets[j], every one under the indexer's budget: each reads all of
// its keys, and its indexer key is written beside the others' in one pool
// (qwen35.AppendKeys). The step holds until a row reaches the budget.
func (a *Attention) ForwardBatch(b engine.Backend, x engine.Tensor, kvs, idxs []*qwen.KVCache, offsets []int) engine.Tensor {
	split := a.Idx.Heads * a.Idx.Dim
	raw := b.Slice(a.Idx.QK.Forward(b, x), 2, split, split+a.Idx.Dim) // [1, B, Dim]
	qwen35.AppendKeys(b, idxs, raw, offsets, a.Idx.Dim)
	if sl, ok := b.(engine.StepLimiter); ok {
		sl.StepLimit(a.Idx.Budget)
	}
	return a.Base.ForwardBatch(b, x, kvs, offsets)
}
