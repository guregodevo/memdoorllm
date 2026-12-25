package qwen35

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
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
	// Pooled (SetPooledKeys): the raw key in the last slot of each block
	// is replaced by the block's key, its mean normed and rotated, made
	// once when the block ends; a step reads the blocks' keys from every
	// Ratio-th slot where it made every block's again.
	Pooled bool
	cells  *cellPool // the keys of the conversations decoding, nil for pools (SetCells)
}

func loadIndexer(b engine.Backend, st *safetensors.File, prefix string, d *blocks.IndexerDims, cfg qwen.Config) (*Indexer, error) {
	rot := cfg.PartialRotary
	if rot == 0 {
		rot = 1
	}
	x := &Indexer{
		Heads: d.Heads, Dim: d.Dim, Budget: d.Budget, Ratio: d.Ratio,
		// The rotated dimensions are the attention head's, as the reference's.
		RopeDims: int(float32(cfg.HeadDim) * rot),
		RopeBase: cfg.RopeBase,
	}
	var err error
	gs, bits := cfg.QuantFor(prefix + ".index_qk_proj")
	if x.QK, err = qwen.LoadQuantLinear(b, st, prefix+".index_qk_proj", gs, bits, false); err != nil {
		return nil, err
	}
	if x.QNorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_layernorm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if x.KNorm, err = qwen.LoadRMSNorm(b, st, prefix+".k_layernorm", cfg.RMSEps); err != nil {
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
// KV cache keeps keys, with no values: a step writes its own in place) and returns the mask
// of the keys each reads, [L, offset+L] of 0 and -Inf, or nil when every
// key fits the budget and plain causal attention is the answer. A step
// being recorded holds until the budget (engine.StepLimiter): past it the
// blocks are scored and picked on the host.
func (x *Indexer) Select(b engine.Backend, h engine.Tensor, st *qwen.KVCache, offset, L int) engine.Tensor {
	r := x.Ratio
	qk := x.QK.Forward(b, h)
	split := x.Heads * x.Dim
	raw := b.Reshape(b.Slice(qk, 2, split, split+x.Dim), 1, 1, L, x.Dim)
	if x.Pooled {
		raw = x.poolChunk(b, raw, st, offset, L, qk)
	}
	all := st.UpdateKeys(b, raw)
	T := offset + L
	if T <= x.Budget {
		if sl, ok := b.(engine.StepLimiter); ok {
			sl.StepLimit(x.Budget)
		}
		return nil
	}
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen35: the backend has no Minimum (engine.LoopOps)")
	}
	nb := T / r
	var blocks engine.Tensor
	if x.Pooled {
		blocks = x.pooledBlocks(b, all, nb)
	} else {
		blocks = x.blocks(b, all, nb, qk)
	}
	q := b.Reshape(b.Slice(qk, 2, 0, split), 1, L, x.Heads, x.Dim)
	q = b.Transpose(x.QNorm.Forward(b, q), 0, 2, 1, 3) // [1, Heads, L, Dim]
	q = b.Cast(b.RoPE(q, x.RopeDims, false, x.RopeBase, 1.0, offset), engine.F32)
	kt := b.Transpose(b.Cast(blocks, engine.F32), 0, 2, 1) // [1, Dim, nb]
	s := b.MatMul(b.Reshape(q, 1, x.Heads*L, x.Dim), kt)   // [1, Heads*L, nb]
	s = relu(b, lo, s)
	// The heads' mean over [Heads, L*nb], the axis before the last: a
	// backend's pooled mean of 2, 4 or 8 (ggml's MEMDOORLLM_GGML_MEAN_POOL,
	// as the step's in SelectRows) where [Heads, L, nb] took a transpose
	// and a row sum of 4 for each of L*nb rows, 1.03 s of a 32k prompt's
	// 14.9 s of kernels on an RTX 3090 (2026-12-22).
	s = b.ScalarMul(b.Reshape(b.Mean(b.Reshape(s, x.Heads, L*nb), 0), L, nb), float32(float64(x.Heads)/math.Sqrt(float64(x.Dim))))
	k := min(x.Budget/r, nb)
	if bp, ok := b.(engine.BlockPicker); ok && bp.PicksPrompt() {
		pos := make([]int, L)
		for l := range pos {
			pos[l] = offset + l
		}
		picks, sv := bp.PickBlocks(b.Reshape(s, L, nb), pos, r, k)
		return bp.PickedMask(picks, sv, pos, T, r)
	}
	if im, ok := b.(engine.IndexMasker); ok && indexMask() {
		pos := make([]int, L)
		for l := range pos {
			pos[l] = offset + l
		}
		return im.IndexMask(b.Reshape(s, L, nb), pos, T, r, k)
	}
	scores := b.Floats(s) // [L, nb]

	inf := float32(math.Inf(-1))
	mask := make([]float32, L*T)
	for i := range mask {
		mask[i] = inf
	}
	order := make([]int, 0, nb)
	buf := make([]float32, 0, nb)
	for l := 0; l < L; l++ {
		p := offset + l
		done := (p + 1) / r // the blocks wholly in the query's past
		row := scores[l*nb : (l+1)*nb]
		order = topBlocks(order[:0], buf, row[:done], k)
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

// relu is the indexer's ReLU of its scores: one op where the backend has
// it, else s - min(s, 0), the same bits. The five ops over [Heads, L, nb]
// a layer were ~0.4 s of a 32k prompt's 7.7 s of kernels on an RTX 3090
// (2026-12-23).
func relu(b engine.Backend, lo engine.LoopOps, s engine.Tensor) engine.Tensor {
	if r, ok := b.(engine.Rectifier); ok {
		return r.ReLU(s)
	}
	return b.Add(s, b.ScalarMul(lo.Minimum(s, b.ScalarMul(s, 0)), -1))
}

// indexMask (MEMDOORLLM_GGML_INDEX_MASK=1) makes the mask of the keys past
// the budget on the device (engine.IndexMasker), the same set as the host's
// pick: no scores read back at each indexed layer (#489). Read at each
// call, as memdoorllm's defaults set it.
func indexMask() bool { return envvar.Getenv("MEMDOORLLM_GGML_INDEX_MASK") == "1" }

// IndexedAttention is an attention with an indexer's choice of keys
// (blocks.Indexer).
type IndexedAttention struct {
	Base *Attention
	Idx  *Indexer
}

// Forward runs the layer on x [1, L, hidden] at offset with its keys and
// values kv and the indexer's keys idx.
func (a *IndexedAttention) Forward(b engine.Backend, x engine.Tensor, kv, idx *qwen.KVCache, offset int) engine.Tensor {
	L := x.Shape()[1]
	mask := a.Idx.Select(b, x, idx, offset, L)
	if mask == nil {
		return a.Base.Forward(b, x, kv, offset)
	}
	return a.Base.ForwardMasked(b, x, kv, offset, mask, a.Base.Keep)
}

// ForwardBatch runs B conversations' next tokens x [1, B, hidden], row j
// at offsets[j]: its indexer key is written beside the others' in one pool
// (AppendKeys). Under the indexer's budget each row reads all of its keys,
// and a recorded step holds until a row reaches it. Past it each row reads
// the keys its pick leaves (SelectRows), in one attention over the B rows:
// right for rows under the budget too, so that step holds to no budget.
func (a *IndexedAttention) ForwardBatch(b engine.Backend, x engine.Tensor, kvs, idxs []*qwen.KVCache, offsets []int) engine.Tensor {
	split := a.Idx.Heads * a.Idx.Dim
	qk := a.Idx.QK.Forward(b, x)
	raw := b.Slice(qk, 2, split, split+a.Idx.Dim) // [1, B, Dim]
	if a.Idx.cells != nil {
		return a.forwardCells(b, x, qk, raw, kvs, idxs, offsets)
	}
	var pooled func(engine.Pool)
	if a.Idx.Pooled {
		pooled = func(p engine.Pool) { a.Idx.poolStep(b, p, offsets, qk) }
	}
	pool := AppendKeys(b, idxs, raw, offsets, a.Idx.Dim, pooled)
	if !pastBudget(offsets, a.Idx.Budget) || pool == nil {
		if sl, ok := b.(engine.StepLimiter); ok {
			sl.StepLimit(a.Idx.Budget) // past it the step is the masked one
		}
		return a.Base.ForwardBatch(b, x, kvs, offsets)
	}
	if bp, ok := b.(engine.BlockPicker); ok && bp.PicksBlocks() {
		picks, scores := a.Idx.PickRows(b, qk, pool, offsets)
		return a.Base.forwardBatchMask(b, x, kvs, offsets, poolMask{picks: picks, scores: scores, r: a.Idx.Ratio})
	}
	return a.Base.ForwardBatchMasked(b, x, kvs, offsets, a.Idx.SelectRows(b, qk, pool, offsets))
}

// pastBudget reports whether a row at offsets[j] reads past budget keys.
func pastBudget(offsets []int, budget int) bool {
	for _, o := range offsets {
		if o+1 > budget {
			return true
		}
	}
	return false
}

// RowsPastBudget reports whether b can decode a batch with rows past the
// indexers' budget together (IndexedAttention.ForwardBatch): each row's
// pick made on the device, its pooled attention masked by it.
func RowsPastBudget(b engine.Backend) bool {
	_, im := b.(engine.IndexMasker)
	_, ra := b.(engine.RowAttention)
	_, kp := b.(engine.KVPooler)
	_, rr := b.(engine.RelRows)
	_, pr := b.(engine.PositionsRoPE)
	return indexMask() && im && ra && kp && rr && pr
}

// SelectRows is Select for B rows of one token each, row j at offsets[j],
// their indexer keys in pool (written this step): the mask of the keys each
// reads, [B, room] of 0 and -Inf, every row's blocks scored in one product.
// A row under the budget reads all of its keys.
func (x *Indexer) SelectRows(b engine.Backend, qk engine.Tensor, pool engine.Pool, offsets []int) engine.Tensor {
	s, nb := x.rowScores(b, qk, pool, offsets)
	return b.(engine.IndexMasker).IndexMask(s, offsets, pool.Room(), x.Ratio, min(x.Budget/x.Ratio, nb))
}

// PickRows is SelectRows' picks (engine.BlockPicker): each row's k blocks,
// for its attention's pool to mask itself with.
func (x *Indexer) PickRows(b engine.Backend, qk engine.Tensor, pool engine.Pool, offsets []int) (picks, scores engine.Tensor) {
	s, nb := x.rowScores(b, qk, pool, offsets)
	return b.(engine.BlockPicker).PickBlocks(s, offsets, x.Ratio, min(x.Budget/x.Ratio, nb))
}

// rowQueries are B rows' queries, rotated at offsets: [B, Heads, Dim] in f32.
func (x *Indexer) rowQueries(b engine.Backend, qk engine.Tensor, offsets []int) engine.Tensor {
	B := len(offsets)
	q := b.Reshape(b.Slice(qk, 2, 0, x.Heads*x.Dim), 1, B, x.Heads, x.Dim)
	q = b.Transpose(x.QNorm.Forward(b, q), 0, 2, 1, 3) // [1, Heads, B, Dim]
	q = b.(engine.RowAttention).RoPEPositions(q, x.RopeDims, false, x.RopeBase, 1.0, offsets)
	return b.Reshape(b.Transpose(b.Cast(q, engine.F32), 2, 1, 0, 3), B, x.Heads, x.Dim)
}

// rowScores are B rows' scores of the pool's blocks, [B, nb].
func (x *Indexer) rowScores(b engine.Backend, qk engine.Tensor, pool engine.Pool, offsets []int) (engine.Tensor, int) {
	B, r := len(offsets), x.Ratio
	room := pool.Room()
	nb := room / r
	// The step's rows are the pool's first B: it can hold more, spare
	// rows for replies that join (poolOf).
	keys := b.Slice(pool.Tensors()[0], 0, 0, B) // [B, 1, room, Dim]
	var kt engine.Tensor
	ss, strided := b.(engine.StridedScorer)
	strided = strided && x.Pooled
	if strided {
		// The blocks' keys read in the pool, every r-th slot (StridedScores).
	} else if x.Pooled {
		kt = b.Transpose(b.Cast(x.pooledBlocks(b, keys, nb), engine.F32), 0, 2, 1) // [B, Dim, nb]
	} else {
		rows := b.Reshape(b.Slice(keys, 2, 0, nb*r), B, nb, r, x.Dim)
		mean := b.Mean(b.Cast(rows, engine.F32), 2) // [B, nb, Dim]
		if sh := mean.Shape(); len(sh) != 3 || sh[0] != B || sh[1] != nb || sh[2] != x.Dim {
			panic(fmt.Sprintf("qwen35: the indexer's block means %v, want [%d %d %d]: keys %v, pool of %d rows, room %d", sh, B, nb, x.Dim, pool.Tensors()[0].Shape(), pool.Rows(), room))
		}
		if rr, ok := b.(engine.RawReader); ok {
			mean = b.Cast(mean, rr.DTypeOf(qk))
		}
		blocks := x.KNorm.Forward(b, mean)
		// Block n rotated at n (scaled by r): the same positions at every step,
		// an input a recorded step fills with them (a RoPE of nb tokens at 0
		// would end the recording).
		at := b.(engine.RelRows).StepRowInts(offsets, func([]int) []int32 {
			p := make([]int32, nb)
			for n := range p {
				p[n] = int32(n)
			}
			return p
		}, nb)
		blocks = b.(engine.PositionsRoPE).RoPEAt(b.Reshape(blocks, 1, B, nb, x.Dim), x.RopeDims, false, x.RopeBase, float32(r), at)
		kt = b.Transpose(b.Reshape(b.Cast(blocks, engine.F32), B, nb, x.Dim), 0, 2, 1) // [B, Dim, nb]
	}
	q := x.rowQueries(b, qk, offsets)
	lo := b.(engine.LoopOps)
	var s engine.Tensor
	if strided {
		s = ss.StridedScores(q, pool.Tensors()[0], r, r-1, nb) // [B, Heads, nb]
	} else {
		s = b.MatMul(q, kt) // [B, Heads, nb]
	}
	s = relu(b, lo, s)
	s = b.ScalarMul(b.Mean(s, 1), float32(float64(x.Heads)/math.Sqrt(float64(x.Dim))))
	return s, nb
}

// topBlocks appends to order the indices of the k highest scores of row
// (all of them when k covers the row), ties to the lower index: the first
// k of a stable sort by score, highest first, as a set. A quickselect
// finds the k-th score, so a row costs its length, not a sort: a 15,000
// token prompt of Qwen4 spent 98 s sorting on the host (2026-12-21).
func topBlocks(order []int, buf, row []float32, k int) []int {
	if len(row) <= k {
		for n := range row {
			order = append(order, n)
		}
		return order
	}
	thr := kthHighest(append(buf[:0], row...), k)
	for n, v := range row {
		if v > thr {
			order = append(order, n)
		}
	}
	for n, v := range row {
		if len(order) == k {
			break
		}
		if v == thr {
			order = append(order, n)
		}
	}
	return order
}

// kthHighest is the k-th highest value of v (k from 1), v reordered. The
// split is three ways, above the pivot, equal and below: the scores are
// ReLU'd, and many can be 0.
func kthHighest(v []float32, k int) float32 {
	lo, hi, want := 0, len(v), k-1 // v[lo:hi] holds the answer
	for hi-lo > 1 {
		a, b, c := v[lo], v[lo+(hi-lo)/2], v[hi-1]
		pivot := max(min(a, b), min(max(a, b), c)) // the median of the three
		gt, i, lt := lo, lo, hi                    // v[lo:gt] > pivot, v[gt:i] == pivot, v[lt:hi] < pivot
		for i < lt {
			switch x := v[i]; {
			case x > pivot:
				v[gt], v[i] = v[i], v[gt]
				gt++
				i++
			case x < pivot:
				lt--
				v[lt], v[i] = v[i], v[lt]
			default:
				i++
			}
		}
		switch {
		case want < gt:
			hi = gt
		case want >= lt:
			lo = lt
		default:
			return pivot
		}
	}
	return v[want]
}
