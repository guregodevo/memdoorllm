package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Attention is Qwen3.5's gated softmax attention (every
// full_attention_interval-th layer): q_proj emits [query, gate] per head, RoPE
// rotates only the first partial_rotary_factor of head_dim, and the SDPA
// output is sigmoid-gated before o_proj.
type Attention struct {
	QProj, KProj, VProj, OProj *qwen.QuantLinear
	// QKV is q_proj, k_proj and v_proj as one layer (qwen.FuseProjections),
	// the three nil; qkvRows their output widths in order.
	QKV                       *qwen.QuantLinear
	qkvRows                   []int
	QNorm, KNorm              *qwen.RMSNorm
	NHeads, NKVHeads, HeadDim int
	RopeDims                  int
	RopeBase, Scale           float32
}

// LoadAttention loads the projections under prefix (".../self_attn").
func LoadAttention(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config) (*Attention, error) {
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	a := &Attention{
		NHeads: cfg.NHeads, NKVHeads: cfg.NKVHeads, HeadDim: cfg.HeadDim,
		RopeDims: int(float32(cfg.HeadDim) * cfg.PartialRotary),
		RopeBase: cfg.RopeBase,
		Scale:    float32(1.0 / math.Sqrt(float64(cfg.HeadDim))),
	}
	var err error
	if qwen.FuseProjections {
		ps := []string{prefix + ".q_proj", prefix + ".k_proj", prefix + ".v_proj"}
		gs, bits := cfg.QuantFor(ps[0])
		g1, b1 := cfg.QuantFor(ps[1])
		g2, b2 := cfg.QuantFor(ps[2])
		if g1 == gs && g2 == gs && b1 == bits && b2 == bits {
			if a.QKV, a.qkvRows, err = qwen.LoadQuantLinearRows(b, st, ps, gs, bits); err != nil {
				a.QKV = nil
			}
		}
	}
	if a.QKV == nil {
		if a.QProj, err = load("q_proj"); err != nil {
			return nil, err
		}
		if a.KProj, err = load("k_proj"); err != nil {
			return nil, err
		}
		if a.VProj, err = load("v_proj"); err != nil {
			return nil, err
		}
	}
	if a.OProj, err = load("o_proj"); err != nil {
		return nil, err
	}
	if a.QNorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if a.KNorm, err = qwen.LoadRMSNorm(b, st, prefix+".k_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	return a, nil
}

// Forward runs gated attention on x [1, L, hidden] with the layer's KV cache
// at the given RoPE offset -> [1, L, hidden].
func (a *Attention) Forward(b engine.Backend, x engine.Tensor, cache *qwen.KVCache, offset int) engine.Tensor {
	L := x.Shape()[1]
	q, gate, k, v := a.project(b, x, L)
	out := a.attend(b, q, k, v, cache, offset, L)
	return a.output(b, out, gate, L)
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one row
// each: the projections once over the B rows, RoPE, the cache and attention
// per conversation at its own offset -> [1, B, hidden].
func (a *Attention) ForwardBatch(b engine.Backend, x engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	B := x.Shape()[1]
	q, gate, k, v := a.project(b, x, B)
	if ra, ok := b.(engine.RowAttention); ok {
		if kp, ok := b.(engine.KVPooler); ok {
			return a.output(b, a.attendPooled(b, ra, kp, q, k, v, caches, offsets), gate, B)
		}
		return a.output(b, a.attendRows(b, ra, q, k, v, caches, offsets), gate, B)
	}
	var out engine.Tensor
	for j := 0; j < B; j++ {
		o := a.attend(b, b.Slice(q, 1, j, j+1), b.Slice(k, 1, j, j+1), b.Slice(v, 1, j, j+1), caches[j], offsets[j], 1)
		if out == nil {
			out = o
		} else {
			out = b.Concat(out, o, 1)
		}
	}
	return a.output(b, out, gate, B)
}

// project is q, its gate, k and v for L rows, each [1, L, heads, hd].
func (a *Attention) project(b engine.Backend, x engine.Tensor, L int) (q, gate, k, v engine.Tensor) {
	var qo, ko, vo engine.Tensor
	if a.QKV != nil {
		parts := qwen.SplitLast(b, a.QKV.Forward(b, x), a.qkvRows)
		qo, ko, vo = parts[0], parts[1], parts[2]
	} else {
		qo, ko, vo = a.QProj.Forward(b, x), a.KProj.Forward(b, x), a.VProj.Forward(b, x)
	}
	// q_proj packs [query, gate] per head: [1, L, H, 2*hd] -> two [1, L, H, hd].
	qg := b.Reshape(qo, 1, L, a.NHeads, 2*a.HeadDim)
	q = a.QNorm.Forward(b, b.Slice(qg, 3, 0, a.HeadDim))
	gate = b.Slice(qg, 3, a.HeadDim, 2*a.HeadDim)
	k = a.KNorm.Forward(b, b.Reshape(ko, 1, L, a.NKVHeads, a.HeadDim))
	v = b.Reshape(vo, 1, L, a.NKVHeads, a.HeadDim)
	return q, gate, k, v
}

// attend is one conversation's attention over L new rows at offset: q, k, v
// [1, L, heads, hd] -> [1, L, H*hd].
func (a *Attention) attend(b engine.Backend, q, k, v engine.Tensor, cache *qwen.KVCache, offset, L int) engine.Tensor {
	q = b.Transpose(q, 0, 2, 1, 3)
	k = b.Transpose(k, 0, 2, 1, 3)
	v = b.Transpose(v, 0, 2, 1, 3)

	// Partial RoPE: only the first RopeDims of head_dim rotate. (The text-only
	// path of Qwen3.5's mrope: all three position streams are the token index,
	// which reduces to plain RoPE over the partial dims — mlx-lm does the same.)
	q = b.RoPE(q, a.RopeDims, false, a.RopeBase, 1.0, offset)
	k = b.RoPE(k, a.RopeDims, false, a.RopeBase, 1.0, offset)

	if cache != nil {
		k, v = cache.Update(b, k, v)
	}

	out := b.SDPA(q, k, v, a.Scale, L > 1) // [1, H, L, hd]
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, a.NHeads*a.HeadDim)
}

// attendRows is attention for B conversations' next rows on a backend
// that runs it as one op: q and k rotated in one RoPE each, row j at its
// conversation's offset, each row's k and v appended to its own cache, and
// every row's attention in one SDPARows. q, k, v [1, B, heads, hd] ->
// [1, B, H*hd].
func (a *Attention) attendRows(b engine.Backend, ra engine.RowAttention, q, k, v engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	B := q.Shape()[1]
	// [1, B, heads, hd] -> [1, heads, B, hd]: the rows as the tokens RoPE
	// rotates, each at its own position.
	q = ra.RoPEPositions(b.Transpose(q, 0, 2, 1, 3), a.RopeDims, false, a.RopeBase, 1.0, offsets)
	k = ra.RoPEPositions(b.Transpose(k, 0, 2, 1, 3), a.RopeDims, false, a.RopeBase, 1.0, offsets)
	v = b.Transpose(v, 0, 2, 1, 3)
	ks := make([]engine.Tensor, B)
	vs := make([]engine.Tensor, B)
	rp, _ := b.(engine.BatchStepReplayer)
	for j := 0; j < B; j++ {
		if rp != nil {
			rp.AppendRow(j) // a recorded step writes row j's caches at its own inputs
		}
		ks[j], vs[j] = caches[j].Update(b, b.Slice(k, 2, j, j+1), b.Slice(v, 2, j, j+1))
	}
	out := ra.SDPARows(b.Transpose(q, 2, 1, 0, 3), ks, vs, a.Scale) // [B, H, 1, hd]
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, B, a.NHeads*a.HeadDim)
}

// rowRoPE is MEMDOORLLM_ROW_ROPE, on unless 0: a pooled decode step's q, k and
// v go to RoPE and the pool where the projection left them (engine.RowRoPE),
// 10 permuted copies a layer fewer.
var rowRoPE = envvar.Getenv("MEMDOORLLM_ROW_ROPE") != "0"

// SetRowRoPE sets MEMDOORLLM_ROW_ROPE and returns the value it replaces: for tests.
func SetRowRoPE(on bool) bool { old := rowRoPE; rowRoPE = on; return old }

// poolByHint (MEMDOORLLM_POOL_HINT=1) sizes a new pool for the length each
// row's reply reaches, when told (qwen.KVCache.WillReach). Off unless set:
// on moving rows it measured no gain and 0.7 GB more at 20 streams of the
// 27B (r64: 656.2 / 654.7 against 653.6 tok/s, peak 26.5 against 25.8 GB);
// fixed rows give a pool room when a reply reaches past it
// (qwen.GrowPools).
var poolByHint = envvar.Getenv("MEMDOORLLM_POOL_HINT") == "1"

// poolSpare is the room a new pool has past its longest row, in tokens
// (MEMDOORLLM_POOL_SPARE, 512 unset): a pool is made again, its rows copied,
// when a row fills it.
// PoolSpare is poolSpare, for the engine that grows a pool.
func PoolSpare() int { return poolSpare() }

func poolSpare() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_POOL_SPARE")); err == nil && n > 0 {
		return n
	}
	return 512
}

// attendPooled is attention for B conversations' next rows with the B
// conversations' keys and values in one pool (engine.KVPooler): one RoPE
// each for q and k, one append, one attention for every row. A pool is
// made, the caches copied in, when the conversations are not in one in
// this order or it has no room. q, k, v [1, B, heads, hd] -> [1, B, H*hd].
func (a *Attention) attendPooled(b engine.Backend, ra engine.RowAttention, kp engine.KVPooler, q, k, v engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	B := len(caches)
	pool := a.pooled(kp, caches, offsets)
	// [1, B, heads, hd] -> [1, heads, B, hd]: the rows as the tokens RoPE
	// rotates, each at its own position; then [B, heads, 1, hd].
	lens := make([]int, B)
	for j, o := range offsets {
		lens[j] = o + 1
	}
	var out engine.Tensor
	if rr, ok := b.(engine.RowRoPE); ok && rowRoPE {
		// q, k and v [1, B, H, hd] are [B, H, 1, hd] in the same memory:
		// RoPE where they lie, then reshapes.
		q = rr.RoPERows(q, a.RopeDims, false, a.RopeBase, 1.0, offsets)
		k = rr.RoPERows(k, a.RopeDims, false, a.RopeBase, 1.0, offsets)
		pool.Append(b.Reshape(k, B, a.NKVHeads, 1, a.HeadDim), b.Reshape(v, B, a.NKVHeads, 1, a.HeadDim), offsets)
		out = pool.Attend(b.Reshape(q, B, a.NHeads, 1, a.HeadDim), lens, a.Scale) // [B, H, 1, hd]
	} else {
		q = ra.RoPEPositions(b.Transpose(q, 0, 2, 1, 3), a.RopeDims, false, a.RopeBase, 1.0, offsets)
		k = ra.RoPEPositions(b.Transpose(k, 0, 2, 1, 3), a.RopeDims, false, a.RopeBase, 1.0, offsets)
		pool.Append(b.Transpose(k, 2, 1, 0, 3), b.Transpose(b.Transpose(v, 0, 2, 1, 3), 2, 1, 0, 3), offsets)
		out = pool.Attend(b.Transpose(q, 2, 1, 0, 3), lens, a.Scale) // [B, H, 1, hd]
	}
	for j, c := range caches {
		c.Grow(lens[j])
	}
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, B, a.NHeads*a.HeadDim)
}

// pooled is the pool the conversations decode this step in: the one their
// caches are lent to, rows in order with room for the step, else a new
// one their keys and values are copied into.
func (a *Attention) pooled(kp engine.KVPooler, caches []*qwen.KVCache, offsets []int) engine.Pool {
	return a.pooledRoomy(kp, caches, offsets, 0)
}

// pooledRoomy is pooled, a new pool made with up to rows rows
// (engine.RoomyRows): as many past the caches' as spareBytes holds.
func (a *Attention) pooledRoomy(kp engine.KVPooler, caches []*qwen.KVCache, offsets []int, rows int) engine.Pool {
	if pool := sharedPool(caches, offsets); pool != nil && (rows == 0 || !tooRoomy(pool.Rows(), len(caches))) {
		return pool
	}
	B := len(caches)
	ks, vs := make([]engine.Tensor, B, max(B, rows)), make([]engine.Tensor, B, max(B, rows))
	room := 0
	told := 0
	for j, c := range caches {
		c.Own()
		ks[j], vs[j] = c.K, c.V
		room = max(room, offsets[j]+1)
		told = max(told, c.UpTo())
	}
	if !poolByHint {
		told = 0
	}
	room = max(room+poolSpare(), told+1)
	if rows > B {
		// A row's keys and values, f16.
		row := 2 * a.NKVHeads * room * 2 * a.HeadDim
		spare := min(rows-B, roomyPoolBytes/row)
		ks, vs = ks[:B+spare], vs[:B+spare]
	}
	pool := kp.PoolKV(ks, vs, a.NKVHeads, a.HeadDim, a.HeadDim, room)
	for j, c := range caches {
		c.Lend(pool, j, offsets[j])
	}
	return pool
}

// sharedPool is the pool caches are lent to, rows in order, with room for
// this step; nil when they are not.
func sharedPool(caches []*qwen.KVCache, offsets []int) engine.Pool {
	p, _ := caches[0].Lent()
	if p == nil || p.Rows() < len(caches) || (p.Rows() > len(caches) && engine.RowPrefix == 0 && !engine.RoomyRows) {
		return nil // more rows than caches: the pool's first rows (engine.RowPrefix, engine.RoomyRows)
	}
	for j, c := range caches {
		q, r := c.Lent()
		if q != p || r != j || c.Len() != offsets[j] || offsets[j] >= p.Room() {
			return nil
		}
	}
	return p
}

// output gates the attention rows and projects them back: [1, L, H*hd] -> [1, L, hidden].
func (a *Attention) output(b engine.Backend, out, gate engine.Tensor, L int) engine.Tensor {
	out = b.Mul(out, b.Sigmoid(b.Reshape(gate, 1, L, a.NHeads*a.HeadDim)))
	return a.OProj.Forward(b, out)
}

// roomyPoolBytes is the most a pool's spare rows take (engine.RoomyRows):
// 32 MiB a layer, 512 MiB over the 27B's 16 attention layers, which is 4
// spare rows at 1,280 tokens and none from 6,400: a spare row of a pool
// costs its whole context, a state's 150 MiB whatever the context.
const roomyPoolBytes = 32 << 20
