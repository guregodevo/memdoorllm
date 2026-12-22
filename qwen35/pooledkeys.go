package qwen35

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// PooledKeysWanted is MEMDOORLLM_POOLED_KEYS=1: Qwen4's indexers keep each
// finished block's key in its last slot (Indexer.Pooled), for a server
// whose every step is batched (SetPooledKeys). A decode step at 32k tokens
// made every block's key again, 8,000 of them at each indexed layer: ~1.7
// ms of a 14.7 ms step on an RTX 3090 (2026-12-22). The key is kept in the
// cache's f16 where it was f32: other bits.
func PooledKeysWanted() bool { return envvar.Getenv("MEMDOORLLM_POOLED_KEYS") == "1" }

// SetPooledKeys sets Indexer.Pooled on every indexer of m, before any
// conversation is read: a cache's slots mean one thing for its life.
func (m *Model) SetPooledKeys(b engine.Backend, on bool) bool {
	_, rg := b.(engine.RowGatherer)
	_, rr := b.(engine.RelRows)
	_, pr := b.(engine.PositionsRoPE)
	_, kp := b.(engine.KVPooler)
	on = on && rg && rr && pr && kp
	for _, l := range m.Blocks {
		if l.indexed != nil {
			l.indexed.Idx.Pooled = on
		}
	}
	if m.mtp != nil && m.mtp.layer.indexed != nil {
		m.mtp.layer.indexed.Idx.Pooled = on
	}
	return on
}

// poolChunk is a chunk's raw keys raw [1, 1, L, Dim] at offset with each
// block that ends in it keyed in its last slot (Indexer.Pooled): the
// block's cells before the chunk from cache st. The key is the one blocks
// makes from the same cells. It is f32 of values the cache's f16 holds as
// they are: a Concat of f16 along tokens is a cache append on ggml (a
// buffer with room, 194 MiB a layer at 3k tokens).
func (x *Indexer) poolChunk(b engine.Backend, raw engine.Tensor, st *qwen.KVCache, offset, L int, like engine.Tensor) engine.Tensor {
	r := x.Ratio
	T := offset + L
	first, nc := offset/r, T/r
	if nc <= first {
		return raw
	}
	half := func(t engine.Tensor) engine.Tensor { return b.Cast(b.Cast(t, engine.F16), engine.F32) }
	raw = half(raw)          // as the cache keeps it
	lead := offset - first*r // the first block's cells before the chunk
	cells := b.Slice(raw, 2, 0, nc*r-offset)
	if lead > 0 {
		cells = b.Concat(b.Cast(b.Slice(st.K, 2, first*r, offset), engine.F32), cells, 2)
	}
	n := nc - first
	rows := b.Reshape(cells, 1, n, r, x.Dim)
	mean := b.Mean(rows, 2)
	if rr, ok := b.(engine.RawReader); ok {
		mean = b.Cast(mean, rr.DTypeOf(like))
	}
	keys := x.KNorm.Forward(b, mean)
	keys = b.RoPE(b.Reshape(keys, 1, 1, n, x.Dim), x.RopeDims, false, x.RopeBase, float32(r), first)
	keys = b.Reshape(half(keys), 1, n, 1, x.Dim)
	out := b.Reshape(b.Concat(b.Slice(rows, 2, 0, r-1), keys, 2), 1, 1, n*r, x.Dim)
	out = b.Slice(out, 2, lead, n*r)
	if nc*r < T {
		out = b.Concat(out, b.Slice(raw, 2, nc*r-offset, L), 2)
	}
	return out
}

// pooledBlocks are the keys of the nb blocks finished in all [.., 1, T,
// Dim] (Indexer.Pooled): every Ratio-th slot's -> [.., nb, Dim].
func (x *Indexer) pooledBlocks(b engine.Backend, all engine.Tensor, nb int) engine.Tensor {
	r := x.Ratio
	B := all.Shape()[0]
	cells := b.Reshape(b.Slice(all, 2, 0, nb*r), B, nb, r, x.Dim)
	return b.Reshape(b.Slice(cells, 2, r-1, r), B, nb, x.Dim)
}

// poolStep is B rows' new raw keys k [B, 1, 1, Dim] with each row whose
// token ends a block given the block's key instead (Indexer.Pooled): its
// first Ratio-1 cells from pool, the row's own key last, as poolChunk
// makes it.
func (x *Indexer) poolStep(b engine.Backend, pool engine.Pool, k engine.Tensor, offsets []int, like engine.Tensor) engine.Tensor {
	r, B := x.Ratio, len(offsets)
	rr := b.(engine.RelRows)
	keys := b.Slice(pool.Tensors()[0], 0, 0, B) // [B, 1, room, Dim]
	room := pool.Room()
	blk := rr.StepRowInts(offsets, func(o []int) []int32 {
		v := make([]int32, len(o))
		for j, p := range o {
			v[j] = int32(p / r)
		}
		return v
	}, B)
	cur := b.(engine.RowGatherer).RowsAt(b.Reshape(keys, B, room/r, r*x.Dim), blk) // [B, 1, r*Dim]
	own := b.Cast(b.Cast(b.Reshape(k, B, 1, x.Dim), engine.F16), engine.F32)       // as the cache keeps it
	cells := b.Concat(b.Slice(b.Reshape(cur, B, r, x.Dim), 1, 0, r-1), own, 1)     // [B, r, Dim]
	mean := b.Reshape(b.Mean(b.Reshape(cells, B, 1, r, x.Dim), 2), B, 1, x.Dim)    // as poolChunk's
	if rr2, ok := b.(engine.RawReader); ok {
		mean = b.Cast(mean, rr2.DTypeOf(like))
	}
	key := x.KNorm.Forward(b, mean)
	key = b.(engine.PositionsRoPE).RoPEAt(b.Reshape(key, 1, 1, B, x.Dim), x.RopeDims, false, x.RopeBase, float32(r), blk)
	flag := func(end bool) engine.Tensor {
		return rr.StepRowFloats(offsets, func(o []int) []float32 {
			v := make([]float32, len(o))
			for j, p := range o {
				if ((p+1)%r == 0) == end {
					v[j] = 1
				}
			}
			return v
		}, B, 1, 1, 1)
	}
	key = b.Reshape(b.Cast(b.Cast(key, engine.F16), engine.F32), B, 1, 1, x.Dim)
	kk := b.Reshape(k, B, 1, 1, x.Dim)
	return b.Add(b.Mul(key, flag(true)), b.Mul(kk, flag(false)))
}
