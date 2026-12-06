package qwen35

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// joinAhead stacks the conversations' recurrent states and pools their keys
// and values before a batched step, a few layers at a time (qwen.Mover),
// and frees each row's own copy of those layers once their stacks and
// pools hold it. The step then reads the stacks and pools as they are, and
// is recorded on them at once. Built inside the step, every row was held
// twice until the step's graph had run (its own copy beside its row of the
// stack or pool), with the step's new states beside both: 16 conversations
// of the 27B on a 32 GB card ran out of memory there (memdoorllm#95). A layer
// whose rows are already stacked or pooled in this order is left as it is.
func (d *BatchDecoder) joinAhead(b engine.Backend, caches [][]qwen.LayerCache, offsets []int) {
	sw, ok := b.(engine.Sweeper)
	if !ok {
		return
	}
	kp, pools := b.(engine.KVPooler)
	if _, ok := b.(engine.RowAttention); !ok {
		pools = false
	}
	B := len(caches)
	m := qwen.NewMover(sw)
	engine.RowsTogether(b, func() { d.joinLayers(b, sw, kp, pools, caches, offsets, B, m) })
	m.Done() // the last layers' copies run, then their rows' own copies are freed
}

func (d *BatchDecoder) joinLayers(b engine.Backend, sw engine.Sweeper, kp engine.KVPooler, pools bool, caches [][]qwen.LayerCache, offsets []int, B int, m *qwen.Mover) {
	for i, blk := range d.m.Blocks {
		var old, kept []engine.Tensor
		switch {
		case blk.Linear != nil:
			col := make([]*LinearCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*LinearCache)
			}
			if col[0].lentStack(col) != nil {
				continue
			}
			for _, c := range col {
				old = append(old, c.Tensors()...)
				c.own()
			}
			conv, state := blk.Linear.stackTailsOnce(b, col), blk.Linear.stackStatesOnce(b, col)
			for j, c := range col {
				c.Conv, c.State = nil, nil
				c.lent = &lentRow{b: b, conv: conv, state: state, row: j}
				kept = append(kept, c.Tensors()...)
			}
		case blk.Attn != nil && pools:
			col := make([]*qwen.KVCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*qwen.KVCache)
			}
			if sharedPool(col, offsets) != nil {
				continue
			}
			for _, c := range col {
				old = append(old, c.Tensors()...)
			}
			kept = blk.Attn.pooled(kp, col, offsets).Tensors()
		default:
			continue
		}
		m.Moved(old, kept)
	}
}

// stackTailsOnce is stackTails with each row copied once into a stack made
// at its size (engine.RowWriter); stackTails concatenates row after row, so
// row k is copied B-k+1 times: 20 rows of the 27B joining took ~217 ms
// (RTX 5090, 2026-12-04).
func (d *GatedDeltaNet) stackTailsOnce(b engine.Backend, caches []*LinearCache) engine.Tensor {
	convDim := 2*d.KHeads*d.KDim + d.VHeads*d.VDim
	if t, ok := stackOnce(b, caches, func(c *LinearCache) engine.Tensor { return c.Conv }, d.ConvK-1, convDim); ok {
		return t
	}
	return d.stackTails(b, caches)
}

// stackStatesOnce is stackStates as stackTailsOnce is stackTails.
func (d *GatedDeltaNet) stackStatesOnce(b engine.Backend, caches []*LinearCache) engine.Tensor {
	if t, ok := stackOnce(b, caches, func(c *LinearCache) engine.Tensor { return c.State }, d.VHeads, d.VDim, d.KDim); ok {
		return t
	}
	return d.stackStates(b, caches)
}

// stackOnce is [B, row...] of zeros with each cache's part written into its
// row; false when the backend does not write rows in place.
func stackOnce(b engine.Backend, caches []*LinearCache, part func(c *LinearCache) engine.Tensor, row ...int) (engine.Tensor, bool) {
	w, ok := b.(engine.RowWriter)
	if !ok || len(caches) < 2 {
		return nil, false
	}
	out := engine.Zeros(b, append([]int{len(caches)}, row...)...)
	for j, c := range caches {
		if c == nil {
			continue
		}
		if t := part(c); t != nil {
			w.WriteRow(out, j, t)
		}
	}
	return out, true
}
