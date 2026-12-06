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
			}
			roomy := roomyOn(b)
			if roomy && joinInPlace(b, col) {
				for _, c := range col {
					kept = append(kept, c.Tensors()...)
				}
				break
			}
			for _, c := range col {
				c.own()
			}
			var conv, state engine.Tensor
			if roomy {
				conv, state = blk.Linear.stackRoomy(b, col, d.roomFor(B))
			}
			if conv == nil {
				conv, state = blk.Linear.stackTailsOnce(b, col), blk.Linear.stackStatesOnce(b, col)
			}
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

// roomFor is how many rows a stack made for B conversations has with
// engine.RoomyRows: half as many again, at most the batch's most (Rows).
func (d *BatchDecoder) roomFor(B int) int {
	room := B + (B+1)/2
	if d.Rows > 0 {
		room = min(room, d.Rows)
	}
	return max(room, B)
}

// joinInPlace keeps the stack caches' first conversations decoded in
// (engine.RoomyRows): the ones lent to it, which come first and in the
// stack's order, move down to their place where a conversation before
// them left, and the others, each with a tail and a state of its own, are
// written into the rows after them. False, nothing changed, when the
// stack has not that many rows, holds less than a third of them after
// (it is then made again, smaller), or the caches are not so.
func joinInPlace(b engine.Backend, col []*LinearCache) bool {
	w, ok := b.(engine.RowWriter)
	if !ok || col[0] == nil || col[0].lent == nil {
		return false
	}
	st := col[0].lent
	rows := st.conv.Shape()[0]
	if rows < len(col) || (rows >= 6 && len(col)*3 <= rows) {
		return false
	}
	n := 0 // the conversations lent to the stack
	for j, c := range col {
		switch {
		case c == nil:
			return false
		case c.lent != nil:
			if j != n || c.lent.conv != st.conv || c.lent.state != st.state || c.lent.row < j || (j > 0 && c.lent.row <= col[j-1].lent.row) {
				return false
			}
			n++
		case c.Conv == nil || c.State == nil:
			return false
		}
	}
	joinsInPlace++
	// Downward, in order: a row is read before a later move writes it.
	for j, c := range col[:n] {
		if c.lent.row != j {
			c.MoveRow(b, j)
		}
	}
	for j := n; j < len(col); j++ {
		c := col[j]
		w.WriteRow(st.conv, j, c.Conv)
		w.WriteRow(st.state, j, c.State)
		c.Conv, c.State = nil, nil
		c.lent = &lentRow{b: st.b, conv: st.conv, state: st.state, row: j}
	}
	return true
}

// stackRoomy is the tails and the states of caches in the first rows of
// stacks of room rows, each row written once; nil when the backend does
// not write rows in place.
func (d *GatedDeltaNet) stackRoomy(b engine.Backend, caches []*LinearCache, room int) (conv, state engine.Tensor) {
	w, ok := b.(engine.RowWriter)
	if !ok {
		return nil, nil
	}
	convDim := 2*d.KHeads*d.KDim + d.VHeads*d.VDim
	conv, state = engine.Zeros(b, room, d.ConvK-1, convDim), engine.Zeros(b, room, d.VHeads, d.VDim, d.KDim)
	for j, c := range caches {
		if c == nil {
			continue
		}
		if c.Conv != nil {
			w.WriteRow(conv, j, c.Conv)
		}
		if c.State != nil {
			w.WriteRow(state, j, c.State)
		}
	}
	return conv, state
}

// roomyOn: engine.RoomyRows on a backend whose steps read and write a
// stack's first rows (engine.PrefixWriter).
func roomyOn(b engine.Backend) bool {
	_, ok := b.(engine.PrefixWriter)
	return ok && engine.RoomyRows
}

var joinsInPlace int

// JoinsInPlace counts the layers' stacks conversations joined or left in
// place (engine.RoomyRows), for tests.
func JoinsInPlace() int { return joinsInPlace }
