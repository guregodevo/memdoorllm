package qwen35

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"slices"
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
	for i, blk := range d.m.JoinLayers() {
		var old, kept []engine.Tensor
		switch {
		case blk.Linear != nil:
			col := make([]*LinearCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*LinearCache)
			}
			had := 0
			if col[0] != nil && col[0].lent != nil {
				had = col[0].lent.conv.Shape()[0]
			}
			if col[0].lentStack(col) != nil && !(roomyOn(b) && tooRoomy(had, B)) {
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
			d.Forget() // the kept steps run on the stack this one replaces
			for _, c := range col {
				c.own()
			}
			var conv, state engine.Tensor
			if roomy {
				conv, state = blk.Linear.stackRoomy(b, col, d.roomFor(B, had))
			}
			if conv == nil {
				conv, state = blk.Linear.stackTailsOnce(b, col), blk.Linear.stackStatesOnce(b, col)
			}
			for j, c := range col {
				c.Conv, c.State = nil, nil
				c.lent = &lentRow{b: b, conv: conv, state: state, row: j}
				kept = append(kept, c.Tensors()...)
			}
		case blk.Attn != nil && blk.Attn.cells != nil:
			continue // joined (cells.join)
		case blk.Attn != nil && pools:
			col := make([]*qwen.KVCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*qwen.KVCache)
			}
			had := 0
			if p, _ := col[0].Lent(); p != nil {
				had = p.Rows()
			}
			if sharedPool(col, offsets) != nil && !(roomyOn(b) && tooRoomy(had, B)) {
				continue
			}
			for _, c := range col {
				old = append(old, c.Tensors()...)
			}
			if roomy := roomyOn(b); roomy && joinPoolInPlace(col, offsets) {
				p, _ := col[0].Lent()
				kept = p.Tensors()
			} else if roomy {
				d.Forget() // the kept steps run on the pool this one replaces
				kept = blk.Attn.pooledRoomy(kp, col, offsets, d.roomFor(B, had)).Tensors()
			} else {
				kept = blk.Attn.pooled(kp, col, offsets).Tensors()
			}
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
	placeWithRows(b, caches)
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

// placeWithRows makes the device holding the rows of caches the current
// one (engine.PlaceWith), for the stack made next to hold them there. Made
// on the device of the layer run last, a split model's stacks of 40 rows
// of Qwen4-35B moved their layers' ops to the other GPU (an illegal memory
// access); up to 32, under the backend's bound for copies, were copied
// across at each step.
func placeWithRows(b engine.Backend, caches []*LinearCache) {
	for _, c := range caches {
		if c == nil {
			continue
		}
		if c.State != nil {
			engine.PlaceWith(b, c.State)
			return
		}
		if c.Conv != nil {
			engine.PlaceWith(b, c.Conv)
			return
		}
	}
}

// roomySpare is the most rows a stack or a pool keeps free
// (engine.RoomyRows): a conversation that left holds its own copy of its
// row, so a free row is memory held twice, 150 MiB of states a row of the
// 27B and its keys and values (104 MiB at 1,280 tokens). With no bound a
// batch of 20 that emptied held 2.8 GB more at its peak (RTX 5090,
// 2026-12-06).
const roomySpare = 4

// roomFor is how many rows a stack made for B conversations has with
// engine.RoomyRows: half as many again, at most roomySpare more and at
// most the batch's most (Rows). had is the rows of the stack it replaces,
// 0 for none: one that had too many free is made with half the spare, so
// that the next conversation to leave does not make it again.
func (d *BatchDecoder) roomFor(B, had int) int {
	spare := min((B+1)/2, roomySpare)
	if tooRoomy(had, B) {
		spare = min(spare, roomySpare/2)
	}
	room := B + spare
	if d.Rows > 0 {
		room = min(room, d.Rows)
	}
	return max(room, B)
}

// tooRoomy: a stack of rows rows holds B conversations and more free rows
// than roomySpare.
func tooRoomy(rows, B int) bool { return rows-B > roomySpare }

// joinInPlace keeps the stack some of caches' conversations decoded in
// (engine.RoomyRows): the ones lent to it move to their place, row j for
// conversation j, and the others, each with a tail and a state of its
// own, are written into theirs. False, nothing changed, when the
// stack has not that many rows, has more than roomySpare free after (it
// is then made again, smaller), or the caches are not so.
func joinInPlace(b engine.Backend, col []*LinearCache) bool {
	w, ok := b.(engine.RowWriter)
	if !ok || col[0] == nil || col[0].lent == nil {
		return false
	}
	st := col[0].lent
	rows := st.conv.Shape()[0]
	if rows < len(col) || tooRoomy(rows, len(col)) {
		return false
	}
	at := make([]int, len(col)) // each conversation's row of the stack, -1 with a tail and a state of its own
	for j, c := range col {
		switch {
		case c == nil:
			return false
		case c.lent != nil:
			if c.lent.conv != st.conv || c.lent.state != st.state {
				return false
			}
			at[j] = c.lent.row
		case c.Conv == nil || c.State == nil:
			return false
		default:
			at[j] = -1
		}
	}
	moves, ok := rowMoves(at)
	if !ok {
		return false
	}
	joinsInPlace++
	for _, j := range moves {
		col[j].MoveRow(b, j)
	}
	for j, c := range col {
		if at[j] >= 0 {
			continue
		}
		w.WriteRow(st.conv, j, c.Conv)
		w.WriteRow(st.state, j, c.State)
		c.Conv, c.State = nil, nil
		c.lent = &lentRow{b: st.b, conv: st.conv, state: st.state, row: j}
	}
	return true
}

// rowMoves is the order in which the conversations of a stack move to
// their place: at[j] is conversation j's row now, -1 for one not in the
// stack, and its place is row j. Each move's row is free when it is made:
// no conversation still to move is read after its row is written. False
// when two conversations hold one row or the moves go round in a circle
// (two rows exchanged), which a stack does not do in place.
func rowMoves(at []int) (moves []int, ok bool) {
	cur := slices.Clone(at)
	held := map[int]bool{} // the rows conversations are in
	left := 0
	for j, r := range cur {
		if r < 0 {
			continue
		}
		if held[r] {
			return nil, false
		}
		held[r] = true
		if r != j {
			left++
		}
	}
	for left > 0 {
		moved := false
		for j, r := range cur {
			if r < 0 || r == j || held[j] {
				continue
			}
			moves = append(moves, j)
			delete(held, r)
			held[j], cur[j] = true, j
			left--
			moved = true
		}
		if !moved {
			return nil, false
		}
	}
	return moves, true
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
	placeWithRows(b, caches)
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

// joinPoolInPlace is joinInPlace for a layer's pool of keys and values:
// the conversations lent to it move to their place and the others are
// written into theirs. False, nothing changed, when the
// pool has not that many rows or not the room for a conversation's
// tokens and this step's, has more than roomySpare rows free after, or
// the caches are not so.
func joinPoolInPlace(col []*qwen.KVCache, offsets []int) bool {
	p, _ := col[0].Lent()
	if p == nil {
		return false
	}
	w, ok := p.(engine.PoolRowWriter)
	rows := p.Rows()
	if !ok || rows < len(col) || tooRoomy(rows, len(col)) {
		return false
	}
	at := make([]int, len(col)) // each conversation's row of the pool, -1 with keys and values of its own
	for j, c := range col {
		if c.Len() != offsets[j] || offsets[j] >= p.Room() {
			return false
		}
		at[j] = -1
		if q, r := c.Lent(); q != nil {
			if q != p {
				return false
			}
			at[j] = r
		} else if c.Len() > 0 && c.K == nil {
			return false // parked
		}
	}
	moves, ok := rowMoves(at)
	if !ok {
		return false
	}
	for _, j := range moves {
		col[j].MoveRow(nil, j)
	}
	for j, c := range col {
		if at[j] >= 0 {
			continue
		}
		if c.Len() > 0 {
			w.SetRow(j, c.K, c.V)
		}
		c.Lend(p, j, offsets[j])
	}
	return true
}
