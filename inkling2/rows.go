package inkling2

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A batched step on a backend that pools rows (engine.RelRows) reads the B
// conversations as one: for every layer visit, their keys and values are
// the rows of one pool and each short convolution's windows one [B, C, K]
// tensor, so that the attention, the cache writes and the convolutions
// are a few operations for every row instead of a few for each. Every
// row's next token goes to the same slot of the pool: the distance from
// the query to a slot is then the same in every row, and what tells the
// rows apart is only where each one's keys begin (a mask). The step's
// graph does not depend on B but through its shapes, which lets it be
// recorded once and run again (BatchDecoder).

// rowsOn is MEMDOORLLM_INKLING_ROWS=1, read at the load: a batched step on
// pooled rows, recorded where the backend records. Off, the default until
// it is measured on a GPU, a batched step reads each conversation's own
// caches and is computed as usual, as before.
func rowsOn() bool { return envvar.Getenv("MEMDOORLLM_INKLING_ROWS") == "1" }

// rowBucket is the slot multiple a batched step reads a pool to, the
// slots past its rows' masked: the step's graph is the same until its rows
// pass the bucket, and is recorded again there. As the ggml backend reads
// a one-conversation step's caches (its replayBucket).
const rowBucket = 256

// ringPad is the slot multiple of a ring: a ring of the tiny model's
// window of 8 read 8 slots, and the f16 product over so few gave other
// sums on the CPU than a step alone (3% of the largest logit at the first
// step); over 32 or more the same bits (measured).
const ringPad = 32

// rowSpare is the room a pool has past its longest row, in slots
// (MEMDOORLLM_POOL_SPARE, 512 unset, as Qwen3.5's pools): a batch whose rows
// fill it is pooled again.
func rowSpare() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_POOL_SPARE")); err == nil && n > 0 {
		return n
	}
	return 512
}

// ringFit is MEMDOORLLM_INKLING_RING_FIT, on unless 0: a sliding visit's
// ring on fixed rows has room for what its rows reach by the ends of their
// replies when that is less than the window, not for the window.
func ringFit() bool { return envvar.Getenv("MEMDOORLLM_INKLING_RING_FIT") != "0" }

// ringNeed is the slots a ring of rb's rows needs (ringFit): the most
// tokens a row holds by the end of its reply, plus one. 0 when ringFit is
// off or a row's end is not known.
func ringNeed(rb *rowBatch) int {
	if !ringFit() {
		return 0
	}
	need := 0
	for _, cs := range rb.rows {
		if cs == nil {
			continue
		}
		x := cs[0].(*VisitCache)
		if x.upTo <= 0 {
			return 0
		}
		need = max(need, x.upTo+1)
	}
	return need
}

// ringGrow is MEMDOORLLM_INKLING_RING_GROW, 1.5 unless set (0 or 1 turns
// it off): a fitted ring that outgrows the last one fitted gets this many
// times that one's room, at most the window, as a growing array doubles. A
// conversation's next turn reaches a little past the ring its last turn
// fitted, and every row was taken back and stacked again: 16 agents grew
// rings 608, 736, 768, 800, 832 slots, each time ~0.55 s with the step
// recorded again; with 1.5, 247.6 → 291.0 chunks/s (Inkling 2 Mini, RTX
// 5090). A first fit stays tight: 64 short prompts at 64 rows need it.
var ringGrow = func() float64 {
	v, set := envvar.Lookup("MEMDOORLLM_INKLING_RING_GROW")
	if !set {
		return 1.5
	}
	f, _ := strconv.ParseFloat(v, 64)
	return f
}()

// fitRing is the room of the sliding visits' rings for rows that reach
// need, at most window (ringGrow).
func (c *ctx) fitRing(need, window int) int {
	room := (need + ringPad - 1) / ringPad * ringPad
	if ringGrow > 1 && c.lastRing > 0 && room > c.lastRing {
		room = min(window, max(room, (int(float64(c.lastRing)*ringGrow)+ringPad-1)/ringPad*ringPad))
	}
	c.lastRing = room
	return room
}

// rowBatch is B conversations decoding together on pooled rows.
type rowBatch struct {
	// keeping: a row taken back now may leave the batch with no row
	// (BatchDecoder.KeepIfEmptied, keepEmpty).
	keeping bool
	ring    int // the sliding visits' fitted ring (fitRing), 0 before
	c       *ctx
	rows    [][]qwen.LayerCache // each conversation's caches, in the batch's order
	visits  []*visitRows
	// base is each row's length when it was pooled, and t the steps
	// decoded since: row j is at base[j]+t.
	base []int
	t    int
	gone bool // released: the rows are their caches' again
	// fixed: a row a slot, held while the slot has no reply (fixedRows).
	// rows[j] is nil for a row that holds no conversation: it is computed
	// with the others and read by no one, its slots masked, until a
	// conversation joins it (VisitCache.Join). A conversation that leaves
	// takes back its row alone (takeRow), and the pools and the recorded
	// step stay.
	fixed bool
	// onRelease ends what reads the pools (the recorded step).
	onRelease func()

	// The step being built: the rows' offsets, whether it is recorded,
	// and its inputs by what they are, made once for every visit that
	// reads the same.
	// parked is the rows whose reply ended and whose cells stay (parkOn).
	parked map[int]*parkedRow

	// cells is the rows' cells by the tokens a row keeps: the sliding
	// visits' by their window, the full visits' at 0 (cellsOn).
	cells map[int]*rowCells

	offs      []int
	recording bool
	inputs    map[string]engine.Tensor
	// p: the step being built computes the first p rows only (a recorded
	// step over the rows in use, BatchDecoder.StepFirst); 0, every row.
	// The pools and the windows keep every row: the step reads and writes
	// their first p. unwritten: a window's first rows could not be
	// written in place, and the step is not to be kept.
	p         int
	unwritten bool
}

// width is the rows the step being built computes.
func (rb *rowBatch) width() int {
	if rb.p > 0 {
		return rb.p
	}
	return len(rb.rows)
}

// beginFirst is beginStep for a recorded step over the first p rows.
func (rb *rowBatch) beginFirst(offsets []int, p int) {
	rb.beginStep(offsets, true)
	rb.p, rb.unwritten = p, false
}

// endFirst ends the forward of a step over the first rows, and reports
// whether every window took its new rows.
func (rb *rowBatch) endFirst() bool {
	rb.p = 0
	return !rb.unwritten
}

// shifted keeps a visit's windows after a step shifted the new token in:
// in their place, or over their first rows for a step of those.
func (rb *rowBatch) shifted(vr *visitRows, slot int, window engine.Tensor) {
	if rb.p == 0 {
		vr.conv[slot] = window
		return
	}
	pw, ok := rb.c.Backend.(engine.PrefixWriter)
	if !ok || !pw.WritePrefix(vr.conv[slot], window) {
		rb.unwritten = true
	}
}

// visitRows is one layer visit of a batch.
type visitRows struct {
	kp, vp engine.Tensor // the pool (engine.RelRows)
	// at is the slot of the rows' next token when they were pooled, room
	// the slots a row has.
	at, room int
	// ring: a sliding visit's pool is a ring of its window's slots, the
	// token of slot s at s mod room. It holds what the window reaches and
	// never fills: kept as a line, every row kept the slots of its whole
	// history and of the pool's spare, up to 2,816 a row for a window of
	// 1,024 on the published model (2026-11-28).
	ring bool
	// window is the visit's sliding window, 0 on a full one. On fixed rows
	// a full visit's pool is a ring too, of its rows' longest and the
	// spare: a conversation joins it whatever slot the batch is at.
	window int
	// starts is each row's first slot that holds a position.
	starts []int
	// conv is each convolution's windows, [B, C, K]; nil for one the
	// layer does not use.
	conv [convSlots]engine.Tensor
	// to is one past the last slot the last step read.
	to int
	// cells: the pool is a store of cells the rows share (cellsOn), kp and
	// vp [1, G, cells, D], and cells lists each row's. cols is the slots a
	// read lists.
	cells *rowCells
	cols  int
}

type rowLent struct {
	batch      *rowBatch
	row, visit int
}

// PoolBytes is the device memory the pools of rows rows take on fixed rows
// (poolRows) while the longest reply ends at longest tokens: in each
// sliding visit a ring of the window a row, in each full visit room for
// longest tokens and the pool's spare, by rowBucket, a row; f16 keys and
// values. Inkling 2 Mini: 160 MiB of rings and 32 KiB a token a row. A
// ring has room for longest tokens and one when that is less than the
// window (ringFit).
func (m *Model) PoolBytes(rows, longest int) int64 {
	sliding, full, ring, room := m.poolShape(longest)
	return int64(rows) * (sliding*ring + full*room)
}

// VisitPoolBytes is the largest of PoolBytes' pools of one visit: poolRows
// makes a visit's pool, copies the rows into it and frees their caches,
// visit by visit.
func (m *Model) VisitPoolBytes(rows, longest int) int64 {
	_, _, ring, room := m.poolShape(longest)
	return int64(rows) * max(ring, room)
}

// poolShape is PoolBytes' visits and the bytes a row of each takes: the
// sliding visits and a ring's, the full visits and a room's.
func (m *Model) poolShape(longest int) (sliding, full, ring, room int64) {
	cfg := m.Cfg
	for _, li := range cfg.visitLayers() {
		if m.Layers[li].Sliding {
			sliding++
		} else {
			full++
		}
	}
	slots := int64((cfg.Window + ringPad - 1) / ringPad * ringPad)
	if ringFit() && longest > 0 && longest+1 < cfg.Window {
		slots = int64((longest + 1 + ringPad - 1) / ringPad * ringPad)
	}
	tokens := int64((longest + rowSpare() + rowBucket - 1) / rowBucket * rowBucket)
	ring = slots * 2 * int64(cfg.SWAKVHeads) * int64(cfg.SWAHeadDim) * 2
	room = tokens * 2 * int64(cfg.KVHeads) * int64(cfg.HeadDim) * 2
	return sliding, full, ring, room
}

// CacheBytes is the device memory a conversation's own caches take after
// a prompt of tokens is read, before it joins a batch's rows (each visit's
// keys and values whole, f16).
func (m *Model) CacheBytes(tokens int) int64 { return int64(tokens) * m.cachedBytes() }

// visitLayers is the layer of each visit, in the order of the visits.
func (cfg Config) visitLayers() []int {
	var out []int
	for i := 0; i < cfg.CoreStart; i++ {
		out = append(out, i)
	}
	for p := 0; p < cfg.Passes; p++ {
		for i := cfg.CoreStart; i < cfg.CoreEnd; i++ {
			out = append(out, i)
		}
	}
	for i := cfg.CoreEnd; i < cfg.Layers; i++ {
		out = append(out, i)
	}
	return out
}

// poolRows lends the conversations' caches to a new batch, rows in their
// order; nil when the backend does not pool or a conversation has nothing
// to pool yet. The caches move: their keys and values are freed once the
// pool holds them, visit by visit, so that the two are never all held at
// once. With on (fixed rows), a row whose on is false holds no
// conversation: its caches stay as they are, its slots are masked and its
// convolution windows are zeros; every visit's pool is a ring.
func (m *Model) poolRows(caches [][]qwen.LayerCache, on []bool) *rowBatch {
	c := m.c
	if c.rows == nil || len(caches) < 1 {
		return nil
	}
	B := len(caches)
	live := func(j int) bool { return on == nil || on[j] }
	first := -1
	for j, cs := range caches {
		if !live(j) {
			continue
		}
		if first < 0 {
			first = j
		}
		for _, x := range cs {
			x.(*VisitCache).own()
		}
	}
	if first < 0 {
		return nil
	}
	layers := m.Cfg.visitLayers()
	for v := range layers {
		head := caches[first][v].(*VisitCache)
		for j, cs := range caches {
			if !live(j) {
				continue
			}
			x := cs[v].(*VisitCache)
			x.atLength(c)
			if x.K == nil || x.V == nil || x.K.Shape()[2] != x.steps-x.first {
				return nil
			}
			for slot := range x.Conv {
				if (x.Conv[slot] == nil) != (head.Conv[slot] == nil) {
					return nil
				}
			}
		}
	}
	rb := &rowBatch{c: c, rows: make([][]qwen.LayerCache, B), base: make([]int, B), fixed: on != nil}
	for j, cs := range caches {
		if live(j) {
			rb.rows[j] = cs
			rb.base[j] = cs[0].Len()
		}
	}
	for v, li := range layers {
		l := m.Layers[li]
		ks, vs := make([]engine.Tensor, B), make([]engine.Tensor, B)
		held := make([]int, B)
		at, upTo := 0, 0
		for j, cs := range rb.rows {
			if cs == nil {
				continue
			}
			x := cs[v].(*VisitCache)
			if l.Sliding {
				// The pool is a ring of the window, what a token reads: a
				// mark's window is gone once the ring passes it, so the
				// latest keeps a copy and the others go.
				x.window = m.Cfg.Window
				x.keepMarksPooled()
				x.dropFront(m.Cfg.Window, x.K.Shape()[2]-(m.Cfg.Window-1))
			}
			ks[j], vs[j], held[j] = x.K, x.V, x.K.Shape()[2]
			at = max(at, held[j])
			upTo = max(upTo, x.upTo)
		}
		room := at + rowSpare()
		if rb.fixed {
			// A full visit's ring holds every row's reply to its end: a
			// ring that fills makes every row's pool again, the old ones
			// held meanwhile.
			room = max(room, upTo+1)
		}
		room = (room + rowBucket - 1) / rowBucket * rowBucket
		ring := l.Sliding || rb.fixed
		vr := &visitRows{at: at, room: room, ring: ring, starts: make([]int, B)}
		if l.Sliding {
			vr.room = (m.Cfg.Window + ringPad - 1) / ringPad * ringPad
			vr.window = m.Cfg.Window
			if need := ringNeed(rb); rb.fixed && need > 0 && need < m.Cfg.Window && !cellsHere(c, rb) {
				if rb.ring == 0 {
					rb.ring = c.fitRing(need, vr.room)
				}
				vr.room = rb.ring
			}
		}
		if rc, ok := c.rows.(engine.RelCells); ok && rb.fixed && cellsOn() && rc.CellsOn(ks[first].Shape()[3]) {
			// The slots a read lists cost no memory: a full visit lists
			// cellRoom of them, and a longer prompt takes blocks, the
			// pool and its recorded step as they are. The store has the
			// blocks of cellTokens tokens a row.
			window, cap := 0, cellsFor(B, vr.room)
			if l.Sliding {
				window = m.Cfg.Window
				// The blocks of what the rows reach by the ends of their
				// replies, as a fitted ring's slots: 40 windows held for
				// good left no room for the conversations that wait.
				if need := ringNeed(rb); need > 0 && need < m.Cfg.Window {
					cap = cellsFor(B, need)
				} else if readOnCells() {
					cap = cellsFor(B, vr.room+keepMore) // a reply's tokens past the window
				}
			} else {
				cap = cellsFor(B, max(at+rowSpare(), cellTokens()))
				vr.room = max(vr.room, cellRoom())
			}
			if rb.cells == nil {
				rb.cells = map[int]*rowCells{}
			}
			if rb.cells[window] == nil {
				same := 0
				for _, lj := range layers {
					if m.Layers[lj].Sliding == l.Sliding {
						same++
					}
				}
				rb.cells[window] = newRowCells(B, cap, window, same)
			}
			vr.cells, vr.cols = rb.cells[window], (vr.room+cellCols-1)/cellCols*cellCols
			sh := ks[first].Shape()
			vr.kp, vr.vp = rc.RelCells(sh[1], sh[3], cap)
			CellStores++
			for j := range ks {
				if ks[j] != nil {
					writeRuns(c, vr, ks[j], vs[j], vr.cells.hold(j, held[j]))
				}
			}
		} else {
			vr.kp, vr.vp = c.rows.RelPool(ks, vs, at, vr.room)
		}
		for j := range caches {
			vr.starts[j] = at - held[j]
		}
		head := caches[first][v].(*VisitCache)
		for slot := range vr.conv {
			if head.Conv[slot] == nil {
				continue
			}
			// A run of rows with no conversation is one tensor of zeros:
			// a tensor from the host for each empty row, slot and visit
			// was 10,000 uploads at 12 conversations on 40 rows, half of
			// this function's time (finding 245).
			sh := head.Conv[slot].Shape()
			var parts []engine.Tensor
			for j := 0; j < len(rb.rows); {
				if cs := rb.rows[j]; cs != nil {
					parts = append(parts, cs[v].(*VisitCache).Conv[slot])
					j++
					continue
				}
				run := j
				for j < len(rb.rows) && rb.rows[j] == nil {
					j++
				}
				parts = append(parts, zeros(c, append([]int{j - run}, sh[1:]...)...))
			}
			vr.conv[slot] = parts[0]
			for _, w := range parts[1:] {
				vr.conv[slot] = c.Concat(vr.conv[slot], w, 0)
			}
		}
		var homes []engine.Tensor
		for j, cs := range rb.rows {
			if cs == nil {
				continue
			}
			x := cs[v].(*VisitCache)
			homes = append(homes, x.K, x.V)
			// A step of the batch is a forward of one token, which keeps
			// no span of the pass before (begin).
			x.K, x.V, x.Conv, x.last = nil, nil, [convSlots]engine.Tensor{}, nil
			x.lent = &rowLent{batch: rb, row: j, visit: v}
		}
		rb.visits = append(rb.visits, vr)
		if fr, ok := c.Backend.(engine.Freer); ok {
			fr.Free(homes...) // after the copies into the pool, which it computes first
		}
	}
	return rb
}

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// release gives every row its caches back: its keys and values from the
// pool, as caches of their own, and its convolution windows, visit by
// visit, each pool freed as soon as its rows are copied out. The rows'
// new tensors are pinned here: a release asked by one conversation (a
// prompt read alone) takes back the others too, whose sessions pin
// nothing until their next step.
func (rb *rowBatch) release() {
	if rb.gone {
		return
	}
	for len(rb.parked) > 0 {
		for j := range rb.parked {
			rb.unparkRow(j)
			break
		}
	}
	rb.gone = true
	if rb.onRelease != nil {
		rb.onRelease()
	}
	c := rb.c
	sw, _ := c.Backend.(engine.Sweeper)
	fr, _ := c.Backend.(engine.Freer)
	for v, vr := range rb.visits {
		var made []engine.Tensor
		for j := range rb.rows {
			made = append(made, rb.giveBack(v, vr, j)...)
		}
		if fr != nil {
			fr.Free(vr.kp, vr.vp) // after the rows' copies, which it computes first
		}
		if sw != nil {
			sw.Pin(made...)
			for _, w := range vr.conv {
				if w != nil {
					sw.Unpin(w)
				}
			}
		}
	}
	rb.visits = nil
}

// giveBack gives row j of visit v its cache back, the keys and values
// from the pool and the convolution windows, and returns the tensors made;
// none for a row with no conversation.
func (rb *rowBatch) giveBack(v int, vr *visitRows, j int) []engine.Tensor {
	cs := rb.rows[j]
	if cs == nil {
		return nil
	}
	c := rb.c
	s := vr.at + rb.t
	x := cs[v].(*VisitCache)
	if x.steps != x.first+s-vr.starts[j] {
		panic(fmt.Sprintf("inkling2: row %d of a batch at %d tokens of visit %d holds %d", j, x.steps, v, x.first+s-vr.starts[j]))
	}
	from := vr.starts[j]
	if vr.window > 0 {
		// The ring's last window-1 slots: what the next token reads.
		from = max(from, s-(x.window-1))
		x.keepMarks(x.first + from - vr.starts[j])
		x.first += from - vr.starts[j]
	}
	if vr.cells != nil {
		x.K, x.V = c.rows.(engine.RelCells).RelCellsRow(vr.kp, vr.vp, vr.cells.give(j, s-from), x.first)
	} else {
		x.K, x.V = c.rows.RelPoolRow(vr.kp, vr.vp, j, from, s, x.first)
	}
	for slot, w := range vr.conv {
		if w != nil {
			x.Conv[slot] = c.Slice(w, 0, j, j+1)
		}
	}
	x.lent = nil
	made := []engine.Tensor{x.K, x.V}
	for _, w := range x.Conv {
		if w != nil {
			made = append(made, w)
		}
	}
	return made
}

// takeRow gives row j of a batch on fixed rows its caches back and leaves
// the row with no conversation, its slots masked from the next one on: the
// other rows, the pools and the recorded step stay. The copies are
// computed now, before a step writes the pools and the windows in place
// again. The last row taken back releases the batch. ended is a row whose
// reply ended: with no room to give it back once waiting conversations
// are given up, it is dropped. A reply that goes on gets its caches back
// whatever the room; dropped, it decoded on without its prompt.
func (rb *rowBatch) takeRow(j int, ended bool) {
	if rb.gone || rb.rows[j] == nil {
		return
	}
	if !rb.fixed {
		rb.release()
		return
	}
	if !rb.roomToGiveBack(j) {
		rb.makeRoomToGiveBack(j)
	}
	if !rb.roomToGiveBack(j) && ended {
		rb.dropRow(j)
	} else {
		var made []engine.Tensor
		for v, vr := range rb.visits {
			made = append(made, rb.giveBack(v, vr, j)...)
			vr.starts[j] = vr.at + rb.t
		}
		rb.rows[j] = nil
		rb.c.Eval(made...)
		if sw, ok := rb.c.Backend.(engine.Sweeper); ok {
			sw.Pin(made...)
		}
	}
	if !rb.empty() || (rb.keeping && rb.onRelease != nil && keepEmpty()) {
		return // with no row left the batch stays, with its step, for the next conversation (BatchDecoder.JoinEmpty)
	}
	rb.release()
}

// parkedRow is a row whose reply ended on cells: its caches, the batch's
// step then, and each visit's first slot of the row.
type parkedRow struct {
	caches []qwen.LayerCache
	t      int
	starts []int
	cut    int // the length the row was cut back to in place, -1 none (cutParked)
}

// parkRow ends row j's reply and leaves its keys and values in the cells
// (parkOn): the caches take their convolution windows and nothing else.
// False, changing nothing, where the batch's rows are not cells.
func (rb *rowBatch) parkRow(j int) bool {
	if rb.gone || !rb.fixed || len(rb.cells) == 0 || !parkOn() || rb.rows[j] == nil {
		return false
	}
	c := rb.c
	p := &parkedRow{caches: rb.rows[j], t: rb.t, cut: -1}
	var made []engine.Tensor
	for v, vr := range rb.visits {
		x := rb.rows[j][v].(*VisitCache)
		for slot, w := range vr.conv {
			if w != nil {
				x.Conv[slot] = c.Slice(w, 0, j, j+1)
				made = append(made, x.Conv[slot])
			}
		}
		x.parked, x.lent = &rowLent{batch: rb, row: j, visit: v}, nil
		p.starts = append(p.starts, vr.starts[j])
		vr.starts[j] = vr.at + rb.t
	}
	for _, rc := range rb.cells {
		rc.park(j)
	}
	if rb.parked == nil {
		rb.parked = map[int]*parkedRow{}
	}
	rb.parked[j], rb.rows[j] = p, nil
	c.Eval(made...)
	if sw, ok := c.Backend.(engine.Sweeper); ok {
		sw.Pin(made...)
	}
	return true
}

// unparkRow gives a parked row its keys and values as caches of its own,
// from the cells, and frees its blocks: its conversation reads on.
func (rb *rowBatch) unparkRow(j int) {
	p := rb.parked[j]
	if p == nil {
		return
	}
	delete(rb.parked, j)
	for _, rc := range rb.cells {
		rc.unpark(j)
	}
	now := rb.t
	rb.t, rb.rows[j] = p.t, p.caches
	var made []engine.Tensor
	for v, vr := range rb.visits {
		x := p.caches[v].(*VisitCache)
		conv, start := x.Conv, vr.starts[j]
		// The row's first slot as its length now says: it may have been
		// cut back or read on where it is parked since.
		x.parked, x.lent, vr.starts[j] = nil, &rowLent{batch: rb, row: j, visit: v}, vr.at+p.t-(x.steps-x.first)
		rb.giveBack(v, vr, j)
		x.Conv, vr.starts[j] = conv, start
		made = append(made, x.K, x.V)
	}
	rb.t, rb.rows[j] = now, nil
	rb.c.Eval(made...)
	if sw, ok := rb.c.Backend.(engine.Sweeper); ok {
		sw.Pin(made...)
	}
}

// dropParked frees a parked row's blocks: its conversation is gone, and its
// next prompt is read from its start (dropRow).
func (rb *rowBatch) dropParked(j int) {
	p := rb.parked[j]
	if p == nil {
		return
	}
	delete(rb.parked, j)
	for _, rc := range rb.cells {
		rc.unpark(j)
		rc.drop(j)
	}
	for _, cs := range p.caches {
		if x := cs.(*VisitCache); x.parked != nil && x.parked.batch == rb {
			x.K, x.V, x.Conv, x.last, x.marks, x.parked = nil, nil, [convSlots]engine.Tensor{}, nil, nil, nil
			x.steps, x.first = 0, 0
		}
	}
}

// dropOldestParked drops the parked row that ended first, but row keep;
// false when there is none.
func (rb *rowBatch) dropOldestParked(keep int) bool {
	oldest := -1
	for j, p := range rb.parked {
		if j != keep && (oldest < 0 || p.t < rb.parked[oldest].t) {
			oldest = j
		}
	}
	if oldest < 0 {
		return false
	}
	rb.dropParked(oldest)
	return true
}

// blocksFor reports whether rc has the blocks of n tokens for row j, the
// parked rows dropped until it has: row j's own first, whose conversation
// is the one that joins or is gone.
func (rb *rowBatch) blocksFor(rc *rowCells, j, n int) bool {
	if p := rb.parked[j]; p != nil {
		// Another conversation takes the row: the one parked there gets its
		// keys and values back. Dropped, it was read again from its first
		// token at its next turn (8 agents: 45% more prompt read).
		rb.unparkRow(j)
	}
	for !rc.roomFor(n) {
		if !rb.dropOldestParked(-1) {
			return false
		}
	}
	return true
}

// tensors is the batch's pools and windows: what a row lent to it lists.
func (rb *rowBatch) tensors() []engine.Tensor {
	var ts []engine.Tensor
	for _, vr := range rb.visits {
		ts = append(ts, vr.kp, vr.vp)
		for _, w := range vr.conv {
			if w != nil {
				ts = append(ts, w)
			}
		}
	}
	return ts
}

// keepEmpty is MEMDOORLLM_INKLING_KEEP_EMPTY=1: a batch on fixed rows whose
// last row was taken back keeps its pools and its recorded step, and the
// next conversation joins it (BatchDecoder.JoinEmpty). Released, a
// conversation alone pooled its row and recorded the step again at every
// request: 25 to 33 ms before its first token (RTX 5090, 2026-12-12).
func keepEmpty() bool { return envvar.Getenv("MEMDOORLLM_INKLING_KEEP_EMPTY") == "1" }

// empty reports that no row of the batch holds a conversation.
func (rb *rowBatch) empty() bool {
	for _, cs := range rb.rows {
		if cs != nil {
			return false
		}
	}
	return true
}

// giveBackReserve is the device memory a row given back leaves free: a
// prefill's working memory and the step's.
const giveBackReserve = 1 << 30

// roomToGiveBack reports whether the device holds row j's caches out of
// the pool, the reserve left free. A pool on fixed rows keeps every row:
// a row given back is its caches twice, ~230 MiB a conversation of
// Inkling 2 Mini at 2,400 tokens, and 32 replies ending together ran an
// RTX 5090 out of memory. True when the backend cannot tell.
func (rb *rowBatch) roomToGiveBack(j int) bool {
	free := deviceFree(rb.c.Backend)
	return free < 0 || free >= rb.giveBackNeed(j)
}

// makeRoomToGiveBack gives up waiting conversations, the least recently
// used first (engine.RoomKeeper), until the device holds row j's caches
// out of the pool. A row dropped instead is a reply's prompt gone: the
// reply decoded on without it, its row out of step with the batch, which
// was then pooled and recorded again at every step (16 agents of Inkling 2
// Mini after a burst of 40: 700 ms a step, 27 chunks/s against 213). vLLM
// frees cached blocks before it touches a running request's.
func (rb *rowBatch) makeRoomToGiveBack(j int) {
	if k, ok := rb.c.Backend.(engine.RoomKeeper); ok {
		k.KeepRoom(rb.giveBackNeed(j))
	}
}

// giveBackNeed is the device memory row j's caches take out of the pool,
// the reserve added.
func (rb *rowBatch) giveBackNeed(j int) int64 {
	var need int64
	s := rb.t
	for _, vr := range rb.visits {
		sh := vr.kp.Shape()
		n := vr.at + s - vr.starts[j]
		if vr.window > 0 {
			n = min(n, vr.window-1)
		}
		need += 2 * int64(n) * int64(sh[1]) * int64(sh[3]) * 2 // keys and values, f16
	}
	return need + giveBackReserve
}

// deviceFree is the backend's free device memory, -1 unknown
// (engine.DeviceMemory); a test sets another.
var deviceFree = func(b engine.Backend) int64 {
	if dm, ok := b.(engine.DeviceMemory); ok {
		return dm.DeviceFree()
	}
	return -1
}

// dropRow takes row j out of the batch without its caches: the
// conversation is gone, and its next prompt is read from its start.
func (rb *rowBatch) dropRow(j int) {
	for v, vr := range rb.visits {
		x := rb.rows[j][v].(*VisitCache)
		x.K, x.V, x.Conv, x.last, x.marks, x.lent = nil, nil, [convSlots]engine.Tensor{}, nil, nil, nil
		x.steps, x.first = 0, 0
		vr.starts[j] = vr.at + rb.t
	}
	for _, rc := range rb.cells {
		rc.drop(j)
	}
	rb.rows[j] = nil
}

// holds reports whether the batch is these conversations' caches, in this
// order, each at its offset. On fixed rows, on[j] false is a row with no
// conversation (nil: every row has one).
func (rb *rowBatch) holds(caches [][]qwen.LayerCache, offsets []int, on []bool) bool {
	if rb == nil || rb.gone || len(caches) != len(rb.rows) || (on != nil) != rb.fixed {
		return false
	}
	for j, cs := range caches {
		if on != nil && !on[j] {
			if rb.rows[j] != nil {
				return false
			}
			continue
		}
		x, ok := cs[0].(*VisitCache)
		if !ok || rb.rows[j] == nil || cs[0] != rb.rows[j][0] || x.lent == nil || x.lent.batch != rb || offsets[j] != rb.base[j]+rb.t {
			return false
		}
	}
	return true
}

// lends reports whether row j of the batch is caches': false for a row
// past the batch's, a step over more conversations than it stacked (40
// slots taken in one round beside a batch of 4).
func (rb *rowBatch) lends(j int, caches []qwen.LayerCache) bool {
	return rb != nil && !rb.gone && j < len(rb.rows) && rb.rows[j] != nil && len(caches) > 0 && rb.rows[j][0] == caches[0]
}

// full reports whether a pool has no slot left for the next token: a
// line's room is passed, or a ring of a full visit would write over the
// first slot a row reads.
func (rb *rowBatch) full() bool {
	live := func(j int) bool { return rb.rows[j] != nil }
	for _, rc := range rb.cells {
		for rc.short(live) && rb.dropOldestParked(-1) {
		}
		if rc.short(live) {
			return true
		}
	}
	for _, vr := range rb.visits {
		s := vr.at + rb.t
		switch {
		case !vr.ring:
			if s >= vr.room {
				return true
			}
		case vr.window == 0 || vr.room < vr.window:
			// A ring short of the window (ringFit) aliases a row that passes it.
			for j, cs := range rb.rows {
				if cs != nil && s-vr.starts[j] >= vr.room {
					return true
				}
			}
		}
	}
	return false
}

// limit is the steps of the batch the last step's reads stay right for:
// until a row's next token passes the slots read. A ring reads all of its
// slots every step.
func (rb *rowBatch) limit() int {
	n := math.MaxInt
	for _, vr := range rb.visits {
		if !vr.ring {
			n = min(n, vr.to-vr.at)
		}
	}
	return n
}

// advance counts a step run without the model (a recorded step run again).
func (rb *rowBatch) advance() {
	rb.t++
	for _, cs := range rb.rows {
		for _, x := range cs { // none for a row with no conversation
			x.(*VisitCache).steps++
		}
	}
}

// convs is every visit's convolution windows, in order; setConvs puts
// tensors of the same shapes in their place (a recorded step's inputs).
func (rb *rowBatch) convs() []engine.Tensor {
	var ts []engine.Tensor
	for _, vr := range rb.visits {
		for _, w := range vr.conv {
			if w != nil {
				ts = append(ts, w)
			}
		}
	}
	return ts
}

func (rb *rowBatch) setConvs(ts []engine.Tensor) {
	for _, vr := range rb.visits {
		for slot, w := range vr.conv {
			if w != nil {
				vr.conv[slot], ts = ts[0], ts[1:]
			}
		}
	}
}

// beginStep opens the forward of a step with the rows at offsets.
func (rb *rowBatch) beginStep(offsets []int, recording bool) {
	rb.offs, rb.recording = offsets, recording
	rb.inputs = map[string]engine.Tensor{}
}

// ints and floats are the step's input named key, f of the rows'
// offsets: made once a step, an input a recorded step fills at each run.
func (rb *rowBatch) ints(key string, f func([]int) []int32, shape ...int) engine.Tensor {
	if t, ok := rb.inputs[key]; ok {
		return t
	}
	t := rb.c.rows.StepRowInts(rb.offs, f, shape...)
	rb.inputs[key] = t
	return t
}

func (rb *rowBatch) floats(key string, f func([]int) []float32, shape ...int) engine.Tensor {
	if t, ok := rb.inputs[key]; ok {
		return t
	}
	t := rb.c.rows.StepRowFloats(rb.offs, f, shape...)
	rb.inputs[key] = t
	return t
}

// slot is the slot of the rows' next token: the batch's step t, which
// is offsets[j]-base[j] for every row with a conversation.
func (rb *rowBatch) slot(vr *visitRows, _ []int) int {
	return vr.at + rb.t
}

// pooledRows is the batch caches are the rows of, in order, and the visit
// they are of; nil when they are not a batch's. On fixed rows the cache of
// a row with no conversation is any, lent to no batch.
func pooledRows(caches []*VisitCache) (*rowBatch, *visitRows) {
	if len(caches) < 1 {
		return nil, nil
	}
	var l *rowLent
	for _, x := range caches {
		if x.lent != nil {
			l = x.lent
			break
		}
	}
	if l == nil {
		return nil, nil
	}
	rb := l.batch
	if rb.gone || rb.width() != len(caches) {
		return nil, nil
	}
	for j, x := range caches {
		if x.lent == nil && rb.fixed && rb.rows[j] == nil {
			continue
		}
		if x.lent == nil || x.lent.batch != rb || x.lent.row != j || x.lent.visit != l.visit {
			return nil, nil
		}
	}
	return rb, rb.visits[l.visit]
}

// shortConvPool is shortConv for the rows of a batch: one shift of the B
// windows and one filter.
func (c *ctx) shortConvPool(rb *rowBatch, vr *visitRows, x, w engine.Tensor, slot int) engine.Tensor {
	if sc, ok := c.rel.(windowShifter); ok {
		// The windows shifted in place: vr.conv[slot] is this step's.
		if out := sc.ShiftConvTaps(vr.conv[slot], c.f32(x), w); out != nil {
			return c.model(out)
		}
	}
	window := c.rel.ShiftIn(vr.conv[slot], c.f32(x))
	rb.shifted(vr, slot, window)
	out := c.rel.ConvTaps(window, w)
	if out == nil {
		panic("inkling2: a pooled convolution whose filter is not a weight")
	}
	return c.model(out)
}

// shortConvPoolPlus is shortConvPool with plus added to its result in the
// same kernel (windowShifterPlus): plus + the convolution, as
// shortConvRowsPlus adds them, with no add of its own (88 kernels a step of
// Inkling 2 Mini, finding 298). Nil without plus, off a pool, or on a backend
// without it.
func (c *ctx) shortConvPoolPlus(x, w engine.Tensor, caches []*VisitCache, slot int, plus engine.Tensor) engine.Tensor {
	if plus == nil || c.dtype != engine.F32 {
		return nil
	}
	sp, ok := c.rel.(windowShifterPlus)
	if !ok {
		return nil
	}
	if _, vr := pooledRows(caches); vr != nil {
		return sp.ShiftConvTapsPlus(vr.conv[slot], c.f32(x), w, c.f32(plus))
	}
	return nil
}

// windowShifterPlus is windowShifter with a residual added to the result
// in the same op (ggml's ShiftConvTapsPlus).
type windowShifterPlus interface {
	ShiftConvTapsPlus(window, x, taps, plus engine.Tensor) engine.Tensor
}

// windowShifter shifts the convolution windows of a batch's rows in place
// and convolves them in one op (ggml's ShiftConvTaps).
type windowShifter interface {
	ShiftConvTaps(window, x, taps engine.Tensor) engine.Tensor
}

// dynamicConvPool is dynamicConv for the rows of a batch.
func (a *Attention) dynamicConvPool(c *ctx, rb *rowBatch, vr *visitRows, x, chosen, static engine.Tensor, slot int) engine.Tensor {
	window := c.rel.ShiftIn(vr.conv[slot], c.f32(x))
	rb.shifted(vr, slot, window)
	out := c.rel.ConvTapsDyn(window, static, chosen)
	if out == nil {
		panic("inkling2: a pooled convolution whose filter is not a weight")
	}
	return c.model(out)
}

// queries are a batch's queries and relative queries [1, B, H, D] and
// [1, B, H, d_rel] as their projections gave them, with the clips' scales
// where they were not folded into the projections' rows.
type queries struct{ raw, relRaw, qScale, relScale engine.Tensor }

// unitCells is a backend whose cell attention takes the queries before
// their clips (ggml's RelAttendCellsUnit): nil where it does not, nothing
// recorded.
type unitCells interface {
	RelAttendCellsUnit(q, kc, vc, rel, relProj, sinks, idx, hidden, cells, tau engine.Tensor, scale, relScale, qClip, relClip float32) engine.Tensor
}

// attendPool is the attention of the B rows of a batch, each row's new key
// and value k, v [1, B, G, D] written at the batch's slot, the queries qs
// (clipped to unit norm by l2unit, here or in the cell kernel) and sinks
// [1, B, H]: the rows read the slots from the window's
// start (from 0 on a full layer) to the end of the bucket, each one
// masked where it holds no key or its query does not reach. It returns
// [1, B, H*D] float32.
func (a *Attention) attendPool(c *ctx, cfg Config, rb *rowBatch, vr *visitRows, k, v engine.Tensor, qs *queries, sinks engine.Tensor) engine.Tensor {
	B, G, D := rb.width(), a.KVHeads, a.HeadDim
	if vr.cells != nil {
		return a.attendCells(c, cfg, rb, vr, k, v, qs, sinks)
	}
	room := vr.room
	slot := func(offs []int) int { return rb.slot(vr, offs) }
	// at is where a slot lies in the buffer: itself, or in a ring its
	// place mod room.
	at := func(s int) int { return s }
	geo := fmt.Sprint(vr.at, room)
	if vr.ring {
		at = func(s int) int { return s % room }
		geo = "ring " + geo
	}
	slotT := rb.ints("slot "+geo, func(offs []int) []int32 { return []int32{int32(at(slot(offs)))} }, 1)
	colsT := rb.ints(fmt.Sprint("cols ", geo, G*D), func(offs []int) []int32 {
		s := at(slot(offs))
		out := make([]int32, B*G*D)
		for i := range out {
			out[i] = int32(s + room*i)
		}
		return out
	}, B*G*D)
	c.rows.RelPoolWrite(vr.kp, vr.vp, k, v, slotT, colsT)
	if vr.ring {
		return a.attendRing(c, cfg, rb, vr, geo, qs, sinks)
	}

	// The slots read are those to the end of the bucket the next token is
	// in, from the window's start. A step that is recorded, or computed as
	// one is (PadRows), reads from the start of the window of the bucket's
	// first slot: every step of the bucket reads the same slots and gives
	// the same sums, recorded or not. Else from the start of this token's
	// window, as a step of one conversation reads its caches: the same
	// sums as that step's.
	s := rb.slot(vr, rb.offs)
	first := s / rowBucket * rowBucket
	from := 0
	if a.Window > 0 {
		from = max(0, s-(a.Window-1))
		if rb.recording || c.rows.PadRows() {
			from = max(0, first-(a.Window-1))
		}
	}
	to := min(room, first+rowBucket)
	vr.to = to
	n := to - from
	extent, window := a.RelExtent, a.Window
	read := fmt.Sprint(geo, " ", from, " ", to)
	idx := rb.ints(fmt.Sprint("idx ", read, " ", extent), func(offs []int) []int32 {
		s := slot(offs)
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(extent)
			if d := s - (from + i); d >= 0 && d < extent {
				out[i] = int32(d)
			}
		}
		return out
	}, n)
	starts := vr.starts
	hidden := rb.floats(fmt.Sprint("hidden ", read, " ", window, " ", starts), func(offs []int) []float32 {
		s := slot(offs)
		out := make([]float32, B*n)
		ninf := float32(math.Inf(-1))
		for j := 0; j < B; j++ {
			for i := 0; i < n; i++ {
				sl, d := from+i, s-(from+i)
				if sl < starts[j] || d < 0 || (window > 0 && d >= window) {
					out[j*n+i] = ninf
				}
			}
		}
		return out
	}, B, 1, 1, n)

	return a.attendRead(c, cfg, rb, vr, qs, sinks, idx, hidden, from, to)
}

// attendCells is attendPool over a store of cells: the step's keys and
// values go to a cell a row, and the read lists each row's cells, the
// newest token first, so that a slot is at the same distance in every row
// and a row's slots with no token are its last.
func (a *Attention) attendCells(c *ctx, cfg Config, rb *rowBatch, vr *visitRows, k, v engine.Tensor, qs *queries, sinks engine.Tensor) engine.Tensor {
	B, n, extent, rc := rb.width(), vr.cols, a.RelExtent, vr.cells
	step := func() {
		rc.step(rb.t, func(j int) bool { return rb.rows[j] != nil })
	}
	key := fmt.Sprint("cells ", rc.window, " ", n, " ")
	at := rb.ints(key+"at", func([]int) []int32 { step(); return rc.last(B) }, B)
	c.rows.(engine.RelCells).RelCellsWrite(vr.kp, vr.vp, k, v, at)
	table := rb.ints(key+"table", func([]int) []int32 { step(); return rc.table(B, n) }, B, n)
	idx := rb.ints(fmt.Sprint("cells idx ", n, " ", extent), func([]int) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(min(i, extent))
		}
		return out
	}, n)
	hidden := rb.floats(key+"hidden", func([]int) []float32 { step(); return rc.hidden(B, n) }, B, 1, 1, n)
	vr.to = vr.room
	return a.attendOver(c, cfg, rb, vr, qs, sinks, idx, hidden, table, 0, n)
}

// attendRing is attendPool's read of a ring: every slot, each at its
// distance from the next token, (s - slot) mod room, masked where its row
// holds no key yet or the window does not reach. Every step reads the
// same slots: the step is recorded again only for the full visits, unless
// they are rings too (fixed rows), whose window is the whole ring.
func (a *Attention) attendRing(c *ctx, cfg Config, rb *rowBatch, vr *visitRows, geo string, qs *queries, sinks engine.Tensor) engine.Tensor {
	B, room, extent, window := rb.width(), vr.room, a.RelExtent, a.Window
	slot := func(offs []int) int { return rb.slot(vr, offs) }
	dist := func(s, i int) int { return ((s-i)%room + room) % room }
	vr.to = room
	idx := rb.ints(fmt.Sprint("idx ", geo, " ", extent), func(offs []int) []int32 {
		s := slot(offs)
		out := make([]int32, room)
		for i := range out {
			out[i] = int32(min(dist(s, i), extent))
		}
		return out
	}, room)
	starts := vr.starts
	hidden := rb.floats(fmt.Sprint("hidden ", geo, " ", starts), func(offs []int) []float32 {
		s := slot(offs)
		out := make([]float32, B*room)
		ninf := float32(math.Inf(-1))
		for j := 0; j < B; j++ {
			for i := 0; i < room; i++ {
				if d := dist(s, i); s-d < starts[j] || (window > 0 && d >= window) {
					out[j*room+i] = ninf
				}
			}
		}
		return out
	}, B, 1, 1, room)
	return a.attendRead(c, cfg, rb, vr, qs, sinks, idx, hidden, 0, room)
}

// attendRead is attendPool's attention over the slots from..to-1 of the
// pool, idx each slot's bias column and hidden the rows' masks.
func (a *Attention) attendRead(c *ctx, cfg Config, rb *rowBatch, vr *visitRows, qs *queries, sinks, idx, hidden engine.Tensor, from, to int) engine.Tensor {
	return a.attendOver(c, cfg, rb, vr, qs, sinks, idx, hidden, nil, from, to)
}

// attendOver is attendRead, through the rows' cells when cells lists them.
func (a *Attention) attendOver(c *ctx, cfg Config, rb *rowBatch, vr *visitRows, qs *queries, sinks, idx, hidden, cells engine.Tensor, from, to int) engine.Tensor {
	B, H, D := rb.width(), a.Heads, a.HeadDim
	var tau engine.Tensor
	if a.Window == 0 {
		tau = rb.floats("tau", func(offs []int) []float32 {
			out := make([]float32, len(offs))
			for j, p := range offs {
				out[j] = cfg.queryScale(p)
			}
			return out
		}, 1, B, 1, 1)
	}
	if u, ok := c.rows.(unitCells); ok && cells != nil && qs.qScale == nil && qs.relScale == nil {
		if out := u.RelAttendCellsUnit(qs.raw, vr.kp, vr.vp, qs.relRaw, a.RelProjFar, c.Reshape(c.f32(sinks), B, 1, H), idx, hidden,
			cells, tau, a.scale()*cfg.QKClip, cfg.RelClip, cfg.QKClip, cfg.RelClip); out != nil {
			return c.Reshape(c.Transpose(out, 0, 2, 1, 3), 1, B, H*D)
		}
	}
	q, rel := c.l2unit(qs.raw, qs.qScale, cfg.QKClip), c.l2unit(qs.relRaw, qs.relScale, cfg.RelClip)
	if tau != nil {
		q, rel = c.Mul(q, tau), c.Mul(rel, tau)
	}
	q = c.Transpose(c.Reshape(q, B, 1, H, D), 0, 2, 1, 3)
	rel = c.Reshape(rel, B, 1, H, cfg.DRel)
	var out engine.Tensor
	if cells != nil {
		out = c.rows.(engine.RelCells).RelAttendCells(q, vr.kp, vr.vp, rel, a.RelProjFar, c.Reshape(c.f32(sinks), B, 1, H), idx, hidden,
			cells, a.scale()*cfg.QKClip, cfg.RelClip)
	} else {
		out = c.rows.RelAttendPool(q, vr.kp, vr.vp, rel, a.RelProjFar, c.Reshape(c.f32(sinks), B, 1, H), idx, hidden,
			from, to, a.scale()*cfg.QKClip, cfg.RelClip)
	}
	return c.Reshape(c.Transpose(out, 0, 2, 1, 3), 1, B, H*D)
}
