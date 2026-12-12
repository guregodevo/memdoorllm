package inkling2

import (
	"fmt"
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// cellsOn is MEMDOORLLM_INKLING_CELLS=1: on fixed rows the keys and values
// of a batch's rows are cells the rows share (engine.RelCells), each row
// listing its own, where the backend reads them so.
func cellsOn() bool { return envvar.Getenv("MEMDOORLLM_INKLING_CELLS") == "1" }

// readOnCells is MEMDOORLLM_INKLING_READ_IN_PLACE (on unless 0): a
// conversation parked in a batch's cells that goes on is cut back, read
// and stepped again where its cells are, with no copy out or back.
func readOnCells() bool { return envvar.Getenv("MEMDOORLLM_INKLING_READ_IN_PLACE") != "0" }

// cellRoom is the slots a full visit's read lists on cells
// (MEMDOORLLM_INKLING_CELL_ROOM, 2,048 unset; it grows with the longest conversation): the longest conversation a
// batch holds without being pooled again.
func cellRoom() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_INKLING_CELL_ROOM")); err == nil && n > 0 {
		return (n + cellCols - 1) / cellCols * cellCols
	}
	return 2048
}

// cellTokens is the tokens a row a full visit's store has blocks for
// (MEMDOORLLM_INKLING_CELL_TOKENS, 1,536 unset): the rows share them, a
// long conversation taking what the short ones leave.
func cellTokens() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_INKLING_CELL_TOKENS")); err == nil && n > 0 {
		return n
	}
	return 768
}

// cellsHere reports whether the batch's keys and values are to be cells.
func cellsHere(c *ctx, rb *rowBatch) bool {
	rc, ok := c.rows.(engine.RelCells)
	return ok && rb.fixed && cellsOn() && rc.CellsOn(128)
}

// parkOn is MEMDOORLLM_INKLING_PARK=1: on cells, a reply that ends leaves
// its keys and values where they are, the blocks its conversation's until
// its next prompt takes them back or another needs them. Copied out at the
// reply's end they were a second copy of every conversation that waits,
// and 10 to 14 ms a reply (40 short prompts, RTX 5090, 2026-12-12).
func parkOn() bool { return envvar.Getenv("MEMDOORLLM_INKLING_PARK") == "1" }

// CellStores counts the stores of cells made: for tests.
var CellStores int

// cellCols is the multiple the slots a read lists are rounded up to: the
// kernel stops at each row's last listed cell only over whole strides.
const cellCols = 256

// cellBlock is the cells a row takes at a time: a row's cells are runs of
// it, so that a row taken back is a few copies, and what a row holds past
// its tokens is less than one. Taken a cell at a time, the rows of a batch
// hold every other cell each, and a row of 1,000 tokens is 1,000 runs.
const cellBlock = 128

// rowCells is the cells the rows of a batch hold in the visits of one kind,
// the sliding ones or the full ones: every such visit has a store of its
// own, and a token is at the same cell in each. Cell 0 is no row's: a row
// with no conversation writes there, and a slot with no token lists it.
type rowCells struct {
	window int                 // the tokens a row keeps, 0 every one
	visits int                 // the visits that share the lists
	free   []int32             // blocks, each by its first cell
	rows   [][]int32           // each row's cells, its oldest token first
	blocks [][]int32           // each row's blocks
	left   []int               // the cells of row j's last block not yet a token's
	spare  [][]int32           // cells of row j's blocks no token holds any more (readOn)
	t      int                 // the step whose tokens the rows hold
	parked map[int]parkedCells // rows whose reply ended, their cells kept (park)
	held   []int               // the visits that have written row j's tokens (hold)
	given  []int               // the visits that have taken row j back (give)
}

// cellsFor is the cells of a store whose rows rows each hold up to room
// tokens: whole blocks a row, and cell 0.
func cellsFor(rows, room int) int {
	return rows*((room+cellBlock-1)/cellBlock)*cellBlock + 1
}

func newRowCells(rows, cells, window, visits int) *rowCells {
	rc := &rowCells{window: window, visits: visits, t: -1, rows: make([][]int32, rows), blocks: make([][]int32, rows), spare: make([][]int32, rows),
		left: make([]int, rows), held: make([]int, rows), given: make([]int, rows)}
	for c := (cells-1)/cellBlock*cellBlock + 1 - cellBlock; c >= 1; c -= cellBlock {
		rc.free = append(rc.free, int32(c))
	}
	return rc
}

// take is the next cell of row j: of its last block, or of a block more.
func (rc *rowCells) take(j int) int32 {
	if sp := rc.spare[j]; len(sp) > 0 {
		rc.spare[j] = sp[:len(sp)-1]
		return sp[len(sp)-1]
	}
	if rc.left[j] == 0 {
		if len(rc.free) == 0 {
			panic("inkling2: no cell free")
		}
		rc.blocks[j] = append(rc.blocks[j], rc.free[len(rc.free)-1])
		rc.free = rc.free[:len(rc.free)-1]
		rc.left[j] = cellBlock
	}
	bl := rc.blocks[j]
	c := bl[len(bl)-1] + int32(cellBlock-rc.left[j])
	rc.left[j]--
	return c
}

// hold gives row j the cells of its n tokens, at the first visit that asks,
// and returns them as runs.
func (rc *rowCells) hold(j, n int) [][2]int {
	if rc.held[j] == 0 {
		if len(rc.rows[j]) != 0 {
			panic(fmt.Sprintf("inkling2: row %d joins while it holds %d cells", j, len(rc.rows[j])))
		}
		for i := 0; i < n; i++ {
			rc.rows[j] = append(rc.rows[j], rc.take(j))
		}
	} else if len(rc.rows[j]) != n {
		panic(fmt.Sprintf("inkling2: row %d holds %d cells, a visit has %d tokens", j, len(rc.rows[j]), n))
	}
	rc.held[j] = (rc.held[j] + 1) % rc.visits
	return runsOf(rc.rows[j])
}

// step gives every row with a conversation the cell of step t's token:
// once a step, whichever input asks first. A row at its window writes over
// its oldest.
func (rc *rowCells) step(t int, live func(j int) bool) {
	if rc.t == t {
		return
	}
	rc.t = t
	for j := range rc.rows {
		if !live(j) {
			continue
		}
		if r := rc.rows[j]; rc.window > 0 && len(r) >= rc.window && !rc.keeps(j, live) {
			c := r[0]
			copy(r, r[1:])
			r[len(r)-1] = c
			continue
		}
		rc.rows[j] = append(rc.rows[j], rc.take(j))
	}
}

// keepMore is the cells a row at its window keeps past it (readOnCells):
// a reply's tokens write no cell of the window before it, so the row is
// cut back to the reply's start where it is (cutParked). vLLM keeps a
// request's blocks to its end the same way.
const keepMore = cellBlock

// keeps reports whether row j, at its window, has a cell for its next
// token that is not its oldest's: under keepMore past the window, and a
// cell spare, left in its last block, or a block no row under its window
// waits for.
func (rc *rowCells) keeps(j int, live func(j int) bool) bool {
	if !readOnCells() || len(rc.rows[j]) >= rc.window+keepMore {
		return false
	}
	if len(rc.spare[j]) > 0 || rc.left[j] > 0 {
		return true
	}
	return !rc.short(live) && len(rc.free) > rc.needed(live)
}

// needed is the blocks the rows under their window take at their next
// token.
func (rc *rowCells) needed(live func(j int) bool) int {
	need := 0
	for j := range rc.rows {
		if live(j) && rc.left[j] == 0 && len(rc.spare[j]) == 0 && !(rc.window > 0 && len(rc.rows[j]) >= rc.window) {
			need++
		}
	}
	return need
}

// short reports whether a row with a conversation has no cell for its
// next token and no block is free.
func (rc *rowCells) short(live func(j int) bool) bool {
	return rc.needed(live) > len(rc.free)
}

// roomFor reports whether the free blocks hold n tokens more.
func (rc *rowCells) roomFor(n int) bool {
	return len(rc.free) >= (n+cellBlock-1)/cellBlock
}

// parkedCells is a row's cells while its conversation waits.
type parkedCells struct {
	rows, blocks, spare []int32
	left                int
}

// park takes row j's cells out of what the steps read and write; unpark
// puts them back, for give.
func (rc *rowCells) park(j int) {
	if rc.parked == nil {
		rc.parked = map[int]parkedCells{}
	}
	rc.parked[j] = parkedCells{rc.rows[j], rc.blocks[j], rc.spare[j], rc.left[j]}
	rc.rows[j], rc.blocks[j], rc.spare[j], rc.left[j], rc.given[j], rc.held[j] = nil, nil, nil, 0, 0, 0
}

func (rc *rowCells) unpark(j int) {
	p := rc.parked[j]
	delete(rc.parked, j)
	rc.rows[j], rc.blocks[j], rc.spare[j], rc.left[j] = p.rows, p.blocks, p.spare, p.left
}

// last is the cell of each of the first rows' newest token, 0 for a row
// with none.
func (rc *rowCells) last(rows int) []int32 {
	out := make([]int32, rows)
	for j := range out {
		if r := rc.rows[j]; len(r) > 0 {
			out[j] = r[len(r)-1]
		}
	}
	return out
}

// table is the first rows' cells over n slots, the newest token first.
func (rc *rowCells) table(rows, n int) []int32 {
	out := make([]int32, rows*n)
	for j := 0; j < rows; j++ {
		r := rc.newest(rc.rows[j])
		if len(r) > n {
			panic(fmt.Sprintf("inkling2: row %d holds %d cells, the read lists %d", j, len(r), n))
		}
		for i := range r {
			out[j*n+i] = r[len(r)-1-i]
		}
	}
	return out
}

// newest is the cells of a row a read lists: the window's newest, or
// every one.
func (rc *rowCells) newest(r []int32) []int32 {
	if rc.window > 0 && len(r) > rc.window {
		return r[len(r)-rc.window:]
	}
	return r
}

// hidden is table's mask: -inf where a row lists no token.
func (rc *rowCells) hidden(rows, n int) []float32 {
	out := make([]float32, rows*n)
	ninf := float32(math.Inf(-1))
	for j := 0; j < rows; j++ {
		for i := len(rc.newest(rc.rows[j])); i < n; i++ {
			out[j*n+i] = ninf
		}
	}
	return out
}

// give is the runs of row j's last n tokens, for a visit that takes the
// row back; the last visit to ask frees the row's cells.
func (rc *rowCells) give(j, n int) [][2]int {
	r := rc.rows[j]
	if n > len(r) {
		panic(fmt.Sprintf("inkling2: row %d gives back %d tokens of %d cells", j, n, len(r)))
	}
	runs := runsOf(r[len(r)-n:])
	if rc.given[j]++; rc.given[j] == rc.visits {
		rc.drop(j)
	}
	return runs
}

// drop frees row j's blocks, the first to be taken again first.
func (rc *rowCells) drop(j int) {
	for i := len(rc.blocks[j]) - 1; i >= 0; i-- {
		rc.free = append(rc.free, rc.blocks[j][i])
	}
	rc.rows[j], rc.blocks[j], rc.spare[j], rc.left[j], rc.given[j], rc.held[j] = nil, nil, nil, 0, 0, 0
}

// runsOf is cells as runs of cells that follow one another: each its first
// cell and its length.
func runsOf(cells []int32) [][2]int {
	var runs [][2]int
	for _, c := range cells {
		if k := len(runs) - 1; k >= 0 && runs[k][0]+runs[k][1] == int(c) {
			runs[k][1]++
			continue
		}
		runs = append(runs, [2]int{int(c), 1})
	}
	return runs
}

// writeRuns writes a row's keys and values [1, G, n, D] into the runs of
// cells of a visit's store.
func writeRuns(c *ctx, vr *visitRows, k, v engine.Tensor, runs [][2]int) {
	done := 0
	for _, r := range runs {
		kk, vv := k, v
		if len(runs) > 1 {
			kk, vv = c.Slice(k, 2, done, done+r[1]), c.Slice(v, 2, done, done+r[1])
		}
		c.rows.RelPoolSetRow(vr.kp, vr.vp, kk, vv, 0, r[0]+r[1])
		done += r[1]
	}
}
