package inkling2

import (
	"reflect"
	"testing"
)

// ROWS TAKE THEIR CELLS A BLOCK AT A TIME, AND A ROW AT ITS WINDOW WRITES
// OVER ITS OLDEST. Two rows of a window of 4 tokens, two visits: row 0
// joins with 3 tokens and row 1 with none, both decode 3 steps, and row 0
// is taken back.
func TestRowsTakeTheirCellsABlockAtATime(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_READ_IN_PLACE", "0") // a row at its window keeps no cell past it
	rc := newRowCells(2, cellsFor(2, 2*cellBlock), 4, 2)
	live := func(int) bool { return true }
	if runs := rc.hold(0, 3); !reflect.DeepEqual(runs, [][2]int{{1, 3}}) {
		t.Fatalf("row 0 joins at %v", runs)
	}
	if runs := rc.hold(0, 3); !reflect.DeepEqual(runs, [][2]int{{1, 3}}) {
		t.Fatalf("row 0's second visit joins at %v", runs)
	}
	rc.step(0, live)
	rc.step(0, live) // a second input of the same step
	if got := rc.last(2); !reflect.DeepEqual(got, []int32{4, int32(cellBlock + 1)}) {
		t.Fatalf("step 0 writes at %v", got)
	}
	rc.step(1, live)
	if got := rc.last(2); !reflect.DeepEqual(got, []int32{1, int32(cellBlock + 2)}) {
		t.Fatalf("step 1 writes at %v: row 0, at its window, writes over its oldest", got)
	}
	rc.step(2, live)
	if got, want := rc.table(2, 6), []int32{2, 1, 4, 3, 0, 0, int32(cellBlock + 3), int32(cellBlock + 2), int32(cellBlock + 1), 0, 0, 0}; !reflect.DeepEqual(got, want) {
		t.Fatalf("the read lists %v, want %v", got, want)
	}
	h := rc.hidden(2, 6)
	if h[3] != 0 || h[4] == 0 || h[8] != 0 || h[9] == 0 {
		t.Fatalf("the mask is %v", h)
	}
	if runs := rc.give(0, 3); !reflect.DeepEqual(runs, [][2]int{{4, 1}, {1, 2}}) {
		t.Fatalf("row 0 gives back %v", runs)
	}
	if len(rc.rows[0]) != 4 {
		t.Fatal("row 0's cells went at the first visit's take")
	}
	rc.give(0, 3)
	if rc.rows[0] != nil || len(rc.free) != 3 {
		t.Fatalf("row 0 holds %v after both visits took it, %d blocks free", rc.rows[0], len(rc.free))
	}
	if runs := rc.hold(0, 2); !reflect.DeepEqual(runs, [][2]int{{1, 2}}) {
		t.Fatalf("the next conversation of row 0 joins at %v", runs)
	}
}

// A ROW AT ITS WINDOW KEEPS ITS REPLY'S CELLS PAST IT, AND IS CUT BACK TO
// THE REPLY'S START. One row of a window of 4 tokens joins with 3 and
// decodes 4 steps: the read lists its newest 4, its 7 cells stay, and
// keepMore past the window it writes over its oldest again.
func TestARowAtItsWindowKeepsTheCellsOfItsReply(t *testing.T) {
	rc := newRowCells(1, cellsFor(1, 4*cellBlock), 4, 1)
	live := func(int) bool { return true }
	rc.hold(0, 3)
	for s := range 4 {
		rc.step(s, live)
	}
	if got, want := rc.rows[0], []int32{1, 2, 3, 4, 5, 6, 7}; !reflect.DeepEqual(got, want) {
		t.Fatalf("the row holds %v, want %v: no cell of the window before the reply written over", got, want)
	}
	if got, want := rc.table(1, 6), []int32{7, 6, 5, 4, 0, 0}; !reflect.DeepEqual(got, want) {
		t.Fatalf("the read lists %v, want the newest 4 %v", got, want)
	}
	if h := rc.hidden(1, 6); h[3] != 0 || h[4] == 0 {
		t.Fatalf("the mask is %v", h)
	}
	for s := 4; len(rc.rows[0]) < 4+keepMore; s++ {
		rc.step(s, live)
	}
	oldest := rc.rows[0][0]
	rc.step(1000, live)
	if n, last := len(rc.rows[0]), rc.last(1)[0]; n != 4+keepMore || last != oldest {
		t.Fatalf("%d cells past the window the row holds %d and writes at %d, want %d and its oldest %d", keepMore, n, last, 4+keepMore, oldest)
	}
}

// THE STORE SAYS HOW FULL IT IS, IN BLOCKS: those its rows hold, of all.
func TestTheStoreCountsItsBlocksInUse(t *testing.T) {
	rc := newRowCells(2, cellsFor(2, 2*cellBlock), 0, 1)
	d := &BatchDecoder{rows: &rowBatch{cells: map[int]*rowCells{0: rc}}}
	if used, total := d.Cells(); used != 0 || total != 4 {
		t.Fatalf("an empty store says %d of %d blocks, want 0 of 4", used, total)
	}
	rc.hold(0, cellBlock+1)
	if used, total := d.Cells(); used != 2 || total != 4 {
		t.Fatalf("a row of %d tokens holds %d of %d blocks, want 2 of 4", cellBlock+1, used, total)
	}
	if used, total := (&BatchDecoder{}).Cells(); used != 0 || total != 0 {
		t.Fatalf("no batch says %d of %d", used, total)
	}
}
