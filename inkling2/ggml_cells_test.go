//go:build ggml

package inkling2

import (
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// ON FIXED ROWS, REPLIES WHOSE KEYS AND VALUES ARE CELLS ARE THE REPLIES ALONE.
//
// MEMDOORLLM_INKLING_CELLS=1, the pools read by flash attention. The
// replies of TestGGMLOnFixedRowsRepliesThatJoinAndLeaveAreTheRepliesAlone
// on four slots: seven replies that join a step apart, leave at their
// ends, and whose slots are taken again, one of them a next turn read on
// from its caches. Every visit's keys and values are a store of cells the
// four rows share: a row that joins takes blocks for its tokens, a step
// writes each row's token at a cell of its own, the read lists each row's
// cells from its newest, and a row that leaves gives its blocks back. One
// pool and one recorded step serve them all, and each reply is the one its
// conversation generates alone.
func TestGGMLOnFixedRowsRepliesKeptAsCellsAreTheRepliesAlone(t *testing.T) {
	for _, park := range []string{"0", "1"} {
		t.Run("MEMDOORLLM_INKLING_PARK="+park, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_PARK", park)
			repliesKeptAsCells(t)
		})
	}
}

func repliesKeptAsCells(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	t.Setenv("MEMDOORLLM_INKLING_CELLS", "1")
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // one recording: the rows stepped by fours
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	cases := []fixedCase{
		{slot: 0, prompt: ids[:3], gen: 6, after: -1},
		{slot: 1, prompt: ids[:12], gen: 15, join: 1, after: -1},
		{slot: 2, prompt: promptOf(21, 5), gen: 50, join: 3, after: -1},
		{slot: 3, prompt: promptOf(9, 2), gen: 10, join: 5, after: -1},
		{slot: 1, prompt: []int32{7, 9}, gen: 12, after: 1, turn: true},
		{slot: 3, prompt: promptOf(14, 3), gen: 20, after: 3},
		{slot: 0, prompt: promptOf(5, 4), gen: 8, after: 0},
	}
	stores := CellStores
	ran := decodeOnFixedRows(t, b, m, 4, cases)
	t.Logf("%v, %d stores of cells", ran, CellStores-stores)
	if CellStores == stores {
		t.Error("no store of cells was made: the rows were pooled as fixed rows")
	}
	if ran["pooled"] != 1 || ran["relend failed"] != 1 {
		t.Errorf("the steps ran %v, want one pool, and every reply but the first joined in place", ran)
	}
	if ran["record"] != 1 || ran["plain"] != 0 {
		t.Errorf("the steps ran %v, want one recorded and the others replayed", ran)
	}
}
