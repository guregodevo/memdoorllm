package llm

import "testing"

// AN INKLING 2 STEP STACKS 1, 2, 4 OR 8 ROWS, THEN EVERY SLOT: the rule the
// step (rowsOfReplies) and the pools' room (poolRoom) share.
func TestInklingRowsAreAFewThenEverySlot(t *testing.T) {
	for _, c := range []struct{ n, want int }{{0, 0}, {1, 1}, {2, 2}, {3, 4}, {5, 8}, {8, 8}, {9, 40}, {40, 40}} {
		if got := inklingRows(c.n, 40); got != c.want {
			t.Errorf("%d in use among 40 slots: %d rows, want %d", c.n, got, c.want)
		}
	}
	// Never more rows than slots: 3 in use of 3 slots stacked 4 rows and the
	// step sliced past the slots (MEMDOORLLM_PARALLEL=3, 5 of 6 likewise).
	for _, c := range []struct{ n, slots, want int }{{3, 3, 3}, {5, 6, 6}, {7, 7, 7}, {3, 6, 4}} {
		if got := inklingRows(c.n, c.slots); got != c.want {
			t.Errorf("%d in use among %d slots: %d rows, want %d", c.n, c.slots, got, c.want)
		}
	}
}
