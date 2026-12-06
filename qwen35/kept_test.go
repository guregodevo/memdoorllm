package qwen35

import "testing"

type fakeStep struct {
	closed *int
	fits   bool
}

func (f fakeStep) FitsRows([]int) bool              { return f.fits }
func (f fakeStep) RunRows([]int32, []int) []float32 { return nil }
func (f fakeStep) Close()                           { *f.closed++ }

// THE STEPS KEPT ARE THE LAST FOUR ROW COUNTS, AND EACH ONE ENDED IS CLOSED ONCE.
func TestStepsKept(t *testing.T) {
	closed := 0
	d := &BatchDecoder{}
	for rows := 1; rows <= 6; rows++ {
		d.keep(rows, keptStep{step: fakeStep{&closed, true}})
	}
	if len(d.kept) != stepsKept || closed != 2 {
		t.Fatalf("after 6 row counts: %d kept, %d closed; want %d, 2", len(d.kept), closed, stepsKept)
	}
	for _, rows := range []int{1, 2} {
		if _, ok := d.kept[rows]; ok {
			t.Errorf("the step for %d rows, the least recently kept, is still kept", rows)
		}
	}
	d.keep(5, keptStep{step: fakeStep{&closed, true}}) // the same count again: the older one ends
	if len(d.kept) != stepsKept || closed != 3 {
		t.Fatalf("after 5 rows again: %d kept, %d closed; want %d, 3", len(d.kept), closed, stepsKept)
	}
	d.Forget()
	if len(d.kept) != 0 || len(d.keptUsed) != 0 || closed != 3+stepsKept {
		t.Fatalf("after Forget: %d kept, %d closed; want 0, %d", len(d.kept), closed, 3+stepsKept)
	}
}
