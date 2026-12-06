package llm

import (
	"slices"
	"testing"
)

// A STEP'S ROWS KEEP THEIR PLACE: THE LAST ROW TAKES THE ROW THAT LEFT.
func TestRowsKept(t *testing.T) {
	for _, c := range []struct {
		name        string
		before, now []int
		want        []int
	}{
		{"the first step", nil, []int{0, 1, 2}, []int{0, 1, 2}},
		{"the same rows in another order", []int{2, 0, 1}, []int{0, 1, 2}, []int{2, 0, 1}},
		{"one joins", []int{0, 1}, []int{0, 1, 2}, []int{0, 1, 2}},
		{"the first leaves", []int{0, 1, 2, 3}, []int{1, 2, 3}, []int{3, 1, 2}},
		{"the last leaves", []int{0, 1, 2}, []int{0, 1}, []int{0, 1}},
		{"two leave, one joins", []int{0, 1, 2, 3, 4}, []int{2, 3, 4, 5}, []int{4, 3, 2, 5}},
		{"all leave, others join", []int{0, 1}, []int{2, 3}, []int{2, 3}},
	} {
		if got := rowsKept(c.before, c.now); !slices.Equal(got, c.want) {
			t.Errorf("%s: rowsKept(%v, %v) = %v, want %v", c.name, c.before, c.now, got, c.want)
		}
	}
}
