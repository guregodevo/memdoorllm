package qwen35

import (
	"slices"
	"testing"
)

// A STACK'S ROWS MOVE TO THEIR PLACE WITH NO ROW READ AFTER IT IS WRITTEN.
func TestRowMoves(t *testing.T) {
	for _, c := range []struct {
		name string
		at   []int
		want []int
		ok   bool
	}{
		{"nothing moves", []int{0, 1, 2}, nil, true},
		{"new rows only", []int{0, 1, -1, -1}, nil, true},
		{"the last row takes the row that left", []int{0, 3, 2}, []int{1}, true},
		{"the first row left, the others close up", []int{1, 2, 3}, []int{0, 1, 2}, true},
		{"a chain a second pass ends, a new row after", []int{2, 0, -1}, []int{1, 0}, true},
		{"a longer chain", []int{3, 0, 1}, []int{2, 1, 0}, true},
		{"two rows exchanged", []int{1, 0}, nil, false},
		{"one row held twice", []int{1, 1}, nil, false},
	} {
		moves, ok := rowMoves(c.at)
		if ok != c.ok || (ok && !slices.Equal(moves, c.want)) {
			t.Errorf("%s: rowMoves(%v) = %v, %v; want %v, %v", c.name, c.at, moves, ok, c.want, c.ok)
		}
	}
}
