package qwen35

import (
	"math/rand"
	"slices"
	"sort"
	"testing"
)

// TestTopBlocksIsTheStableSortsSet checks the quickselect picks the blocks
// the stable sort it replaced kept: ties (ReLU's zeros, repeats) to the
// lower index.
func TestTopBlocksIsTheStableSortsSet(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for trial := 0; trial < 3000; trial++ {
		n := 1 + rng.Intn(300)
		row := make([]float32, n)
		for i := range row {
			switch rng.Intn(4) {
			case 0:
				row[i] = 0
			case 1:
				row[i] = float32(rng.Intn(5))
			default:
				row[i] = rng.Float32()
			}
		}
		k := 1 + rng.Intn(n+5)
		var want []int
		for i := range row {
			want = append(want, i)
		}
		if n > k {
			sort.SliceStable(want, func(a, c int) bool { return row[want[a]] > row[want[c]] })
			want = want[:k]
		}
		got := topBlocks(nil, nil, row, k)
		slices.Sort(want)
		slices.Sort(got)
		if !slices.Equal(got, want) {
			t.Fatalf("trial %d, %d scores, k %d: %v, the stable sort %v", trial, n, k, got, want)
		}
	}
}
