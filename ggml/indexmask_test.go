//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"sort"
	"testing"
)

// indexMaskRef is the host's mask (qwen35's Select): each query's k highest
// blocks wholly in its past, ties to the lower index, and its own
// unfinished block up to itself.
func indexMaskRef(s []float32, L, nb, offset, T, r, k int) []float32 {
	m := make([]float32, L*T)
	for i := range m {
		m[i] = float32(math.Inf(-1))
	}
	for l := 0; l < L; l++ {
		p := offset + l
		done := (p + 1) / r
		ord := make([]int, done)
		for i := range ord {
			ord[i] = i
		}
		row := s[l*nb : (l+1)*nb]
		sort.SliceStable(ord, func(a, b int) bool { return row[ord[a]] > row[ord[b]] })
		for _, n := range ord[:min(k, done)] {
			for t := n * r; t < (n+1)*r; t++ {
				m[l*T+t] = 0
			}
		}
		for t := done * r; t <= p; t++ {
			m[l*T+t] = 0
		}
	}
	return m
}

// THE MASK MADE ON THE DEVICE IS THE HOST'S: rows of block scores with many
// zeros (a ReLU's) and many equal values, queries before and past the
// budget, one query (a step) and many (a prompt's chunk), a T not a
// multiple of r.
func TestTheIndexMaskIsTheHostsPick(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(7))
	for _, c := range []struct{ L, offset, T, r, k int }{
		{1, 4095, 4096, 64, 32},
		{1, 2100, 2101, 64, 32},
		{1, 300, 301, 16, 4},
		{7, 290, 297, 16, 4},
		{16, 4080, 4096, 64, 32},
		{3, 40, 43, 16, 8}, // fewer blocks than k
	} {
		nb := c.T / c.r
		s := make([]float32, c.L*nb)
		for i := range s {
			switch rng.Intn(3) {
			case 0: // a ReLU's zero
			case 1:
				s[i] = float32(rng.Intn(4)) / 4 // many equal
			default:
				s[i] = rng.Float32()
			}
		}
		k := min(c.k, nb)
		pos := make([]int, c.L)
		for l := range pos {
			pos[l] = c.offset + l
		}
		got := g.Floats(g.IndexMask(g.FromFloats(s, c.L, nb), pos, c.T, c.r, k))
		want := indexMaskRef(s, c.L, nb, c.offset, c.T, c.r, k)
		bad := 0
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				if bad < 5 {
					t.Errorf("%+v: query %d token %d: %v, want %v", c, i/c.T, i%c.T, got[i], want[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Errorf("%+v: %d of %d values differ", c, bad, len(want))
		}
	}
}
