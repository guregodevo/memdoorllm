//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"testing"
)

// EACH 8 QUERIES OVER THEIR OWN LIST OF KEYS GIVE THE DENSE KERNEL'S ATTENTION
// UNDER THE MASK (sdpaRows, MEMDOORLLM_GGML_PROMPT_ROWS): an indexer's masks
// (indexMaskRef) over random scores, a chunk not a multiple of 8, lists
// shorter than the context and as long as it, 8 query heads a key head, head
// sizes ggml-cuda's flash kernel is built for. Only
// the order of the sums differs.
func TestEachGroupOfQueriesOverItsOwnKeysIsTheDenseMaskedAttention(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(11))
	for _, c := range []struct{ L, offset, r, k, H, Hk, D int }{
		{37, 1463, 4, 8, 16, 2, 64}, // 8 x 35 keys: lists of 512 in a context of 1,500
		{24, 216, 4, 8, 16, 2, 256}, // lists as long as the context, Qwen4's heads
		{9, 2000, 16, 4, 16, 2, 128},
	} {
		T := c.offset + c.L
		nb := T / c.r
		s := make([]float32, c.L*nb)
		for i := range s {
			s[i] = rng.Float32()
		}
		mask := indexMaskRef(s, c.L, nb, c.offset, T, c.r, c.k)
		rnd := func(n int) []float32 {
			x := make([]float32, n)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			return x
		}
		q := g.FromFloats(rnd(c.H*c.L*c.D), 1, c.H, c.L, c.D)
		k := g.FromFloats(rnd(c.Hk*T*c.D), 1, c.Hk, T, c.D)
		v := g.FromFloats(rnd(c.Hk*T*c.D), 1, c.Hk, T, c.D)
		m := g.FromFloats(mask, c.L, T)
		scale := float32(1 / math.Sqrt(float64(c.D)))
		keep := c.k*c.r + c.r - 1
		dense := g.Floats(g.sdpaMasked(q, k, v, scale, m, 0))
		rows := g.Floats(g.sdpaMasked(q, k, v, scale, m, keep))
		worst := 0.0
		for i := range dense {
			if math.IsNaN(float64(rows[i])) {
				t.Fatalf("%+v: NaN at %d", c, i)
			}
			worst = math.Max(worst, math.Abs(float64(dense[i]-rows[i])))
		}
		t.Logf("%+v: lists of %d keys for a context of %d, largest difference %.3g", c, min(T, 8*keep), T, worst)
		if worst > 1e-3 {
			t.Errorf("%+v: largest difference %.3g from the dense kernel", c, worst)
		}
	}
}
