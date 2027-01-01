//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"testing"
)

// EACH 8 QUERIES OVER THE KEYS THEIR PICKS LIST GIVE THE DENSE KERNEL'S
// ATTENTION UNDER THE PICKED MASK (sdpaPicked): picks of random scores, a
// chunk not a multiple of 8, lists shorter than the context and as long as
// it, Qwen4's heads (256 wide, 8 query heads a key head). Only the order of
// the sums differs.
func TestEachGroupOverItsPickedKeysIsTheDenseMaskedAttention(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("no JIT on this backend")
	}
	rng := rand.New(rand.NewSource(19))
	for _, c := range []struct{ L, offset, r, k, H, Hk, D int }{
		{37, 1463, 4, 8, 16, 2, 64},
		{24, 216, 4, 8, 8, 1, 64},
		{9, 2000, 16, 4, 4, 2, 64},
		{70, 4030, 4, 128, 16, 2, 256},
	} {
		T := c.offset + c.L
		nb := T / c.r
		s := make([]float32, c.L*nb)
		for i := range s {
			s[i] = rng.Float32()
		}
		pos := make([]int, c.L)
		for l := range pos {
			pos[l] = c.offset + l
		}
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
		picks, sv := g.PickBlocks(g.FromFloats(s, c.L, nb), pos, c.r, min(c.k, nb))
		m := g.PickedMask(picks, sv, pos, T, c.r)
		scale := float32(1 / math.Sqrt(float64(c.D)))
		dense := g.Floats(g.sdpaMasked(q, k, v, scale, m, 0, false))
		got := g.sdpaPicked(q, k, v, scale, as(m).picked)
		if got == nil {
			t.Fatalf("%+v: sdpaPicked does not apply", c)
		}
		rows := g.Floats(got)
		worst := 0.0
		for i := range dense {
			if math.IsNaN(float64(rows[i])) {
				t.Fatalf("%+v: NaN at %d", c, i)
			}
			worst = math.Max(worst, math.Abs(float64(dense[i]-rows[i])))
		}
		t.Logf("%+v: largest difference %.3g", c, worst)
		if worst > 1e-3 {
			t.Errorf("%+v: largest difference %.3g from the dense kernel", c, worst)
		}
	}
}
