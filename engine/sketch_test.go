package engine

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// TestASketchsQuantilesAreWithinItsAccuracy: 100,000 sizes spread over six
// orders of magnitude give p50 and p99 within 1% of the sorted values', in
// fewer than 1,000 buckets.
func TestASketchsQuantilesAreWithinItsAccuracy(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	var s QuantileSketch
	vs := make([]float64, 100_000)
	for i := range vs {
		vs[i] = math.Exp(r.Float64()*14) * 1024 // 1 KiB to ~1.2 GiB
		s.Add(vs[i])
	}
	slices.Sort(vs)
	for _, q := range []float64{0.5, 0.9, 0.99} {
		want := vs[int(q*float64(len(vs)-1))]
		if got := s.Quantile(q); math.Abs(got-want) > 0.0101*want {
			t.Errorf("p%g: %.0f, want %.0f within 1%%", q*100, got, want)
		}
	}
	if s.Max() != vs[len(vs)-1] || s.N() != int64(len(vs)) {
		t.Errorf("max %.0f of %d, want %.0f of %d", s.Max(), s.N(), vs[len(vs)-1], len(vs))
	}
	if len(s.counts) > 1000 {
		t.Errorf("%d buckets", len(s.counts))
	}
	c := s.Clone()
	s.Reset()
	if s.N() != 0 || s.Quantile(0.5) != 0 || c.N() != int64(len(vs)) {
		t.Errorf("reset: %d left, the clone %d", s.N(), c.N())
	}
	s.Add(0)
	s.Add(5)
	if s.Quantile(0) != 0 || s.Max() != 5 {
		t.Errorf("a zero and 5: p0 %g, max %g", s.Quantile(0), s.Max())
	}
}
