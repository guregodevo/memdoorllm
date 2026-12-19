//go:build ggml

package ggml

import (
	"math"
	"testing"
)

// A MIXTURE'S EXPERTS SUMMED BY EXPERTSUM ARE THEIR WEIGHTED SUM, within f32
// rounding of the sum in f64: y [1, L, K, D] times w [1, L, K], the rows
// added in turn (MEMDOORLLM_GGML_EXPERT_SUM=1), at 1 and 37 rows, 2, 6 and 15
// experts. Without the flag, or with 1 or 16 experts, it gives nil and the
// caller sums as before.
func TestTheExpertsSummedAreTheirWeightedSum(t *testing.T) {
	g := New()
	defer g.Close()
	const D = 96
	t.Setenv("MEMDOORLLM_GGML_EXPERT_SUM", "1")
	for _, L := range []int{1, 37} {
		for _, K := range []int{2, 6, 15} {
			yv, wv := rnd(L*K*D, int64(7+L+K)), rnd(L*K, int64(11+L+K))
			out := g.ExpertSum(g.FromFloats(yv, 1, L, K, D), g.FromFloats(wv, 1, L, K))
			if out == nil {
				t.Fatalf("L=%d K=%d: nil", L, K)
			}
			if sh := out.Shape(); len(sh) != 3 || sh[1] != L || sh[2] != D {
				t.Fatalf("L=%d K=%d: shape %v", L, K, sh)
			}
			got := g.Floats(out)
			for l := 0; l < L; l++ {
				for d := 0; d < D; d++ {
					var want, mag float64
					for k := 0; k < K; k++ {
						p := float64(yv[(l*K+k)*D+d]) * float64(wv[l*K+k])
						want += p
						mag += math.Abs(p)
					}
					if diff := math.Abs(float64(got[l*D+d]) - want); diff > 1e-6*(1+mag) {
						t.Fatalf("L=%d K=%d row %d col %d: %g, want %g", L, K, l, d, got[l*D+d], want)
					}
				}
			}
		}
	}
	for _, K := range []int{1, 16} {
		if g.ExpertSum(g.FromFloats(rnd(K*D, 3), 1, 1, K, D), g.FromFloats(rnd(K, 5), 1, 1, K)) != nil {
			t.Errorf("K=%d: a sum outside the fused kernel's 2 to 15 experts", K)
		}
	}
	t.Setenv("MEMDOORLLM_GGML_EXPERT_SUM", "")
	if g.ExpertSum(g.FromFloats(rnd(6*D, 3), 1, 1, 6, D), g.FromFloats(rnd(6, 5), 1, 1, 6)) != nil {
		t.Error("a sum without MEMDOORLLM_GGML_EXPERT_SUM=1")
	}
}
