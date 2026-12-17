//go:build ggml

package ggml

import (
	"math"
	"testing"
)

// XIELU is transformers' xIELU from the checkpoint's raw parameters:
// softplus taken of alpha_p, and of alpha_n plus beta.
func TestXIELUIsTransformersXIELU(t *testing.T) {
	g := New()
	defer g.Close()
	xs := []float32{-6, -1.5, -0.3, -1e-3, -1e-7, 0, 1e-7, 1e-3, 0.3, 1.5, 6}
	const alphaN, alphaP, beta, eps = 0.4, -0.2, 0.5, -1e-6
	got := g.Floats(g.XIELU(g.FromFloats(xs, len(xs)), alphaN, alphaP, beta, eps))
	sp := func(v float64) float64 { return math.Log1p(math.Exp(v)) }
	ap, an := sp(alphaP), beta+sp(alphaN)
	for i, x := range xs {
		v := float64(x)
		want := ap*v*v + beta*v
		if v <= 0 {
			want = (math.Expm1(math.Min(v, eps))-v)*an + beta*v
		}
		if d := math.Abs(float64(got[i]) - want); d > 1e-6*math.Max(1, math.Abs(want)) {
			t.Errorf("xIELU(%g) = %g, want %g", x, got[i], want)
		}
	}
}
