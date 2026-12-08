//go:build ggml

package ggml

import (
	"math"
	"testing"
)

// THE CAPPED SWIGLU IS tanh(gate/gateCap)·sigmoid(gate)·tanh(up/upCap),
// EITHER WAY IT IS BUILT.
//
// 37 tokens, 8 experts each, 2·96 values a row (gate's half, then up's),
// with MEMDOORLLM_GGML_SITU 0 (five ops) and 1, the default (llama.cpp's
// situ nodes, fused into one kernel on CUDA): within 1e-4 of the largest output of the
// sum computed in Go (CUDA's tanh is 1.2e-5 off it either way).
func TestCappedSwiGLUIsTheSituOfBothHalves(t *testing.T) {
	const L, K, I = 37, 8, 96
	const gateCap, upCap = 7.5, 3.25
	x := rnd(L*K*2*I, 161)
	for i := range x {
		x[i] *= 12 // past both caps
	}
	want := make([]float32, L*K*I)
	for r := 0; r < L*K; r++ {
		for i := 0; i < I; i++ {
			g, u := float64(x[r*2*I+i]), float64(x[r*2*I+I+i])
			want[r*I+i] = float32(math.Tanh(g/gateCap) / (1 + math.Exp(-g)) * math.Tanh(u/upCap))
		}
	}
	for _, situ := range []string{"0", "1"} {
		t.Run("MEMDOORLLM_GGML_SITU="+situ, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_SITU", situ)
			g := New()
			defer g.Close()
			out := g.CappedSwiGLU(g.FromFloats(x, 1, L, K, 1, 2*I), gateCap, upCap)
			if s := out.Shape(); len(s) != 5 || s[1] != L || s[2] != K || s[4] != I {
				t.Fatalf("shape %v", s)
			}
			_, largest := maxAbs(want)
			diffOK(t, "situ", 1e-4*largest, g.Floats(out), want)
		})
	}
}
