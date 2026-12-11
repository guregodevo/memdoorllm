//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// A ROW'S CONVOLUTION BY SSM_CONV IS THE PRODUCT SUMMED OVER THE TAPS.
//
// MEMDOORLLM_GGML_CONV_SSM=1: ConvTaps over B rows' windows [B, C, K] is one
// ssm_conv, as a prompt's convolution is. It gives the product of the
// windows and the taps summed over the K taps, as the path it replaces,
// within float rounding of the terms (the adds go in another order).
func TestARowsConvolutionBySSMConvIsTheProductSummedOverTheTaps(t *testing.T) {
	const C, K = 128, 4
	for _, B := range []int{1, 3} {
		t.Run(fmt.Sprintf("B=%d", B), func(t *testing.T) {
			g := New()
			defer g.Close()
			win := rnd(B*C*K, int64(3+B))
			taps := g.FromFloats(rnd(C*K, 9), 1, C, K)
			g.Pin(taps)
			g.Floats(taps)
			conv := func(ssm string) []float32 {
				t.Setenv("MEMDOORLLM_GGML_CONV_SSM", ssm)
				out := g.ConvTaps(g.FromFloats(win, B, C, K), taps)
				if out == nil {
					t.Fatal("ConvTaps: the taps are not a weight")
				}
				return g.Floats(out)
			}
			want, got := conv(""), conv("1")
			if len(got) != B*C {
				t.Fatalf("ssm_conv gave %d values, want %d", len(got), B*C)
			}
			for i := range want {
				if d := math.Abs(float64(got[i] - want[i])); d > 1e-5*(1+math.Abs(float64(want[i]))) {
					t.Fatalf("row %d channel %d: ssm_conv %g, product summed %g", i/C, i%C, got[i], want[i])
				}
			}
		})
	}
}
