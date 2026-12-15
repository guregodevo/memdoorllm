//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// A decode step's dynamic convolution as one kernel (conv-taps.py) gives
// the bits of the gather, add, products, sum and scale it replaces, on one
// row and on B rows, flat sums or not.
func TestTheDynamicConvolutionAsOneKernelIsTheNine(t *testing.T) {
	g := New()
	defer g.Close()
	if g.cpu || !g.convTapsPatched() {
		t.Skip("needs ggml-cuda with conv-taps.py")
	}
	const H, D = 2, 64
	for _, K := range []int{3, 4} {
		static := g.FromFloats(rnd(H*D*K, int64(50+K)), H, D, K)
		g.Pin(static)
		for _, B := range []int{1, 2, 8, 17, 40} {
			for _, flat := range []string{"0", "1"} {
				t.Run(fmt.Sprintf("K=%d B=%d flat=%s", K, B, flat), func(t *testing.T) {
					t.Setenv("MEMDOORLLM_GGML_FLATCONV", flat)
					conv := func(on string) []float32 {
						t.Setenv("MEMDOORLLM_GGML_CONV_TAPS", on)
						window := g.FromFloats(rnd(B*H*D*K, 61), B, H*D, K)
						dyn := g.FromFloats(rnd(B*H*K, 62), 1, B, H*K)
						out := g.ConvTapsDyn(window, static, dyn)
						if out == nil {
							t.Fatal("no convolution")
						}
						return g.Floats(out)
					}
					nine, one := conv("0"), conv("1")
					for i := range nine {
						if math.Float32bits(nine[i]) != math.Float32bits(one[i]) {
							t.Fatalf("at %d: nine kernels %v, one %v", i, nine[i], one[i])
						}
					}
				})
			}
		}
	}
}
