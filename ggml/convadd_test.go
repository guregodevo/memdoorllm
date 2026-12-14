//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A PROMPT'S CONVOLUTION AS ONE KERNEL IS THE FIVE'S, TO THE BIT.
//
// MEMDOORLLM_GGML_CONV_ADD=1 (scripts/ggml-patches/conv-add.py), on a GPU:
// a prompt of 5 and of 70 tokens of 256 channels, a filter of 4 taps, with
// the inputs before it or none, the residual added or not; then 3 prompts
// of 6 tokens side by side, none with inputs before it. The kernel sums in
// ssm_conv's order and rounds the add, the scale and the last add each on
// its own, so its values are those of the inputs joined, ssm_conv, Add,
// ScalarMul and Add.
func TestAPromptsConvolutionAsOneKernelIsTheFives(t *testing.T) {
	const C, K = 256, 4
	g := New()
	defer g.Close()
	if !g.convAddPatched() {
		t.Skip("conv-add.py is a CUDA patch")
	}
	t.Setenv("MEMDOORLLM_GGML_CONV_ADD", "1")
	scale := float32(1 / math.Sqrt(K+1))
	w := g.FromFloats(rnd(C*K, 3), C, K, 1)
	g.Pin(w)
	same := func(t *testing.T, one, five engine.Tensor) {
		t.Helper()
		if one == nil {
			t.Fatal("no ConvAdd")
		}
		a, b := g.Floats(one), g.Floats(five)
		if len(a) != len(b) {
			t.Fatalf("%d values, want %d", len(a), len(b))
		}
		for i := range b {
			if a[i] != b[i] {
				t.Fatalf("element %d: one kernel %.9g, five %.9g", i, a[i], b[i])
			}
		}
	}
	for _, L := range []int{5, 70} {
		for _, withTail := range []bool{false, true} {
			for _, withPlus := range []bool{false, true} {
				t.Run(fmt.Sprintf("L=%d tail=%v plus=%v", L, withTail, withPlus), func(t *testing.T) {
					x := g.FromFloats(rnd(L*C, 5), 1, L, C)
					var tail, plus engine.Tensor
					before := g.FromFloats(make([]float32, (K-1)*C), 1, K-1, C)
					if withTail {
						tail = g.FromFloats(rnd((K-1)*C, 7), 1, K-1, C)
						before = tail
					}
					five := g.ScalarMul(g.Add(g.Conv1dDepthwise(g.Concat(before, x, 1), w), x), scale)
					if withPlus {
						plus = g.FromFloats(rnd(L*C, 9), 1, L, C)
						five = g.Add(plus, five)
					}
					same(t, g.ConvAdd(x, w, tail, plus, L, scale), five)
				})
			}
		}
	}
	t.Run("3 rows of 6", func(t *testing.T) {
		const B, n = 3, 6
		x := g.FromFloats(rnd(B*n*C, 11), 1, B*n, C)
		plus := g.FromFloats(rnd(B*n*C, 13), 1, B*n, C)
		xb := g.Reshape(x, B, n, C)
		window := g.Concat(g.FromFloats(make([]float32, B*(K-1)*C), B, K-1, C), xb, 1)
		five := g.Add(plus, g.Reshape(g.ScalarMul(g.Add(g.Conv1dDepthwise(window, w), xb), scale), 1, B*n, C))
		same(t, g.ConvAdd(x, w, nil, plus, n, scale), five)
	})
}

// A DYNAMIC CONVOLUTION AS ONE KERNEL IS ITS TAPS', TO THE BIT.
//
// conv-add.py with a filter each token adds per head, on a GPU: a prompt
// of 5 and of 70 tokens of 8 heads of 32 channels, 4 taps, with the inputs
// before it or none. Its values are those of Inkling 2's dynamicConv: the
// static and the chosen taps added, each tap's slice of the inputs times
// its slice of the filter, newest first, summed in that order, the input
// added and the sum scaled.
func TestADynamicConvolutionAsOneKernelIsItsTaps(t *testing.T) {
	const H, D, K = 8, 32, 4
	const C = H * D
	g := New()
	defer g.Close()
	if !g.convAddDynPatched() {
		t.Skip("conv-add.py is a CUDA patch")
	}
	t.Setenv("MEMDOORLLM_GGML_CONV_ADD", "1")
	scale := float32(1 / math.Sqrt(2*K+1))
	static := g.FromFloats(rnd(C*K, 3), H, D, K)
	g.Pin(static)
	for _, L := range []int{5, 70} {
		for _, withTail := range []bool{false, true} {
			t.Run(fmt.Sprintf("L=%d tail=%v", L, withTail), func(t *testing.T) {
				x := g.FromFloats(rnd(L*C, 5), 1, L, C)
				chosen := g.FromFloats(rnd(L*H*K, 9), 1, L, H*K)
				var tail engine.Tensor
				before := g.FromFloats(make([]float32, (K-1)*C), 1, K-1, C)
				if withTail {
					tail = g.FromFloats(rnd((K-1)*C, 7), 1, K-1, C)
					before = tail
				}
				weights := g.Add(g.Reshape(chosen, 1, L, H, 1, K), static)
				window := g.Concat(before, x, 1)
				var taps engine.Tensor
				for lag := 0; lag < K; lag++ {
					at := K - 1 - lag
					term := g.Mul(g.Reshape(g.Slice(window, 1, at, at+L), 1, L, H, D), g.Reshape(g.Slice(weights, 4, lag, lag+1), 1, L, H, D))
					if taps == nil {
						taps = term
					} else {
						taps = g.Add(taps, term)
					}
				}
				want := g.Floats(g.ScalarMul(g.Add(g.Reshape(taps, 1, L, C), x), scale))
				one := g.ConvAddDyn(x, static, chosen, tail, scale)
				if one == nil {
					t.Fatal("no ConvAddDyn")
				}
				got := g.Floats(one)
				if len(got) != len(want) {
					t.Fatalf("%d values, want %d", len(got), len(want))
				}
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("element %d: one kernel %.9g, taps %.9g", i, got[i], want[i])
					}
				}
			})
		}
	}
}
