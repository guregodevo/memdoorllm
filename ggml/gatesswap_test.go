//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// ONE TOKEN'S GATES TIMES THE OPERANDS SWAPPED ARE THE GATES, WITHIN ROUNDING.
//
// MEMDOORLLM_GGML_GATES_SWAP=1 computes one token's gates [2D, rank] times
// s as s times the gates, one gate's two halves as two batches: the same
// memory out. The plain mix of one gate, the batched mix of one or three
// gates (h shared or not), and the batched mix in place give the mix with
// the operands in order. On a GPU the swapped product goes to cuBLAS, whose
// handle rounds f32 products as TF32.
func TestOneTokensGatesWithTheOperandsSwappedAreTheGates(t *testing.T) {
	const D, rank = 64, 8
	g := New()
	defer g.Close()
	tol := 1e-5
	if !g.cpu {
		tol = 1e-2
	}
	weight := func(seed int64, shape ...int) engine.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		w := g.FromFloats(rnd(n, seed), shape...)
		g.Pin(w)
		return w
	}
	var downs, forgets, admits []engine.Tensor
	for i := 0; i < 3; i++ {
		downs = append(downs, weight(int64(10+i), 2*D, rank))
		forgets = append(forgets, weight(int64(20+i), rank, D))
		admits = append(admits, weight(int64(30+i), rank, D))
	}
	same := func(t *testing.T, mix func() engine.Tensor) {
		run := func(swap string) []float32 {
			t.Setenv("MEMDOORLLM_GGML_GATES_SWAP", swap)
			out := mix()
			if out == nil {
				t.Fatal("no gate mix")
			}
			return g.Floats(out)
		}
		want, got := run("0"), run("1")
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); d > tol*(1+math.Abs(float64(want[i]))) {
				t.Fatalf("element %d: swapped %g, in order %g", i, got[i], want[i])
			}
		}
	}
	t.Run("one gate", func(t *testing.T) {
		h, m := g.FromFloats(rnd(D, 41), 1, 1, D), g.FromFloats(rnd(D, 43), 1, 1, D)
		same(t, func() engine.Tensor { return g.GateMix(h, m, downs[0], forgets[0], admits[0], 1e-6) })
	})
	for _, inPlace := range []string{"0", "1"} {
		for _, n := range []int{1, 3} {
			for _, shared := range []bool{false, true} {
				t.Run(fmt.Sprintf("rows n=%d shared=%v in place=%s", n, shared, inPlace), func(t *testing.T) {
					t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", inPlace)
					hShape, hn := []int{1, 1, n, D}, n*D
					if shared {
						hShape, hn = []int{1, 1, D}, D
					}
					h := g.FromFloats(rnd(hn, 41), hShape...)
					msgs := g.Slice(g.FromFloats(rnd(4*D, 43), 1, 1, 4, D), 2, 0, n)
					same(t, func() engine.Tensor { return g.GateMixRows(h, msgs, downs[:n], forgets[:n], admits[:n], 1e-6) })
				})
			}
		}
	}
}
