//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE GATES' END AS ONE KERNEL IS THE FIVE'S, TO THE BIT.
//
// MEMDOORLLM_GGML_GATE_TAIL=1 (scripts/ggml-patches/gate-tail.py), on a GPU:
// one token and five, one gate and three, h one a gate or one shared, the
// messages a slice of four as the layer gives them. The kernel rounds each
// product and sum on its own, so its values are the five kernels'.
func TestTheGatesEndAsOneKernelIsTheFives(t *testing.T) {
	const D, rank = 64, 8
	g := New()
	defer g.Close()
	if !g.gateTailPatched() {
		t.Skip("gate-tail.py is a CUDA patch")
	}
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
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
	for _, L := range []int{1, 5} {
		for _, n := range []int{1, 3} {
			for _, shared := range []bool{false, true} {
				t.Run(fmt.Sprintf("L=%d n=%d shared=%v", L, n, shared), func(t *testing.T) {
					hShape, hn := []int{1, L, n, D}, L*n*D
					if shared {
						hShape, hn = []int{1, L, D}, L*D
					}
					h := g.FromFloats(rnd(hn, 41), hShape...)
					msgs := g.Slice(g.FromFloats(rnd(L*4*D, 43), 1, L, 4, D), 2, 0, n)
					mix := func(tail string) []float32 {
						t.Setenv("MEMDOORLLM_GGML_GATE_TAIL", tail)
						out := g.GateMixRows(h, msgs, downs[:n], forgets[:n], admits[:n], 1e-6)
						if out == nil {
							t.Fatal("no gate mix")
						}
						if s := out.Shape(); len(s) != 4 || s[1] != L || s[2] != n || s[3] != D {
							t.Fatalf("shape %v", s)
						}
						return g.Floats(out)
					}
					five, one := mix("0"), mix("1")
					for i := range five {
						if one[i] != five[i] {
							t.Fatalf("element %d: one kernel %.9g, five %.9g", i, one[i], five[i])
						}
					}
				})
			}
		}
	}
}
