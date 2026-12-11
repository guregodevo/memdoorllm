//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE GATES MIXED IN PLACE ARE THE BATCHED FORM'S, WITHIN ROUNDING.
//
// MEMDOORLLM_GGML_GATES_IN_PLACE=1 reads h and the messages through views:
// n inputs or one shared, the messages a slice of four as the layer gives
// them, one gate alone as the MLP's, a prompt's tokens or one row's token
// (a row alone and in a batch take the same path). On a GPU, a product whose gates
// are not a batch goes to cuBLAS, which rounds f32 products as TF32: the
// batched form of one gate is 0.0064 off the CPU's on an RTX 5090, the gates
// of one shared h mixed in place 0.0031 off, where the batched three are 6e-6.
func TestTheGatesMixedInPlaceAreTheBatchedOnes(t *testing.T) {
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
					mix := func(inPlace string) []float32 {
						t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", inPlace)
						out := g.GateMixRows(h, msgs, downs[:n], forgets[:n], admits[:n], 1e-6)
						if out == nil {
							t.Fatal("no gate mix")
						}
						if s := out.Shape(); len(s) != 4 || s[1] != L || s[2] != n || s[3] != D {
							t.Fatalf("shape %v", s)
						}
						return g.Floats(out)
					}
					batch, inPlace := mix("0"), mix("1")
					for i := range batch {
						if diff := math.Abs(float64(inPlace[i] - batch[i])); diff > tol*(1+math.Abs(float64(batch[i]))) {
							t.Fatalf("element %d: in place %g, batched %g", i, inPlace[i], batch[i])
						}
					}
				})
			}
		}
	}
}
