//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE GATES' PRODUCTS STACKED ARE THE BATCHED ONES, WITHIN ROUNDING.
//
// MEMDOORLLM_GGML_GATES_STACK=1 gives the n gates' down products of 17 to
// 64 rows as one product of the gates stacked, read back as a view of its
// n diagonal blocks. The mix is held to the batched form's at 17, 40 and
// 64 rows, n inputs or one shared, and is the batched form itself at 16
// and 65 rows, where the stacked product does not apply. On a GPU both
// forms go to cuBLAS, which rounds f32 products as TF32.
func TestTheGatesStackedAreTheBatchedOnes(t *testing.T) {
	const D, rank, n = 64, 8, 3
	g := New()
	defer g.Close()
	tol := 1e-5
	if !g.cpu {
		tol = 1e-2
	}
	var downs, forgets, admits []engine.Tensor
	weight := func(seed int64, shape ...int) engine.Tensor {
		w := g.FromFloats(rnd(shape[0]*shape[1], seed), shape...)
		g.Pin(w)
		return w
	}
	for i := 0; i < n; i++ {
		downs = append(downs, weight(int64(10+i), 2*D, rank))
		forgets = append(forgets, weight(int64(20+i), rank, D))
		admits = append(admits, weight(int64(30+i), rank, D))
	}
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
	for _, L := range []int{16, 17, 40, 64, 65} {
		for _, shared := range []bool{false, true} {
			t.Run(fmt.Sprintf("L=%d shared=%v", L, shared), func(t *testing.T) {
				hShape, hn := []int{1, L, n, D}, L*n*D
				if shared {
					hShape, hn = []int{1, L, D}, L*D
				}
				h := g.FromFloats(rnd(hn, 41), hShape...)
				msgs := g.Slice(g.FromFloats(rnd(L*4*D, 43), 1, L, 4, D), 2, 0, n)
				mix := func(stack string) []float32 {
					t.Setenv("MEMDOORLLM_GGML_GATES_STACK", stack)
					out := g.GateMixRows(h, msgs, downs, forgets, admits, 1e-6)
					if out == nil {
						t.Fatal("no gate mix")
					}
					return g.Floats(out)
				}
				batch, stacked := mix("0"), mix("1")
				if len(stacked) != L*n*D {
					t.Fatalf("%d values, want %d", len(stacked), L*n*D)
				}
				same := true
				for i := range batch {
					if stacked[i] != batch[i] {
						same = false
					}
					if diff := math.Abs(float64(stacked[i] - batch[i])); diff > tol*(1+math.Abs(float64(batch[i]))) {
						t.Fatalf("element %d: stacked %g, batched %g", i, stacked[i], batch[i])
					}
				}
				if (L <= thinRowsMax || L > stackGatesMax) && !same {
					t.Fatalf("%d rows: outside the stacked product's rows, yet not the batched form's values", L)
				}
			})
		}
	}
}
