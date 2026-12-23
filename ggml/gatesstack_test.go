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
// forms go to cuBLAS, which rounds f32 products as TF32: each is ~0.01 off
// the CPU's values (RTX 3090), and the two ~0.012 apart at values of 0.05.
// There the stacked form is held to the CPU backend's batched form, no
// further from it than twice the GPU's batched form is (#512).
func TestTheGatesStackedAreTheBatchedOnes(t *testing.T) {
	const D, rank, n = 64, 8, 3
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
	// mixes gives the batched and the stacked mix on a backend of its own.
	mixes := func(t *testing.T, cpu bool, L int, shared bool) (cpuBackend bool, batch, stacked []float32) {
		if cpu {
			t.Setenv("MEMDOORLLM_GGML_DEVICE", "cpu")
		}
		g := New()
		defer g.Close()
		t.Setenv("MEMDOORLLM_GGML_DEVICE", "")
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
		return g.cpu, mix("0"), mix("1")
	}
	worst := func(a, b []float32) (float64, int) {
		w, at := 0.0, 0
		for i := range a {
			if d := math.Abs(float64(a[i] - b[i])); d > w {
				w, at = d, i
			}
		}
		return w, at
	}
	for _, L := range []int{16, 17, 40, 64, 65} {
		for _, shared := range []bool{false, true} {
			t.Run(fmt.Sprintf("L=%d shared=%v", L, shared), func(t *testing.T) {
				cpu, batch, stacked := mixes(t, false, L, shared)
				if len(stacked) != L*n*D {
					t.Fatalf("%d values, want %d", len(stacked), L*n*D)
				}
				same := true
				for i := range batch {
					if stacked[i] != batch[i] {
						same = false
					}
				}
				if cpu {
					for i := range batch {
						if diff := math.Abs(float64(stacked[i] - batch[i])); diff > 1e-5*(1+math.Abs(float64(batch[i]))) {
							t.Fatalf("element %d: stacked %g, batched %g", i, stacked[i], batch[i])
						}
					}
				} else {
					_, exact, _ := mixes(t, true, L, shared)
					dB, _ := worst(batch, exact)
					if dS, at := worst(stacked, exact); dS > 2*dB {
						t.Fatalf("element %d: stacked %g, the CPU's %g: %.3g off, the GPU's batched form %.3g", at, stacked[at], exact[at], dS, dB)
					}
				}
				if (L <= thinRowsMax || L > stackGatesMax) && !same {
					t.Fatalf("%d rows: outside the stacked product's rows, yet not the batched form's values", L)
				}
			})
		}
	}
}
