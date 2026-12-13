//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE PIECES OF A PROMPT'S ATTENTION WRITTEN ONCE ARE THE CONCATENATED ONES.
//
// MEMDOORLLM_GGML_REL_JOIN=1 writes each piece's result into the layer's
// output; without it the pieces are concatenated one after another. The
// same values, bit for bit: 24 queries in pieces of 8 and of 7 (a short
// last piece), a window of 16 or none.
func TestThePiecesWrittenOnceAreTheConcatenatedOnes(t *testing.T) {
	const H, G, D, T, L, dr, R = 4, 2, 128, 40, 24, 4, 8
	k, v := rnd(G*(T+L)*D, 71), rnd(G*(T+L)*D, 72)
	q, rel := rnd(H*L*D, 73), rnd(L*H*dr, 74)
	proj, sinks := rnd(dr*(R+1), 75), rnd(L*H, 76)
	t.Setenv("MEMDOORLLM_GGML_REL_FA", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_SINKROW", "1")
	for _, piece := range []string{"8", "7"} {
		for _, window := range []int{0, 16} {
			t.Run(fmt.Sprintf("piece=%s window=%d", piece, window), func(t *testing.T) {
				t.Setenv("MEMDOORLLM_GGML_REL_PIECE", piece)
				run := func(join string) []float32 {
					t.Setenv("MEMDOORLLM_GGML_REL_JOIN", join)
					g := New()
					defer g.Close()
					g.ReserveCache(128)
					part := func(x []float32, from, n int) []float32 {
						out := make([]float32, 0, G*n*D)
						for h := 0; h < G; h++ {
							out = append(out, x[(h*(T+L)+from)*D:(h*(T+L)+from+n)*D]...)
						}
						return out
					}
					kc := g.Cast(g.FromFloats(part(k, 0, T), 1, G, T, D), engine.F16)
					vc := g.Cast(g.FromFloats(part(v, 0, T), 1, G, T, D), engine.F16)
					kc = g.Concat(kc, g.Cast(g.FromFloats(part(k, T, L), 1, G, L, D), engine.F16), 2)
					vc = g.AppendValuesT(vc, g.Cast(g.FromFloats(part(v, T, L), 1, G, L, D), engine.F16))
					out := g.RelAttend(g.FromFloats(q, 1, H, L, D), kc, vc, g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H), T, window, 0.09, 1)
					if out == nil {
						t.Fatal("RelAttend read no caches in place")
					}
					return g.Floats(out)
				}
				concat, once := run("0"), run("1")
				if len(once) != H*L*D {
					t.Fatalf("%d values, want %d", len(once), H*L*D)
				}
				for i := range concat {
					if once[i] != concat[i] {
						t.Fatalf("value %d: written once %g, concatenated %g", i, once[i], concat[i])
					}
				}
			})
		}
	}
}
