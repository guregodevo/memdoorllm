//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A PROMPT'S ATTENTION IN ONE CALL IS THE ATTENTION IN PIECES.
//
// MEMDOORLLM_GGML_REL_ONE=1 reads a prompt's biased attention in one call a
// layer (scripts/ggml-patches/rel-one.py), the distance of each query to each
// key computed in the kernel; without it, in pieces with a bias index and a
// mask. Both round the weights to f16 on tensor cores: the same values to
// 2e-3. 300 queries after 40 kept tokens (and none), 24 heads over 8 keys,
// a window of 64 or none, the pieces of 7 queries.
func TestAPromptsAttentionInOneCallIsTheAttentionInPieces(t *testing.T) {
	g0 := New()
	one := g0.relOnePatched()
	g0.Close()
	if !one {
		t.Skip("rel-one.py is a CUDA patch")
	}
	const H, G, D, dr, R = 24, 8, 128, 4, 64
	t.Setenv("MEMDOORLLM_GGML_REL_FA", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_SINKROW", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_PIECE", "7")
	t.Setenv("MEMDOORLLM_GGML_REL_TOKENS", "1")
	for _, T := range []int{0, 40} {
		for _, window := range []int{0, 64} {
			for _, tokens := range []bool{false, true} {
				t.Run(fmt.Sprintf("kept=%d window=%d tokens=%v", T, window, tokens), func(t *testing.T) {
					const L = 300
					k, v := rnd(G*(T+L)*D, 81), rnd(G*(T+L)*D, 82)
					q, rel := rnd(H*L*D, 83), rnd(L*H*dr, 84)
					proj, sinks := rnd(dr*(R+1), 85), rnd(L*H, 86)
					run := func(oneCall string) []float32 {
						t.Setenv("MEMDOORLLM_GGML_REL_ONE", oneCall)
						g := New()
						defer g.Close()
						g.ReserveCache(512)
						part := func(x []float32, from, n int) []float32 {
							out := make([]float32, 0, G*n*D)
							for h := 0; h < G; h++ {
								out = append(out, x[(h*(T+L)+from)*D:(h*(T+L)+from+n)*D]...)
							}
							return out
						}
						var kc, vc engine.Tensor
						if T > 0 {
							kc = g.Cast(g.FromFloats(part(k, 0, T), 1, G, T, D), engine.F16)
							vc = g.Cast(g.FromFloats(part(v, 0, T), 1, G, T, D), engine.F16)
							kc = g.Concat(kc, g.Cast(g.FromFloats(part(k, T, L), 1, G, L, D), engine.F16), 2)
							vc = g.AppendValuesT(vc, g.Cast(g.FromFloats(part(v, T, L), 1, G, L, D), engine.F16))
						} else {
							kc = g.Concat(g.Cast(g.FromFloats(part(k, 0, 1), 1, G, 1, D), engine.F16), g.Cast(g.FromFloats(part(k, 1, L-1), 1, G, L-1, D), engine.F16), 2)
							vc = g.AppendValuesT(g.Cast(g.FromFloats(part(v, 0, 1), 1, G, 1, D), engine.F16), g.Cast(g.FromFloats(part(v, 1, L-1), 1, G, L-1, D), engine.F16))
						}
						var out engine.Tensor
						if tokens {
							out = g.RelAttendTokens(g.FromFloats(q, 1, L, H, D), kc, vc, g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H), T, window, 0.09, 1)
						} else {
							out = g.RelAttend(g.FromFloats(q, 1, H, L, D), kc, vc, g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H), T, window, 0.09, 1)
						}
						if out == nil {
							t.Fatal("no attention read the caches in place")
						}
						return g.Floats(out)
					}
					pieces, whole := run("0"), run("1")
					if len(whole) != H*L*D || len(pieces) != H*L*D {
						t.Fatalf("%d and %d values, want %d", len(pieces), len(whole), H*L*D)
					}
					worst := 0.0
					for i := range pieces {
						worst = math.Max(worst, math.Abs(float64(whole[i]-pieces[i])))
					}
					if worst > 2e-3 {
						t.Fatalf("one call and pieces differ by %g", worst)
					}
				})
			}
		}
	}
}
