//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A PROMPT'S ATTENTION IN THE TOKENS' ORDER IS RELATTEND'S, TRANSPOSED.
//
// MEMDOORLLM_GGML_REL_TOKENS=1: RelAttendTokens takes q [1, L, H, D] as the
// projections give it and returns [1, L, H*D]; the model did that with
// RelAttend on q transposed into the heads' order and its output transposed
// back. The setup is TestRelAttendByFlashAttentionIsTheGatheredBiasAttention's.
func TestRelAttendTokensIsRelAttendTransposed(t *testing.T) {
	const H, G, D, T, L, dr, R = 4, 2, 128, 40, 24, 4, 8
	k, v := rnd(G*(T+L)*D, 71), rnd(G*(T+L)*D, 72)
	q, rel := rnd(L*H*D, 73), rnd(L*H*dr, 74)
	proj, sinks := rnd(dr*(R+1), 75), rnd(L*H, 76)
	t.Setenv("MEMDOORLLM_GGML_REL_FA", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_TOKENS", "1")
	for _, window := range []int{0, 16} {
		g := New()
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
		qt := g.FromFloats(q, 1, L, H, D)
		args := func() (engine.Tensor, engine.Tensor, engine.Tensor) {
			return g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H)
		}
		r, p, s := args()
		tokens := g.RelAttendTokens(qt, kc, vc, r, p, s, T, window, 0.09, 1)
		if tokens == nil {
			t.Fatalf("window %d: RelAttendTokens took no prompt", window)
		}
		if sh := tokens.Shape(); len(sh) != 3 || sh[1] != L || sh[2] != H*D {
			t.Fatalf("window %d: shape %v, want [1 %d %d]", window, sh, L, H*D)
		}
		r, p, s = args()
		heads := g.RelAttend(g.Transpose(qt, 0, 2, 1, 3), kc, vc, r, p, s, T, window, 0.09, 1)
		if heads == nil {
			t.Fatalf("window %d: RelAttend read no caches in place", window)
		}
		want := g.Floats(g.Reshape(g.Transpose(heads, 0, 2, 1, 3), 1, L, H*D))
		_, largest := maxAbs(want)
		diffOK(t, fmt.Sprintf("window %d: the tokens' order against the heads'", window), 1e-5*largest, g.Floats(tokens), want)
		g.Close()
	}
}
