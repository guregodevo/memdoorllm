//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A PROMPT'S RELATIVE ATTENTION BY FLASH ATTENTION IS THE ATTENTION OF THE
// GATHERED BIAS.
//
// 4 query heads on 2 key heads of 128, 40 cache slots then a chunk of 24
// queries, taken in pieces of 8 (MEMDOORLLM_GGML_REL_PIECE), with a bias
// extent of 8 and a window of 16 or none: MEMDOORLLM_GGML_REL_FA=1 is within
// 1% of the largest output of the gathered bias's, the sink taken out of the
// bias in its product (MEMDOORLLM_GGML_REL_SINKROW, the default) or in a pass
// of its own; the two within 1e-3 of each other.
func TestRelAttendByFlashAttentionIsTheGatheredBiasAttention(t *testing.T) {
	const H, G, D, T, L, dr, R = 4, 2, 128, 40, 24, 4, 8
	k, v := rnd(G*(T+L)*D, 71), rnd(G*(T+L)*D, 72)
	q, rel := rnd(H*L*D, 73), rnd(L*H*dr, 74)
	proj, sinks := rnd(dr*(R+1), 75), rnd(L*H, 76)
	t.Setenv("MEMDOORLLM_GGML_REL_PIECE", "8")
	for _, window := range []int{0, 16} {
		outs := map[string][]float32{}
		for _, arm := range []string{"0", "1", "1 sink row"} {
			fa, sinkRow := arm[:1], "0"
			if arm == "1 sink row" {
				sinkRow = "1"
			}
			t.Setenv("MEMDOORLLM_GGML_REL_FA", fa)
			t.Setenv("MEMDOORLLM_GGML_REL_SINKROW", sinkRow)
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
			out := g.RelAttend(g.FromFloats(q, 1, H, L, D), kc, vc, g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H), T, window, 0.09, 1)
			if out == nil {
				t.Fatalf("MEMDOORLLM_GGML_REL_FA=%s, window %d: RelAttend read no caches in place", fa, window)
			}
			outs[arm] = g.Floats(out)
			g.Close()
		}
		_, largest := maxAbs(outs["0"])
		diffOK(t, fmt.Sprintf("window %d: flash attention against the gathered bias", window), 1e-2*largest, outs["1"], outs["0"])
		diffOK(t, fmt.Sprintf("window %d: flash attention, the sink row, against the gathered bias", window), 1e-2*largest, outs["1 sink row"], outs["0"])
		diffOK(t, fmt.Sprintf("window %d: the sink row against the sink's own pass", window), 1e-3*largest, outs["1 sink row"], outs["1"])
		d := make([]float32, len(outs["1"]))
		for i := range d {
			d[i] = outs["1 sink row"][i] - outs["1"][i]
		}
		_, most := maxAbs(d)
		t.Logf("window %d: the sink row is %.3g off the sink's own pass, of %.3g", window, most, largest)
	}
}
