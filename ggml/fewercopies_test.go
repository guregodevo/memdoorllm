//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE SCAN READING Q, K AND V WHERE THEY LIE GIVES WHAT THEIR COPIES GAVE
// (MEMDOORLLM_GGML_FEWER_COPIES=1).
//
// The gated delta scan from the conv's output with the copies and without:
// one conversation's decode step, a prompt of five tokens, two conversations
// of three tokens. And the fused SwiGLU is silu(gate) * up.
func TestStridedInputsGiveWhatTheirCopiesGave(t *testing.T) {
	g := New()
	const Hk, Hv, D, K = 2, 4, 16, 4
	run := func(fewer bool, B, T int) [][]float32 {
		was := fewerCopies
		fewerCopies = fewer
		defer func() { fewerCopies = was }()
		cn := 2*Hk*D + Hv*D
		lg, bb, st := rnd(B*T*Hv, 31), rnd(B*T*Hv, 32), rnd(B*Hv*D*D, 33)
		for i := range lg {
			lg[i] = -float32(math.Abs(float64(lg[i])))
			bb[i] = 0.5 + 0.5*float32(math.Abs(float64(bb[i])))
		}
		// a projection wider than the conv's channels, computed in the graph
		wide := g.Add(g.FromFloats(rnd(B*(T+K-1)*(cn+32), 30), B, T+K-1, cn+32), g.FromFloats(make([]float32, cn+32), cn+32))
		conv := g.Conv1dDepthwise(g.Slice(wide, 2, 0, cn), g.FromFloats(rnd(cn*K, 34), cn, K, 1))
		y, s := g.GatedDeltaConvScan(conv, g.FromFloats(lg, B, T, Hv), g.FromFloats(bb, B, T, Hv), g.FromFloats(st, B, Hv, D, D), Hk, Hv, D)
		return [][]float32{g.Floats(conv), g.Floats(y), g.Floats(s)}
	}
	for _, bt := range [][2]int{{1, 1}, {1, 5}, {2, 3}} {
		with, without := run(false, bt[0], bt[1]), run(true, bt[0], bt[1])
		for i, name := range []string{"conv", "y", "state"} {
			diffOK(t, fmt.Sprintf("%s B=%d T=%d", name, bt[0], bt[1]), 0, without[i], with[i])
		}
	}

	gu := g.Add(g.FromFloats(rnd(3*2*24, 40), 3, 2*24), g.FromFloats(make([]float32, 2*24), 2*24))
	fused := g.SwiGLU(gu)
	parts := g.Mul(g.SiLU(g.Slice(gu, 1, 0, 24)), g.Slice(gu, 1, 24, 48))
	diffOK(t, "SwiGLU", 1e-6, g.Floats(fused), g.Floats(parts))
}
