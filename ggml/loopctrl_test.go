//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// ONE GATE IN LLAMA.CPP'S NODES IS THE GATE MIX, WITHIN ROUNDING.
//
// MEMDOORLLM_GGML_LOOP_CTRL=1 builds one token's gate as llama.cpp does
// (ggml-cuda computes it as loop_ctrl_down and loop_ctrl_up): h minus
// tanh(forget) h plus tanh(admit) m, where the mix adds tanh(-forget) h.
func TestOneGateInLlamaCppsNodesIsTheGateMix(t *testing.T) {
	const D, rank = 256, 64
	g := New()
	defer g.Close()
	tol := 1e-5
	if !g.cpu {
		tol = 1e-2 // the mix's own products go to cuBLAS, TF32
	}
	weight := func(seed int64, shape ...int) engine.Tensor {
		w := g.FromFloats(rnd(shape[0]*shape[1], seed), shape...)
		g.Pin(w)
		return w
	}
	down, forget, admit := weight(10, 2*D, rank), weight(20, rank, D), weight(30, rank, D)
	h, m := g.FromFloats(rnd(D, 41), 1, 1, D), g.FromFloats(rnd(D, 43), 1, 1, D)
	mix := func(llama string) []float32 {
		t.Setenv("MEMDOORLLM_GGML_LOOP_CTRL", llama)
		out := g.GateMix(h, m, down, forget, admit, 1e-6)
		if out == nil {
			t.Fatal("no gate mix")
		}
		if s := out.Shape(); len(s) != 3 || s[2] != D {
			t.Fatalf("shape %v", s)
		}
		return g.Floats(out)
	}
	want, got := mix("0"), mix("1")
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); d > tol*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("element %d: llama.cpp's nodes %g, the mix %g", i, got[i], want[i])
		}
	}
}
