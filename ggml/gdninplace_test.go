//go:build ggml

package ggml

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// recordedScan records a batched step of the gated delta net over a carried
// stack of B states and runs it twice more, as a decode step does. It
// returns each run's outputs and the stack after it.
func recordedScan(t *testing.T, inPlace bool) (ys, states [][]float32, wrote bool) {
	t.Helper()
	was := gdnInPlaceWanted
	gdnInPlaceWanted = inPlace
	t.Cleanup(func() { gdnInPlaceWanted = was })
	g := New()
	t.Cleanup(g.Close)
	if g.cpu {
		t.Skip("the in-place gated delta net is ggml-cuda's (scripts/ggml-patches/gdn-inplace.py)")
	}
	const B, H, D = 3, 4, 128
	stack := g.Add(g.FromFloats(rnd(B*H*D*D, 81), B, H, D, D), g.FromFloats(make([]float32, B*H*D*D), B, H, D, D))
	g.Pin(stack)
	g.Floats(stack)
	moved := g.BeginBatchStep([]int{5, 7, 9}, []engine.Tensor{stack})
	if moved == nil {
		t.Fatal("no recording")
	}
	in := func(seed int64, shape ...int) *tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		return as(g.FromFloats(rnd(n, seed), shape...))
	}
	q, k, v := in(82, B, 1, H, D), in(83, B, 1, H, D), in(84, B, 1, H, D)
	lg, beta := in(85, B, 1, H), in(86, B, 1, H)
	gate := g.ScalarMul(g.Exp(lg), -0.1)
	y, st := g.GatedDeltaScan(q, k, v, g.Exp(gate), g.Sigmoid(beta), moved[0])
	wrote = st == moved[0]
	step, out := g.EndBatchStep(g.FromInt32([]int32{0, 0, 0}, B), g.Reshape(y, 1, B*H*D), []engine.Tensor{st})
	if step == nil {
		t.Fatal("the step was not recorded")
	}
	defer step.Close()
	ys = append(ys, out)
	states = append(states, g.Floats(moved[0]))
	for run := 1; run < 3; run++ {
		setFloat32(q, rnd(B*H*D, int64(90+run)))
		ys = append(ys, step.RunRows([]int32{0, 0, 0}, []int{5 + run, 7 + run, 9 + run}))
		states = append(states, g.Floats(moved[0]))
	}
	return ys, states, wrote
}

// A RECORDED STEP'S GATED DELTA NET WRITES ITS STATE IN PLACE, on a GPU.
//
// With MEMDOORLLM_GGML_GDN_INPLACE=1 and ggml-cuda patched (gdn-inplace.py), the
// step's new states go into the carried stack instead of beside the outputs
// and copied back: the outputs and the stack after each run are the bits of
// the copied way.
func TestARecordedStepsGatedDeltaNetWritesItsStateInPlace(t *testing.T) {
	wantY, wantS, _ := recordedScan(t, false)
	gotY, gotS, wrote := recordedScan(t, true)
	if !wrote {
		t.Fatal("the step copied its state; want it written in place (is ggml-cuda patched?)")
	}
	for run := range wantY {
		diffOK(t, "outputs, run "+string(rune('0'+run)), 0, gotY[run], wantY[run])
		diffOK(t, "the carried stack after run "+string(rune('0'+run)), 0, gotS[run], wantS[run])
	}
}
