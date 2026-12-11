//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A RECORDED STEP WITH A UID OF ITS OWN COMPUTES WHAT IT COMPUTED WITHOUT.
//
// ggml-cuda runs a graph computed again as a CUDA graph, and before each
// launch copied and compared every node with the capture's: 0.45 ms of each
// decode step of Inkling 2 Mini (8,960 nodes at one row), 7% of the step
// (RTX 5090, finding 231). A graph with a uid skips the comparison
// (scripts/ggml-patches/graph-uid.py gives a recorded step's graph one). The
// step reads a carried state, replaces it and rotates a vector at its
// position, eight times with new inputs each: past the two computes ggml-cuda
// takes before it captures, and the launches after. Every run's bits are the
// run's without the uid.
func TestARecordedStepWithAUIDOfItsOwnComputesWhatItComputedWithout(t *testing.T) {
	replayOnCPU, replayTest = true, true
	defer func() { replayOnCPU, replayTest = false, false }()
	const N, H, D, runs = 16, 2, 8, 8
	arm := func(uid bool) (outs [][]float32, states [][]float32, marked bool) {
		if uid {
			t.Setenv("MEMDOORLLM_GGML_GRAPH_UID", "1")
		} else {
			t.Setenv("MEMDOORLLM_GGML_GRAPH_UID", "0")
		}
		g := New()
		defer g.Close()
		st0 := g.FromFloats(rnd(N, 41), 1, N)
		g.Floats(st0)
		moved := g.BeginStep(5, []engine.Tensor{st0})
		if moved == nil {
			t.Fatal("no recording")
		}
		xl := as(g.FromFloats(rnd(N, 42), 1, N))
		ql := as(g.FromFloats(rnd(H*D, 43), 1, H, 1, D))
		next := g.Add(g.ScalarMul(moved[0], 0.5), xl)
		rot := g.Reshape(g.RoPE(ql, D, false, 10000, 1, 5), 1, H*D)
		st, got := g.EndStep(g.FromInt32([]int32{0}, 1), g.Concat(next, rot, 1), []engine.Tensor{next})
		if st == nil {
			t.Fatal("the step was not recorded")
		}
		defer st.Close()
		marked = st.(*step).uid
		if want := uid && !g.cpu && graphUIDPatched(); marked != want {
			t.Fatalf("uid asked %v on cpu %v: the step's graph marked %v, want %v", uid, g.cpu, marked, want)
		}
		for run := 0; run < runs; run++ {
			if run > 0 {
				setFloat32(xl, rnd(N, int64(50+run)))
				setFloat32(ql, rnd(H*D, int64(60+run)))
				got = st.Run(0, 5+run)
			}
			outs = append(outs, append([]float32(nil), got...))
			states = append(states, g.Floats(moved[0]))
		}
		return outs, states, marked
	}
	plain, plainStates, _ := arm(false)
	with, withStates, marked := arm(true)
	for run := range plain {
		for i := range plain[run] {
			if math.Float32bits(plain[run][i]) != math.Float32bits(with[run][i]) {
				t.Fatalf("run %d, value %d: %g with a uid, %g without", run, i, with[run][i], plain[run][i])
			}
		}
		for i := range plainStates[run] {
			if math.Float32bits(plainStates[run][i]) != math.Float32bits(withStates[run][i]) {
				t.Fatalf("run %d, carried state %d: %g with a uid, %g without", run, i, withStates[run][i], plainStates[run][i])
			}
		}
	}
	if !marked {
		t.Log("this backend's ggml gives a graph no uid (the CPU, or no graph-uid patch): both arms compared every node")
	}
}
