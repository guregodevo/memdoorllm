//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE NORM IN THE GATES' TAIL IS THE NORM AFTER IT, TO THE BIT.
//
// scripts/ggml-patches/tail-norm.py, on a GPU: GateMixRowsNorm against
// GateMixRows then RMSNorm, for one token and five, one gate and three, h
// one a gate or one shared, a weight shared by the gates or one a gate, and
// a row of 2304 values, Inkling 2 Mini's, besides a short one.
//
// To the bit on the RTX 5090 it was written on (finding 333). On an RTX
// 3090 (sm_86) about one row in three of 2304 values with three gates is
// scaled one ulp apart, as finding 333's first build was where nvcc
// contracted the scale's division and add: rms_norm_f32's code for that
// architecture rounds it otherwise (#512). There the values are held to
// 1e-6 of themselves, a few ulps.
func TestTheNormInTheGatesTailIsTheNormAfterIt(t *testing.T) {
	ulps := 0.0
	g := New()
	defer g.Close()
	if !g.gateTailPatched() || !g.tailNormPatched() {
		t.Skip("tail-norm.py is a CUDA patch")
	}
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
	t.Setenv("MEMDOORLLM_GGML_GATE_TAIL", "1")
	const rank, eps = 8, 1e-6
	if a := jitSyms(); a == nil || a.arch < 120 {
		ulps = 1e-6 // not the RTX 5090's sm_120 it was written on
	}
	for _, D := range []int{64, 2304} {
		weight := func(seed int64, shape ...int) engine.Tensor {
			w := g.FromFloats(rnd(numel(shape), seed), shape...)
			g.Pin(w)
			return w
		}
		var downs, forgets, admits []engine.Tensor
		for i := 0; i < 3; i++ {
			downs = append(downs, weight(int64(10+i), 2*D, rank))
			forgets = append(forgets, weight(int64(20+i), rank, D))
			admits = append(admits, weight(int64(30+i), rank, D))
		}
		for _, L := range []int{1, 5} {
			for _, n := range []int{1, 3} {
				for _, shared := range []bool{false, true} {
					for _, perGate := range []bool{false, true} {
						t.Run(fmt.Sprintf("D=%d L=%d n=%d shared=%v perGate=%v", D, L, n, shared, perGate), func(t *testing.T) {
							hShape := []int{1, L, n, D}
							if shared {
								hShape = []int{1, L, D}
							}
							h := g.FromFloats(rnd(numel(hShape), 41), hShape...)
							msgs := g.Slice(g.FromFloats(rnd(L*4*D, 43), 1, L, 4, D), 2, 0, n)
							w := weight(51, D)
							if perGate {
								w = weight(53, n, D)
							}
							one := g.GateMixRowsNorm(h, msgs, downs[:n], forgets[:n], admits[:n], eps, w, 1e-5)
							if one == nil {
								t.Fatal("no fused norm")
							}
							two := g.RMSNorm(g.GateMixRows(h, msgs, downs[:n], forgets[:n], admits[:n], eps), w, 1e-5)
							a, b := g.Floats(one), g.Floats(two)
							worst, at := 0.0, -1
							for i := range a {
								if d := math.Abs(float64(a[i] - b[i])); d > worst && d > ulps*math.Abs(float64(b[i])) || math.IsNaN(d) {
									worst, at = d, i
								}
							}
							if at >= 0 {
								t.Fatalf("%d of %d values differ, worst at %d: %.9g against %.9g", unequal(a, b), len(a), at, a[at], b[at])
							}
						})
					}
				}
			}
		}
	}
}

func unequal(a, b []float32) int {
	n := 0
	for i := range a {
		if a[i] != b[i] {
			n++
		}
	}
	return n
}
