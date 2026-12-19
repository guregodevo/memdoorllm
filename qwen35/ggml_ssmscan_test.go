//go:build ggml

package qwen35

import (
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// Mamba-2's scan as ggml's one op gives what the scan one token at a time
// in plain ops gives (SSMSteps): its outputs and its new states, for a
// prompt of one conversation and a decode step of several, one group and
// two. ggml-cuda adds in another order: 1e-4 there.
//
//	go test -tags ggml ./qwen35 -run TheSSMScan -v
func TestTheSSMScanAsOneOpIsTheScanStepByStep(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	rng := rand.New(rand.NewSource(7))
	fill := func(scale float64, shape ...int) engine.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * scale)
		}
		return b.FromFloats(v, shape...)
	}
	for _, c := range []struct{ B, T, H, P, G, N int }{
		{1, 7, 4, 8, 1, 64},
		{3, 1, 4, 8, 1, 128},
		{2, 5, 4, 8, 2, 128},
	} {
		x := fill(1, c.B, c.T, c.H, c.P)
		dt := fill(1, c.B, c.T, c.H)
		negA := b.ScalarMul(b.Exp(fill(0.5, c.H)), -1)
		bs, cs := fill(0.3, c.B, c.T, c.G, c.N), fill(0.3, c.B, c.T, c.G, c.N)
		state := fill(0.5, c.B, c.H, c.P, c.N)
		y, ns, ok := b.SSMScan(x, dt, negA, bs, cs, state)
		if !ok {
			t.Fatalf("%+v: the op refused", c)
		}
		y2, ns2 := SSMSteps(b, x, dt, negA, bs, cs, state)
		for _, p := range [][2]engine.Tensor{{y, y2}, {ns, ns2}} {
			got, want := b.Floats(p[0]), b.Floats(p[1])
			if len(got) != len(want) {
				t.Fatalf("%+v: %d values, %d", c, len(got), len(want))
			}
			worst, scale := 0.0, 0.0
			for i := range got {
				worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
				scale = math.Max(scale, math.Abs(float64(want[i])))
			}
			t.Logf("%+v: largest difference %.2g of values up to %.2g", c, worst, scale)
			if worst > 1e-4*math.Max(1, scale) {
				t.Errorf("%+v: the op is %.2g from the steps", c, worst)
			}
		}
	}
}
