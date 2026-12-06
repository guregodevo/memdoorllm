//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE PROMPT OP IS THE CONV, SILU, GATES AND SCAN OF THE SEPARATE OPS.
//
// One key head, two value heads of 128, a prompt of 37 tokens in rows of the
// fused projection's width (the conv's input, a gate, the decay's and the
// write's inputs), a stored tail and a state: GatedDeltaPrompt's y and new
// state against GatedDeltaConvScan over [tail ++ input] convolved with SiLU
// and the gates made by the separate ops, within 1e-4 of the largest value;
// the new tail the last 3 inputs, bit for bit. Skipped where ggml has no
// patch.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ThePromptOp -v
func TestThePromptOpIsTheConvSiLUGatesAndScanOfTheSeparateOps(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.GDNPrompts() {
		t.Skip("no gdn-prompt patch in this ggml")
	}
	defer SetGDNPrompt(SetGDNPrompt(true))
	const Hk, Hv, D, S = 1, 2, 128, 37
	C := (2*Hk + Hv) * D
	offA := C + 64
	offB := offA + Hv
	inner := offB + Hv + 4 // a multiple of 4: the kernel reads 4 floats at a time
	whole := b.FromFloats(rnd(S*inner, 81), 1, S, inner)
	tailV := rnd(3*C, 82)
	tail := b.FromFloats(tailV, 1, 3, C)
	w := b.FromFloats(rnd(C*4, 83), C, 4, 1)
	dtBias := b.FromFloats(rnd(Hv, 84), Hv)
	negA := b.FromFloats([]float32{-0.7, -1.3}, Hv)
	stateV := rnd(Hv*D*D, 85)
	for i := range stateV {
		stateV[i] *= 0.1
	}
	nt := b.Zeros(engine.F32, 1, 3, C)
	y, st, ok := b.GatedDeltaPrompt(whole, tail, nt, w, offA, offB, dtBias, negA, b.FromFloats(stateV, 1, Hv, D, D), Hk, Hv, D)
	if !ok {
		t.Fatal("GatedDeltaPrompt refused")
	}
	gotY, gotSt, gotTail := b.Floats(y), b.Floats(st), b.Floats(nt)

	xs := b.Floats(whole)
	in := make([]float32, 0, (3+S)*C)
	in = append(in, tailV...)
	for r := 0; r < S; r++ {
		in = append(in, xs[r*inner:r*inner+C]...)
	}
	conv := b.SiLU(b.Conv1dDepthwise(b.FromFloats(in, 1, 3+S, C), w)) // [1, S, C]
	aRows, bRows := make([]float32, S*Hv), make([]float32, S*Hv)
	for r := 0; r < S; r++ {
		copy(aRows[r*Hv:], xs[r*inner+offA:r*inner+offA+Hv])
		copy(bRows[r*Hv:], xs[r*inner+offB:r*inner+offB+Hv])
	}
	beta := b.Sigmoid(b.FromFloats(bRows, 1, S, Hv))
	logG := b.Mul(b.Softplus(b.Add(b.FromFloats(aRows, 1, S, Hv), dtBias)), negA)
	wantY, wantSt := b.GatedDeltaConvScan(conv, logG, beta, b.FromFloats(stateV, 1, Hv, D, D), Hk, Hv, D)
	wy, ws := b.Floats(wantY), b.Floats(wantSt)

	for i := 0; i < 3*C; i++ {
		want := xs[(S-3+i/C)*inner+i%C]
		if math.Float32bits(gotTail[i]) != math.Float32bits(want) {
			t.Fatalf("new tail %d (row %d, channel %d): %v, want the input %v", i, i/C, i%C, gotTail[i], want)
		}
	}
	cmp := func(name string, got, want []float32) {
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		worst, largest := 0.0, 0.0
		for i := range want {
			largest = math.Max(largest, math.Abs(float64(want[i])))
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: within %.3g of %.3g", name, worst, largest)
		if worst > 1e-4*math.Max(1, largest) {
			t.Errorf("%s: a value %.3g off (largest %.3g)", name, worst, largest)
		}
	}
	cmp("y", gotY, wy)
	cmp("state", gotSt, ws)
}
