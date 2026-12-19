//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// MXFP4 experts as ggml's MXFP4 give the numbers MLX's packing holds: the
// same products as the stack decoded to f16 (MEMDOORLLM_GGML_DENSE_EXPERTS=1),
// to the 8-bit rounding of the input the 4-bit matmul makes.
func TestMXFP4ExpertsAreTheirDecodedNumbers(t *testing.T) {
	const E, out, in = 4, 64, 128
	run := func(dense string) []float32 {
		t.Setenv("MEMDOORLLM_GGML_DENSE_EXPERTS", dense)
		b := New()
		defer b.Close()
		scales := make([]byte, E*out*in/32)
		for i := range scales {
			scales[i] = byte(124 + i%6) // 2^-3 .. 2^2
		}
		x := b.FromFloats(rnd(3*in, 5), 1, 3, 1, 1, in)
		ids := b.FromInt32([]int32{0, 3, 1, 2, 3, 0}, 1, 3, 2)
		w := b.FromRaw(engine.U32, rndPackedU32(E*out*in/8, 6), E, out, in/8)
		s := b.FromRaw(engine.U8, scales, E, out, in/32)
		return b.Floats(b.GatherModeMatmul(x, w, s, ids, 32, 4, "mxfp4"))
	}
	native, dense := run("0"), run("1")
	worst, scale := 0.0, 0.0
	for i := range dense {
		worst = math.Max(worst, math.Abs(float64(native[i]-dense[i])))
		scale = math.Max(scale, math.Abs(float64(dense[i])))
	}
	if worst > 0.02*scale || scale == 0 {
		t.Errorf("MXFP4 against its f16 decode: %.4g apart, outputs up to %.4g", worst, scale)
	}
}

// Sinks add a logit a query head to its softmax (gpt-oss), in the scores'
// layout of one head a slice and in the GQA rows' (a key head's query heads
// as the rows of one query), the same.
func TestSinksAreALogitAHead(t *testing.T) {
	const H, Hk, D, T = 4, 2, 8, 5
	b := New()
	defer b.Close()
	q := rnd(H*D, 1)
	k := rnd(Hk*T*D, 2)
	v := rnd(Hk*T*D, 3)
	sinks := []float32{0.5, -1, 2, 0}
	scale := float32(1 / math.Sqrt(D))
	// By hand: head h reads key head h/(H/Hk).
	want := make([]float32, H*D)
	for h := 0; h < H; h++ {
		g := h / (H / Hk)
		s := make([]float64, T)
		m := float64(sinks[h])
		for t := 0; t < T; t++ {
			for d := 0; d < D; d++ {
				s[t] += float64(q[h*D+d] * k[(g*T+t)*D+d])
			}
			s[t] *= float64(scale)
			m = math.Max(m, s[t])
		}
		sum := math.Exp(float64(sinks[h]) - m)
		for t := range s {
			s[t] = math.Exp(s[t] - m)
			sum += s[t]
		}
		for d := 0; d < D; d++ {
			acc := 0.0
			for t := 0; t < T; t++ {
				acc += s[t] / sum * float64(v[(g*T+t)*D+d])
			}
			want[h*D+d] = float32(acc)
		}
	}
	for _, rows := range []bool{false, true} {
		old := gqaRows
		gqaRows = rows
		b.SetSinks(b.FromFloats(sinks, H))
		out := b.SDPA(b.FromFloats(q, 1, H, 1, D), b.FromFloats(k, 1, Hk, T, D), b.FromFloats(v, 1, Hk, T, D), scale, false)
		b.SetSinks(nil)
		got := b.Floats(out)
		gqaRows = old
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-5 {
				t.Fatalf("GQA rows %v: element %d is %v, by hand %v", rows, i, got[i], want[i])
			}
		}
	}
}

// The clamped SwiGLU (gpt-oss's) is min(g, l), u within ±l,
// (u + 1)·g·σ(1.702·g).
func TestClampedSwiGLU(t *testing.T) {
	b := New()
	defer b.Close()
	g := []float32{-9, -1, 0, 0.5, 3, 8}
	u := []float32{9, -9, 1, -0.5, 2, -3}
	const l, alpha = 7, 1.702
	got := b.Floats(b.SwiGLUClamped(b.FromFloats(g, 6), b.FromFloats(u, 6), alpha, l))
	for i := range g {
		x := math.Min(float64(g[i]), l)
		y := math.Max(math.Min(float64(u[i]), l), -l)
		want := (y + 1) * x / (1 + math.Exp(-alpha*x))
		if math.Abs(float64(got[i])-want) > 1e-5*math.Max(1, math.Abs(want)) {
			t.Errorf("g %v, u %v: %v, by hand %v", g[i], u[i], got[i], want)
		}
	}
}
