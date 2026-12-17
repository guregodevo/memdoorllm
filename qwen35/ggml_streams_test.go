//go:build ggml

package qwen35

import (
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// Gemma 3n's streams (streams.go) compute what transformers' Gemma3n does,
// written here as plain loops over small random tensors: the streams opened
// from the embedding, a layer's prediction and correction, its per-layer
// input, the streams closed, and the MLP's sparse gate. Run it on CUDA and
// with MEMDOORLLM_GGML_DEVICE=cpu.
func TestStreamsComputeGemma3nsMixing(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	const T, n, H, W = 3, 4, 8, 4
	r := rand.New(rand.NewSource(7))
	rnd := func(k int, s float64) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return v
	}
	dense := func(w []float32, out, in int) *qwen.QuantLinear {
		return &qwen.QuantLinear{Weight: b.FromFloats(w, out, in)}
	}
	matVec := func(w []float32, out, in int, x []float32) []float32 { // w [out, in]
		y := make([]float32, out)
		for o := range y {
			for i := 0; i < in; i++ {
				y[o] += w[o*in+i] * x[i]
			}
		}
		return y
	}
	const eps = 1e-6
	rmsNorm := func(x, w []float32) []float32 {
		var s float64
		for _, v := range x {
			s += float64(v) * float64(v)
		}
		k := float32(1 / math.Sqrt(s/float64(len(x))+eps))
		y := make([]float32, len(x))
		for i, v := range x {
			y[i] = v * k
			if w != nil {
				y[i] *= w[i]
			}
		}
		return y
	}
	rmsOf := func(x []float32) float32 {
		var s float64
		for _, v := range x {
			s += float64(v) * float64(v)
		}
		return float32(math.Sqrt(s / float64(len(x))))
	}
	gelu := func(x float32) float32 {
		v := float64(x)
		return float32(0.5 * v * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v))))
	}
	check := func(what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		worst := 0.0
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i]))/(1+math.Abs(float64(want[i]))))
		}
		if worst > tol {
			t.Errorf("%s: off by %.2g (tolerance %.0g)", what, worst, tol)
		}
		t.Logf("%s: off by %.2g", what, worst)
	}

	// Open: the first stream the embedding, the others its projections at its RMS.
	h := rnd(T*H, 1)
	projW := [][]float32{rnd(H*H, 0.5), rnd(H*H, 0.5), rnd(H*H, 0.5)}
	unW := [][]float32{rnd(H*H, 0.5), rnd(H*H, 0.5), rnd(H*H, 0.5)}
	s := &streamsOf{n: n, hidden: H}
	for i := range projW {
		s.proj = append(s.proj, dense(projW[i], H, H))
		s.unembed = append(s.unembed, dense(unW[i], H, H))
	}
	mask := []float32{0, 1, 1, 1}
	s.others = b.FromFloats(mask, 1, n, 1)
	st := s.open(b, b.FromFloats(h, 1, T, H), T)
	want := make([]float32, T*n*H) // [T, n, H]
	for tt := 0; tt < T; tt++ {
		x := h[tt*H : (tt+1)*H]
		copy(want[(tt*n)*H:], x)
		for i := range projW {
			u := matVec(projW[i], H, H, x)
			k := rmsOf(x) / rmsOf(u)
			for j := range u {
				want[(tt*n+i+1)*H+j] = u[j] * k
			}
		}
	}
	check("open", b.Floats(st), want, 1e-4)
	streams := want

	// A layer's prediction.
	a := &altUp{n: n, hidden: H}
	routerW, normW := rnd(n*H, 1), rnd(H, 0.3)
	predW, corrW := rnd(n*n*n, 0.5), rnd(n*n, 0.5)
	a.router, a.routerNorm = dense(routerW, n, H), &qwen.RMSNorm{Weight: b.FromFloats(normW, H), Eps: eps}
	a.pred, a.corr = b.FromFloats(predW, 1, n*n, n), b.FromFloats(corrW, 1, n, n)
	modalities := func(x []float32) []float32 {
		y := rmsNorm(x, normW)
		for i := range y {
			y[i] /= H
		}
		m := matVec(routerW, n, H, y)
		for i := range m {
			m[i] = float32(math.Tanh(float64(m[i])))
		}
		return m
	}
	pred := a.predict(b, b.FromFloats(streams, T, n, H), T)
	wantPred := make([]float32, T*n*H)
	for tt := 0; tt < T; tt++ {
		X := func(k int) []float32 { return streams[(tt*n+k)*H : (tt*n+k+1)*H] }
		c := matVec(predW, n*n, n, modalities(X(0)))
		for a := 0; a < n; a++ {
			for j := 0; j < H; j++ {
				v := X(a)[j]
				for k := 0; k < n; k++ {
					v += c[a*n+k] * X(k)[j]
				}
				wantPred[(tt*n+a)*H+j] = v
			}
		}
	}
	check("predict", b.Floats(pred), wantPred, 1e-4)

	// Its correction by the layer's output.
	out := rnd(T*H, 1)
	corr := a.correct(b, b.FromFloats(wantPred, T, n, H), b.FromFloats(out, 1, T, H), T)
	wantCorr := make([]float32, T*n*H)
	for tt := 0; tt < T; tt++ {
		o := out[tt*H : (tt+1)*H]
		w := matVec(corrW, n, n, modalities(o))
		for a := 0; a < n; a++ {
			for j := 0; j < H; j++ {
				p := wantPred[(tt*n+a)*H+j]
				wantCorr[(tt*n+a)*H+j] = p + (o[j]-wantPred[(tt*n)*H+j])*(w[a]+1)
			}
		}
	}
	check("correct", b.Floats(corr), wantCorr, 1e-4)

	// The per-layer input added to the streams but the first.
	scale, gateW, pW, pNorm, in := rnd(H, 1), rnd(W*H, 0.5), rnd(H*W, 0.5), rnd(H, 0.3), rnd(T*W, 1)
	a.outScale = b.FromFloats(scale, H)
	g := &perLayerGate{gate: dense(gateW, W, H), proj: dense(pW, H, W), norm: &qwen.RMSNorm{Weight: b.FromFloats(pNorm, H), Eps: eps}}
	added := g.add(b, a, s, b.FromFloats(wantCorr, T, n, H), b.FromFloats(in, 1, T, W), T)
	wantAdd := append([]float32(nil), wantCorr...)
	for tt := 0; tt < T; tt++ {
		x := make([]float32, H)
		for j := range x {
			x[j] = wantCorr[(tt*n)*H+j] * scale[j]
		}
		gv := matVec(gateW, W, H, x)
		for j := range gv {
			gv[j] = gelu(gv[j]) * in[tt*W+j]
		}
		p := rmsNorm(matVec(pW, H, W, gv), pNorm)
		for a := 1; a < n; a++ {
			for j := 0; j < H; j++ {
				wantAdd[(tt*n+a)*H+j] += p[j]
			}
		}
	}
	check("per-layer input", b.Floats(added), wantAdd, 2e-3) // ggml's CPU GELU reads a table of halves

	// On one stream (Gemma 4's E2B, E4B): the gate reads the layer's output
	// and adds to it.
	out1 := rnd(T*H, 1)
	wantOne := append([]float32(nil), out1...)
	for tt := 0; tt < T; tt++ {
		gv := matVec(gateW, W, H, out1[tt*H:(tt+1)*H])
		for j := range gv {
			gv[j] = gelu(gv[j]) * in[tt*W+j]
		}
		for j, v := range rmsNorm(matVec(pW, H, W, gv), pNorm) {
			wantOne[tt*H+j] += v
		}
	}
	check("per-layer input, one stream", b.Floats(g.addOne(b, b.FromFloats(out1, 1, T, H), b.FromFloats(in, 1, T, W))), wantOne, 2e-3)

	// Closed: the mean of the first and the others' projections at its RMS.
	closed := s.close(b, b.FromFloats(wantAdd, T, n, H), T)
	wantClose := make([]float32, T*H)
	for tt := 0; tt < T; tt++ {
		x0 := wantAdd[(tt*n)*H : (tt*n+1)*H]
		sum := append([]float32(nil), x0...)
		for i := range unW {
			u := matVec(unW[i], H, H, wantAdd[(tt*n+i+1)*H:(tt*n+i+2)*H])
			k := rmsOf(x0) / rmsOf(u)
			for j := range u {
				sum[j] += u[j] * k
			}
		}
		for j := range sum {
			wantClose[tt*H+j] = sum[j] / n
		}
	}
	check("close", b.Floats(closed), wantClose, 1e-4)

	// The sparse gate at 95%: max(0, g − mean − 1.6449·std) a row.
	const rows, width = 3, 64
	gv := rnd(rows*width, 1)
	k := float32(math.Sqrt2 * math.Erfinv(2*0.95-1))
	got := b.Floats((&qwen.MLP{SparseStd: k}).Sparse(b, b.FromFloats(gv, 1, rows, width)))
	wantSparse := make([]float32, rows*width)
	for i := 0; i < rows; i++ {
		row := gv[i*width : (i+1)*width]
		var mean, v float64
		for _, x := range row {
			mean += float64(x)
		}
		mean /= width
		for _, x := range row {
			v += (float64(x) - mean) * (float64(x) - mean)
		}
		cut := mean + float64(k)*math.Sqrt(v/width)
		for j, x := range row {
			wantSparse[i*width+j] = float32(max(0, float64(x)-cut))
		}
	}
	check("sparse gate", got, wantSparse, 1e-5)
}
