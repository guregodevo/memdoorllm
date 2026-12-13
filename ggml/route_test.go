//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"testing"
)

// AN MOE ROUTER'S CHOICE AND WEIGHTS IN TWO KERNELS ARE THE SEVEN'S.
//
// MEMDOORLLM_GGML_ROUTE=1 (scripts/ggml-patches/route.py), on a GPU: 13 rows
// of 128 logits and a bias, k 8. The indices are those of TopK over
// sigmoid(logits) + bias, in its order; the weights are RouteWeights' to
// 1e-6 (the sum's order may differ). With the flag off Route gives nil and
// the model keeps the seven.
func TestAnMoERoutersChoiceAndWeightsInTwoKernelsAreTheSevens(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.routePatched() {
		t.Skip("route.py is a CUDA patch")
	}
	const rows, cols, k, scale = 13, 128, 8, 2.5
	r := rand.New(rand.NewSource(7))
	x, bias := make([]float32, rows*cols), make([]float32, cols)
	for i := range x {
		x[i] = float32(r.NormFloat64() * 3)
	}
	for i := range bias {
		bias[i] = float32(r.NormFloat64() * 0.1)
	}
	logits, tb := b.FromFloats(x, 1, rows, cols), b.FromFloats(bias, cols)

	t.Setenv("MEMDOORLLM_GGML_ROUTE", "0")
	if idx, w := b.Route(logits, tb, k, scale); idx != nil || w != nil {
		t.Fatal("Route with the flag off gave tensors")
	}
	t.Setenv("MEMDOORLLM_GGML_TOPK_WARP", "1")
	scores := b.Sigmoid(logits)
	wantIdx := b.TopK(b.Add(scores, tb), k)
	wantW := b.Floats(b.RouteWeights(scores, wantIdx, scale))
	want := b.Ints(wantIdx)

	t.Setenv("MEMDOORLLM_GGML_ROUTE", "1")
	idx, w := b.Route(logits, tb, k, scale)
	if idx == nil || w == nil {
		t.Fatal("Route gave nil on a patched ggml")
	}
	got, gotW := b.Ints(idx), b.Floats(w)
	if len(got) != rows*k || len(gotW) != rows*k {
		t.Fatalf("%d indices and %d weights, want %d", len(got), len(gotW), rows*k)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("index %d: %d, want %d", i, got[i], want[i])
		}
		if d := math.Abs(float64(gotW[i] - wantW[i])); d > 1e-6*scale {
			t.Fatalf("weight %d: %g, want %g", i, gotW[i], wantW[i])
		}
	}
	for row := 0; row < rows; row++ {
		var sum float64
		for j := 0; j < k; j++ {
			sum += float64(gotW[row*k+j])
		}
		if math.Abs(sum-scale) > 1e-4 {
			t.Fatalf("row %d: weights sum to %g, want %g", row, sum, scale)
		}
	}
}

// AN MOE ROUTER'S CHOICE AND WEIGHTS IN ONE KERNEL ARE THE TWO KERNELS'.
//
// MEMDOORLLM_GGML_ROUTE_ONE=1 (route.py's mode 7), on a GPU: 40 rows of
// 128 logits, k 8. The indices and the weights are those of the two
// kernels bit for bit: the lanes that chose add the sigmoids in the order
// the weights kernel adds them.
func TestAnMoERoutersChoiceAndWeightsInOneKernelAreTheTwoKernels(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.routeOnePatched() {
		t.Skip("route.py's mode 7 is a CUDA patch")
	}
	const rows, cols, k, scale = 40, 128, 8, 2.5
	r := rand.New(rand.NewSource(9))
	x, bias := make([]float32, rows*cols), make([]float32, cols)
	for i := range x {
		x[i] = float32(r.NormFloat64() * 3)
	}
	for i := range bias {
		bias[i] = float32(r.NormFloat64() * 0.1)
	}
	logits, tb := b.FromFloats(x, 1, rows, cols), b.FromFloats(bias, cols)
	t.Setenv("MEMDOORLLM_GGML_ROUTE", "1")

	t.Setenv("MEMDOORLLM_GGML_ROUTE_ONE", "0")
	wi, ww := b.Route(logits, tb, k, scale)
	want, wantW := b.Ints(wi), b.Floats(ww)

	t.Setenv("MEMDOORLLM_GGML_ROUTE_ONE", "1")
	gi, gw := b.Route(logits, tb, k, scale)
	got, gotW := b.Ints(gi), b.Floats(gw)
	if len(got) != rows*k || len(gotW) != rows*k {
		t.Fatalf("%d indices and %d weights, want %d", len(got), len(gotW), rows*k)
	}
	for i := range got {
		if got[i] != want[i] || math.Float32bits(gotW[i]) != math.Float32bits(wantW[i]) {
			t.Fatalf("choice %d: %d %g, want %d %g", i, got[i], gotW[i], want[i], wantW[i])
		}
	}
}
