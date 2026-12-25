//go:build ggml

package ggml

import (
	"math"
	"testing"
)

// THE POOLED MEAN IS THE MEAN, TO ROUNDING.
//
// With MEMDOORLLM_GGML_MEAN_POOL=1 the mean over the axis before the last,
// of 2, 4 or 8 values, is an average pooling of windows along it, not a
// transposed copy and a reduce of its rows. The pooling adds the values in
// the axis' order, each scaled by 1/n first, which is exact for a power of
// two. The reduce adds them in another order on both backends (a
// vectorized sum on the CPU; on CUDA the order was not isolated), so the
// two agree to rounding, not to the bit: -0.9523505 against -0.9523506 on
// an M-series CPU and -0.95235044 on an RTX 5090. Either is one order,
// alone and in a batch: Qwen4's replies together stay the replies alone
// with it (qwen4's ggml tests). 3 and 5 values keep the reduce.
func TestThePooledMeanIsTheMeanToRounding(t *testing.T) {
	b := New()
	defer b.Close()
	for _, shape := range [][]int{{1, 3, 4, 2048}, {1, 5, 8, 2048}, {1, 3, 4, 96}, {2, 2, 7}, {1, 2, 3, 32}, {4, 5, 17}} {
		n := 1
		for _, d := range shape {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = float32(math.Sin(float64(i)*0.7313)) * float32(1+i%13)
		}
		axis := len(shape) - 2
		t.Setenv("MEMDOORLLM_GGML_MEAN_POOL", "0")
		want := b.Floats(b.Mean(b.FromFloats(vals, shape...), axis))
		t.Setenv("MEMDOORLLM_GGML_MEAN_POOL", "1")
		got := b.Floats(b.Mean(b.FromFloats(vals, shape...), axis))
		if len(got) != len(want) {
			t.Fatalf("%v: %d values, want %d", shape, len(got), len(want))
		}
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); d > 1e-6*math.Max(1, math.Abs(float64(want[i]))) {
				t.Fatalf("%v: value %d is %g, the reduce's %g", shape, i, got[i], want[i])
			}
		}
	}
}

// A POOLED MEAN OF MORE VALUES THAN AN F32 COUNTS IS WHOLE. ggml works a
// pooling's width out in f32: 23,990,043, the scores of the last 861 tokens
// of a 111,453 token prompt, came back as another number, and ggml's assert
// ended the server.
func TestAPooledMeanWiderThanAnF32Counts(t *testing.T) {
	b := New()
	defer b.Close()
	t.Setenv("MEMDOORLLM_GGML_MEAN_POOL", "1")
	for _, w := range []int{1<<24 + 1, 861 * 27863} {
		vals := make([]float32, 2*w)
		for i := range vals {
			vals[i] = float32(i % 4099)
		}
		m := b.Mean(b.FromFloats(vals, 2, w), 0)
		if s := m.Shape(); len(s) != 1 || s[0] != w {
			t.Fatalf("the mean of 2 rows of %d has shape %v", w, s)
		}
		for i, v := range b.Floats(m) {
			if want := (vals[i] + vals[w+i]) / 2; v != want {
				t.Fatalf("width %d, value %d: %v, want %v", w, i, v, want)
			}
		}
	}
}
