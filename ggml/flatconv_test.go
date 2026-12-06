//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE FLAT CONVOLUTION OPERATIONS GIVE THE BITS OF THE ONES THEY REPLACE.
//
// MEMDOORLLM_GGML_FLATCONV=1: B rows' windows [B, C, K] shifted with the
// channels innermost are the concat's to the bit, on every backend. Their K taps summed
// by warpSum are ggml_sum_rows' to the bit on a GPU, which adds a row's
// elements in warpSum's order; on the CPU backend, whose row sum adds in
// double precision, within float rounding.
func TestTheFlatConvolutionGivesTheBitsOfTheConcatAndTheRowSum(t *testing.T) {
	const B, C = 5, 256
	for _, K := range []int{2, 3, 4, 5, 8} {
		t.Run(fmt.Sprintf("K=%d", K), func(t *testing.T) {
			g := New()
			defer g.Close()
			win := rnd(B*C*K, int64(7+K))
			for i := range win {
				win[i] *= float32(math.Pow(10, float64(i%7-3))) // magnitudes 1e-3 to 1e3
			}
			x := rnd(B*C, int64(17+K))
			shift := func(flat string) []float32 {
				t.Setenv("MEMDOORLLM_GGML_FLATCONV", flat)
				return g.Floats(g.ShiftIn(g.FromFloats(win, B, C, K), g.FromFloats(x, 1, B, C)))
			}
			old, flat := shift(""), shift("1")
			for i := range old {
				if math.Float32bits(old[i]) != math.Float32bits(flat[i]) {
					t.Fatalf("shifted window element %d: concat %g, flat %g", i, old[i], flat[i])
				}
			}
			rows, warp := g.Floats(g.sumRows(g.FromFloats(win, B, C, K), false)), g.Floats(g.sumRows(g.FromFloats(win, B, C, K), true))
			for i := range rows {
				if g.cpu {
					var mag float64 // float rounding is relative to the terms
					for k := 0; k < K; k++ {
						mag += math.Abs(float64(win[i*K+k]))
					}
					if d := math.Abs(float64(rows[i] - warp[i])); d > 1e-6*mag {
						t.Fatalf("row %d: row sum %g, warp sum %g", i, rows[i], warp[i])
					}
				} else if math.Float32bits(rows[i]) != math.Float32bits(warp[i]) {
					t.Fatalf("row %d: row sum %g, warp sum %g, not the same bits", i, rows[i], warp[i])
				}
			}
		})
	}
}
