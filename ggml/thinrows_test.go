//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// A THIN WEIGHT TIMES A FEW COLUMNS AS BATCHES OF ONE IS THE PRODUCT.
//
// MEMDOORLLM_GGML_THIN_ROWS=1 gives a weight of few rows (the router, a
// gate's down) times 4 to 16 columns its columns as batches of one column.
// The vector kernel adds in f32; past 3 columns ggml-cuda's mul_mat_f
// rounds the f32 products as TF32 (0.3% here). Both are held to the
// product in float64: the thin path to f32 rounding.
func TestAThinWeightTimesAFewColumnsAsBatchesOfOneIsTheProduct(t *testing.T) {
	const K, R = 256, 128
	g := New()
	defer g.Close()
	wv := rnd(K*R, 5)
	w := g.FromFloats(wv, K, R)
	g.Pin(w)
	for _, L := range []int{3, 4, 8, 12, 16} {
		t.Run(fmt.Sprintf("L=%d", L), func(t *testing.T) {
			xv := rnd(L*K, int64(9+L))
			x := g.FromFloats(xv, 1, L, K)
			mul := func(thin string) []float32 {
				t.Setenv("MEMDOORLLM_GGML_THIN_ROWS", thin)
				return g.Floats(g.MatMul(x, w))
			}
			old, got := mul("0"), mul("1")
			if len(got) != L*R {
				t.Fatalf("%d values, want %d", len(got), L*R)
			}
			for i := range got {
				var want, mag float64
				for k := 0; k < K; k++ {
					p := float64(xv[i/R*K+k]) * float64(wv[k*R+i%R])
					want += p
					mag += math.Abs(p)
				}
				if d := math.Abs(float64(got[i]) - want); d > 1e-6*mag {
					t.Fatalf("row %d column %d: thin %g, product %g", i/R, i%R, got[i], want)
				}
				if d := math.Abs(float64(old[i]) - want); d > 1e-2*mag {
					t.Fatalf("row %d column %d: as it was %g, product %g", i/R, i%R, old[i], want)
				}
			}
		})
	}
}
