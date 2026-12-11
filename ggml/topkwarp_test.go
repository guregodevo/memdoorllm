//go:build ggml

package ggml

import (
	"fmt"
	"math/rand"
	"sort"
	"testing"
)

// A SHORT ROW'S K LARGEST BY ONE WARP ARE THE ARGSORT'S FIRST K, IN ITS ORDER.
//
// MEMDOORLLM_GGML_TOPK_WARP=1 (scripts/ggml-patches/topk-warp.py), on a GPU:
// rows of 128 (an MoE router's scores) and 1,000 values, k 8 and 32, the
// largest first, ties to the lowest index. Values drawn from 64 levels make
// ties. The CPU keeps the argsort.
func TestAShortRowsKLargestByOneWarpAreTheArgsortsFirstK(t *testing.T) {
	b := New()
	defer b.Close()
	if b.cpu {
		t.Skip("the warp's top k is a CUDA patch")
	}
	t.Setenv("MEMDOORLLM_GGML_TOPK_WARP", "1")
	for _, cols := range []int{128, 1000} {
		for _, k := range []int{8, 32} {
			for _, ties := range []bool{false, true} {
				t.Run(fmt.Sprintf("cols=%d k=%d ties=%v", cols, k, ties), func(t *testing.T) {
					const rows = 13
					r := rand.New(rand.NewSource(int64(cols + k)))
					x := make([]float32, rows*cols)
					for i := range x {
						x[i] = float32(r.NormFloat64())
						if ties {
							x[i] = float32(r.Intn(64)) / 8
						}
					}
					got := b.Ints(b.TopK(b.FromFloats(x, 1, rows, cols), k))
					for row := 0; row < rows; row++ {
						xr := x[row*cols : (row+1)*cols]
						ord := make([]int, cols)
						for i := range ord {
							ord[i] = i
						}
						sort.SliceStable(ord, func(i, j int) bool { return xr[ord[i]] > xr[ord[j]] })
						for i := 0; i < k; i++ {
							if int(got[row*k+i]) != ord[i] {
								t.Fatalf("row %d, place %d: %d (%g), want %d (%g)", row, i, got[row*k+i], xr[got[row*k+i]], ord[i], xr[ord[i]])
							}
						}
					}
				})
			}
		}
	}
}
