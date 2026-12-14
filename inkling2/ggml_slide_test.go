//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// A CONVOLUTION'S TAIL TAKEN FROM ITS INPUT IS THE WINDOW'S.
//
// slideInput keeps, for the next forward, the tail slide keeps of the
// whole window (the K-1 inputs before the prompt joined to its first own
// tokens): with the inputs before or none, a prompt longer and shorter
// than the tail, own all of it or fewer, the forward kept whole or not.
func TestGGMLAConvolutionsTailTakenFromItsInputIsTheWindows(t *testing.T) {
	const C, K = 16, 4
	b := ggml.New()
	defer b.Close()
	rnd := func(n, seed int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32((i*7+seed*13)%23) - 11
		}
		return v
	}
	for _, L := range []int{2, 9} {
		for _, own := range []int{L, L - 1} {
			for _, withTail := range []bool{false, true} {
				for _, whole := range []bool{false, true} {
					t.Run(fmt.Sprintf("L=%d own=%d tail=%v whole=%v", L, own, withTail, whole), func(t *testing.T) {
						x := b.FromFloats(rnd(L*C, 3), 1, L, C)
						var tail engine.Tensor
						before := zeros(b, 1, K-1, C)
						if withTail {
							tail = b.FromFloats(rnd((K-1)*C, 5), 1, K-1, C)
							before = tail
						}
						span := func() *visitSpan { return &visitSpan{n: L, light: !whole} }
						want := &VisitCache{last: span()}
						want.slide(b, 0, b.Slice(b.Concat(before, x, 1), 1, 0, K-1+own), K)
						got := &VisitCache{last: span()}
						got.slideInput(b, 0, x, tail, own, K)
						w, g := b.Floats(want.Conv[0]), b.Floats(got.Conv[0])
						if fmt.Sprint(w) != fmt.Sprint(g) {
							t.Fatalf("tail kept %v, want %v", g, w)
						}
						if whole && got.last.windows[0] == nil {
							t.Fatal("a forward kept whole lost its window")
						}
					})
				}
			}
		}
	}
}
