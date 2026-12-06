//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE TILED GATED DELTA NET GIVES WHAT THE KERNEL GAVE (MEMDOORLLM_GGML_GDN_TILES=1).
//
// Heads of 128, as the 27B's: the scan from q, k and v, and from the conv's
// output with and without MEMDOORLLM_GGML_FEWER_COPIES, over prompts shorter and
// longer than a tile of 32 tokens, one conversation and two. The outputs and
// the new states are the same bits for layouts 1-5, within 1e-4 of the
// largest value for 6 and 7, which sum in another order. q and k are unit
// rows, as the model's are. Where ggml has no patch (the CPU) both
// runs take the same kernel and this holds trivially.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run Tiled -v
func TestTheTiledGatedDeltaNetGivesWhatTheKernelGave(t *testing.T) {
	b := New()
	defer b.Close()
	const Hk, Hv, D, K = 2, 4, 128, 4
	gates := func(n int, seed int64) ([]float32, []float32) {
		lg, bb := rnd(n, seed), rnd(n, seed+1)
		for i := range lg {
			lg[i] = -0.1 * float32(math.Abs(float64(lg[i])))
			bb[i] = 0.5 + 0.5*float32(math.Abs(float64(bb[i])))
		}
		return lg, bb
	}
	// unit rows, as the model's q and k are: unnormalized keys make the
	// recurrence grow without bound and the comparison meaningless.
	unit := func(n int, seed int64) []float32 {
		x := rnd(n, seed)
		for r := 0; r < n; r += D {
			var ss float64
			for _, v := range x[r : r+D] {
				ss += float64(v) * float64(v)
			}
			for i := r; i < r+D; i++ {
				x[i] = float32(float64(x[i]) / math.Sqrt(ss))
			}
		}
		return x
	}
	scan := func(tiles int, B, T int) [][]float32 {
		was := gdnTiles
		gdnTiles = tiles
		defer func() { gdnTiles = was }()
		lg, bb := gates(B*T*Hv, 51)
		g := make([]float32, len(lg))
		for i := range lg {
			g[i] = float32(math.Exp(float64(lg[i])))
		}
		y, s := b.GatedDeltaScan(b.FromFloats(unit(B*T*Hk*D, 52), B, T, Hk, D), b.FromFloats(unit(B*T*Hk*D, 53), B, T, Hk, D),
			b.FromFloats(rnd(B*T*Hv*D, 54), B, T, Hv, D), b.FromFloats(g, B, T, Hv), b.FromFloats(bb, B, T, Hv),
			b.FromFloats(rnd(B*Hv*D*D, 55), B, Hv, D, D))
		return [][]float32{b.Floats(y), b.Floats(s)}
	}
	convScan := func(tiles int, fewer bool, B, T int) [][]float32 {
		wasT, wasF := gdnTiles, fewerCopies
		gdnTiles, fewerCopies = tiles, fewer
		defer func() { gdnTiles, fewerCopies = wasT, wasF }()
		cn := 2*Hk*D + Hv*D
		lg, bb := gates(B*T*Hv, 61)
		conv := b.Conv1dDepthwise(b.FromFloats(rnd(B*(T+K-1)*cn, 62), B, T+K-1, cn), b.FromFloats(rnd(cn*K, 63), cn, K, 1))
		y, s := b.GatedDeltaConvScan(conv, b.FromFloats(lg, B, T, Hv), b.FromFloats(bb, B, T, Hv), b.FromFloats(rnd(B*Hv*D*D, 64), B, Hv, D, D), Hk, Hv, D)
		return [][]float32{b.Floats(y), b.Floats(s)}
	}
	for _, bt := range [][2]int{{1, 1}, {1, 5}, {1, 32}, {1, 70}, {2, 33}} {
		B, T := bt[0], bt[1]
		off := scan(0, B, T)
		for layout := 1; layout <= 7; layout++ {
			on := scan(layout, B, T)
			for i, name := range []string{"y", "state"} {
				if layout <= 5 {
					diffOK(t, fmt.Sprintf("scan %s B=%d T=%d layout %d", name, B, T, layout), 0, on[i], off[i])
				} else {
					relOK(t, fmt.Sprintf("scan %s B=%d T=%d layout %d", name, B, T, layout), 1e-4, on[i], off[i])
				}
			}
		}
		for _, fewer := range []bool{false, true} {
			off := convScan(0, fewer, B, T)
			for _, layout := range []int{1, 6, 7} {
				on := convScan(layout, fewer, B, T)
				for i, name := range []string{"y", "state"} {
					what := fmt.Sprintf("conv scan %s B=%d T=%d fewer copies %v layout %d", name, B, T, fewer, layout)
					if layout == 1 {
						diffOK(t, what, 0, on[i], off[i])
					} else {
						relOK(t, what, 1e-4, on[i], off[i])
					}
				}
			}
		}
	}
}
