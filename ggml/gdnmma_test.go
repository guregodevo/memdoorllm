//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE CHUNKED GATED DELTA NET GIVES WHAT THE KERNEL GAVE (MEMDOORLLM_GGML_GDN_MMA=1).
//
// The 27B's shape, 16 key heads and 48 value heads of 128, and q and k with
// one head for each value head (as the prompt op writes them): the scan over
// prompts of 64, 100 and 300 tokens, one conversation and two, its outputs
// and new states within 1e-3 of the largest value of the kernel's: the
// chunked kernel multiplies in bf16, each value a high and a low term. A
// prompt of 63 tokens stays with the kernel, the same bits. Skipped where
// ggml has no patch.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run Chunked -v
func TestTheChunkedGatedDeltaNetGivesWhatTheKernelGave(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.GDNMMA() {
		t.Skip("no gdn-mma patch in this ggml")
	}
	const Hv, D = 48, 128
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
	scan := func(mma bool, Hk, B, T int) [][]float32 {
		defer SetGDNMMA(SetGDNMMA(mma))
		lg, bb := rnd(B*T*Hv, 71), rnd(B*T*Hv, 72)
		for i := range lg {
			lg[i] = float32(math.Exp(-0.1 * math.Abs(float64(lg[i]))))
			bb[i] = 0.5 + 0.5*float32(math.Abs(float64(bb[i])))
		}
		st := rnd(B*Hv*D*D, 75)
		for i := range st {
			st[i] *= 0.1
		}
		y, s := b.GatedDeltaScan(b.FromFloats(unit(B*T*Hk*D, 73), B, T, Hk, D), b.FromFloats(unit(B*T*Hk*D, 74), B, T, Hk, D),
			b.FromFloats(rnd(B*T*Hv*D, 76), B, T, Hv, D), b.FromFloats(lg, B, T, Hv), b.FromFloats(bb, B, T, Hv),
			b.FromFloats(st, B, Hv, D, D))
		return [][]float32{b.Floats(y), b.Floats(s)}
	}
	for _, hk := range []int{16, Hv} {
		for _, bt := range [][2]int{{1, 63}, {1, 64}, {1, 100}, {1, 300}, {2, 100}} {
			B, T := bt[0], bt[1]
			off, on := scan(false, hk, B, T), scan(true, hk, B, T)
			for i, name := range []string{"y", "state"} {
				what := fmt.Sprintf("Hk=%d B=%d T=%d %s", hk, B, T, name)
				worst, largest := 0.0, 0.0
				for j := range off[i] {
					worst = math.Max(worst, math.Abs(float64(on[i][j]-off[i][j])))
					largest = math.Max(largest, math.Abs(float64(off[i][j])))
				}
				t.Logf("%s: within %.3g of %.3g", what, worst, largest)
				switch {
				case T < gdnMMAMinTokens && worst != 0:
					t.Errorf("%s: a prompt under %d tokens changed (%.3g)", what, gdnMMAMinTokens, worst)
				case T >= gdnMMAMinTokens && worst == 0:
					t.Errorf("%s: the same bits: the chunked kernel did not run", what)
				case worst > 1e-3*math.Max(1, largest):
					t.Errorf("%s: %.3g off (largest %.3g)", what, worst, largest)
				}
			}
		}
	}
}
