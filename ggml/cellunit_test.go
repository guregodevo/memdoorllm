//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// The cell kernel's unit mode (cell-attn.py) is the clips and the query
// scale as their own kernels before it: the queries and relative queries
// cut from one projection's output, as Inkling 2's joined projection gives
// them, their L2 clips, a factor a row on a full layer, then the cell
// kernel. The unit mode sums each head's squares in l2_norm's order, so
// the two are equal to the bit.
func TestTheCellKernelTakesTheClipsAsTheirOwnKernels(t *testing.T) {
	const H, G, D, dr, R, n = 24, 8, 128, 4, 8, 300
	g := New()
	defer g.Close()
	if !g.cellUnitPatched() {
		t.Skip("the library has no cell-attn unit mode")
	}
	t.Setenv("MEMDOORLLM_GGML_CELL_ATTN", "1")
	t.Setenv("MEMDOORLLM_GGML_CELL_ATTN_BIAS", "1")
	t.Setenv("MEMDOORLLM_GGML_SLICE_VIEWS", "1")
	const qClip, relClip, scale = 4, 2, 0.088
	for _, B := range []int{1, 12} {
		for _, full := range []bool{false, true} {
			t.Run(fmt.Sprintf("B=%d full=%v", B, full), func(t *testing.T) {
				cells := 2 * (B*n/2 + 32)
				half := func(seed int64) engine.Tensor {
					return g.Cast(g.FromFloats(rnd(G*cells/2*D, seed), 1, G, cells/2, D), engine.F16)
				}
				kc, vc := g.Concat(half(71), half(73), 2), g.Concat(half(72), half(74), 2)
				g.Eval(kc, vc)
				pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
				g.Pin(pj) // a weight: the kernel's projection is made of it once (relProjTSink)
				idx := make([]int32, n)
				hidden := make([]float32, B*n)
				at := make([]int32, B*n)
				for i := range idx {
					idx[i] = int32(min(i, R))
					for j := 0; j < B; j++ {
						at[j*n+i] = int32((j*n + i*7919) % cells)
						if i >= n-j%5 {
							hidden[j*n+i] = float32(math.Inf(-1))
							at[j*n+i] = -1
						}
					}
				}
				ti, th, tc := g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), g.FromInt32(at, B, n)
				sk := g.FromFloats(rnd(B*H, 551), B, 1, H)
				var tau engine.Tensor
				if full {
					tf := make([]float32, B)
					for j := range tf {
						tf[j] = 1 + 0.1*float32(j)
					}
					tau = g.FromFloats(tf, 1, B, 1, 1)
				}
				W := H*D + H*dr + H
				read := func(unit string) []float32 {
					t.Setenv("MEMDOORLLM_GGML_CELL_UNIT", unit)
					joined := g.ScalarMul(g.FromFloats(rnd(B*W, 331), 1, B, W), 3)
					qRaw := g.Reshape(g.SliceView(joined, 2, 0, H*D), 1, B, H, D)
					relRaw := g.Reshape(g.SliceView(joined, 2, H*D, H*D+H*dr), 1, B, H, dr)
					sinks := g.Reshape(sk, B, 1, H)
					if unit == "1" {
						out := g.RelAttendCellsUnit(qRaw, kc, vc, relRaw, pj, sinks, ti, th, tc, tau, scale, relClip, qClip, relClip)
						if out == nil {
							t.Fatal("no unit node")
						}
						return g.Floats(out)
					}
					q, rel := g.L2Unit(qRaw, qClip), g.L2Unit(relRaw, relClip)
					if tau != nil {
						q, rel = g.Mul(q, tau), g.Mul(rel, tau)
					}
					q = g.Transpose(g.Reshape(q, B, 1, H, D), 0, 2, 1, 3)
					rel = g.Reshape(rel, B, 1, H, dr)
					return g.Floats(g.RelAttendCells(q, kc, vc, rel, pj, sinks, ti, th, tc, scale, relClip))
				}
				want, got := read("0"), read("1")
				diff := 0
				for i := range want {
					if want[i] != got[i] {
						diff++
					}
				}
				_, largest := maxAbs(want)
				t.Logf("%d of %d values differ, largest value %g", diff, len(want), largest)
				if diff != 0 || largest == 0 {
					t.Errorf("unit mode differs from the clips as kernels in %d values", diff)
				}
			})
		}
	}
}
