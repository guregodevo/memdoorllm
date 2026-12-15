//go:build ggml

package ggml

import (
	"math"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// A STEP'S ATTENTION OVER CELLS BY ONE KERNEL A KEY HEAD IS FLASH
// ATTENTION'S (scripts/ggml-patches/cell-attn.py): B rows over n cells of a
// shared store in no order, 24 query heads on 8 key heads of 128 (Inkling
// 2's), each row hiding its last few slots, the relative bias indexed by a
// slot's bin and the sinks. The kernel reads a key head's cells once for
// its 3 query heads and sums in f32; the vector flash kernel sums the
// values in f16 and parts from an f64 sum by 2.5e-4 at a largest value of
// 0.1 (the kernel by 2e-8, CELLATTN_REF=1), so the two part by up to 5e-3
// of the largest value. Both bias modes are read: the table, and each
// slot's bias from the projection. With CELLATTN_TIME=1 it times them.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ByOneKernelAKeyHead -v
func TestAStepsAttentionOverCellsByOneKernelAKeyHeadIsFlashAttentions(t *testing.T) {
	for _, B := range []int{4, 12, 40} {
		t.Run(strconv.Itoa(B), func(t *testing.T) { cellAttnAgainstFlash(t, B, 600) })
	}
}

func cellAttnAgainstFlash(t *testing.T, B, n int) {
	const H, G, D, dr, R = 24, 8, 128, 4, 8
	g := New()
	defer g.Close()
	if !g.cellAttnPatched() {
		t.Skip("the library has no cell-attn patch")
	}
	cells := 2 * (B*n/2 + 32)
	// Two halves joined, as a store of cells is: a bare cast keeps no node
	// the read takes as its store.
	half := func(seed int64) engine.Tensor {
		return g.Cast(g.FromFloats(rnd(G*cells/2*D, seed), 1, G, cells/2, D), engine.F16)
	}
	kc, vc := g.Concat(half(71), half(73), 2), g.Concat(half(72), half(74), 2)
	g.Eval(kc, vc)
	pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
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
	q := g.FromFloats(rnd(B*H*D, 331), B, H, 1, D)
	rl, sk := g.FromFloats(rnd(B*H*dr, 441), B, 1, H, dr), g.FromFloats(rnd(B*H, 551), B, 1, H)
	if os.Getenv("CELLATTN_REF") == "1" {
		rl, sk = g.FromFloats(make([]float32, B*H*dr), B, 1, H, dr), g.FromFloats(make([]float32, B*H), B, 1, H)
	}
	ti, th, tc := g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), g.FromInt32(at, B, n)
	g.Eval(q, rl, sk)
	read := func(on string) []float32 {
		t.Setenv("MEMDOORLLM_GGML_CELL_ATTN", on)
		return g.Floats(g.RelAttendCells(q, kc, vc, rl, pj, sk, ti, th, tc, 0.088, 1))
	}
	want := read("0")
	t.Setenv("MEMDOORLLM_GGML_CELL_ATTN_BIAS", "0")
	table := read("1")
	t.Setenv("MEMDOORLLM_GGML_CELL_ATTN_BIAS", "1")
	got := read("1")
	_, tw := maxAbs(subF(want, table))
	t.Logf("B %d: the bias table's mode parts from flash attention by %g", B, tw)
	if tw > 5e-3*maxAbsOf(want) {
		t.Errorf("the bias table's mode parts from flash attention by %g", tw)
	}
	if os.Getenv("CELLATTN_REF") == "1" {
		// With no bias and no sinks: the f64 softmax of each row's visible
		// slots and a logit of 0, against both kernels.
		qf, kf, vf := g.Floats(q), g.Floats(g.Cast(kc, engine.F32)), g.Floats(g.Cast(vc, engine.F32))
		ref := make([]float64, len(want))
		for j := 0; j < B; j++ {
			for h := 0; h < H; h++ {
				kh := h / (H / G)
				m, ls := 0.0, []float64{}
				for i := 0; i < n; i++ {
					if hidden[j*n+i] != 0 {
						ls = append(ls, math.Inf(-1))
						continue
					}
					c, d := int(at[j*n+i]), 0.0
					for x := 0; x < D; x++ {
						d += float64(qf[(j*H+h)*D+x]) * float64(kf[(kh*cells+c)*D+x])
					}
					ls = append(ls, d*0.088)
					m = math.Max(m, d*0.088)
				}
				sum := math.Exp(-m)
				for i, l := range ls {
					if math.IsInf(l, -1) {
						continue
					}
					p := math.Exp(l - m)
					sum += p
					c := int(at[j*n+i])
					for x := 0; x < D; x++ {
						ref[(j*H+h)*D+x] += p * float64(vf[(kh*cells+c)*D+x])
					}
				}
				for x := 0; x < D; x++ {
					ref[(j*H+h)*D+x] /= sum
				}
			}
		}
		for name, o := range map[string][]float32{"flash": want, "cell-attn": got} {
			worst := 0.0
			for i := range o {
				worst = math.Max(worst, math.Abs(float64(o[i])-ref[i]))
			}
			t.Logf("B %d %s against f64: largest difference %g", B, name, worst)
		}
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(want[i]-got[i])))
	}
	_, largest := maxAbs(want)
	t.Logf("B %d n %d: largest difference %g, largest value %g", B, n, worst, largest)
	if largest == 0 || worst > 5e-3*float64(largest) || math.IsNaN(worst) {
		t.Errorf("the kernel parts from flash attention by %g (largest value %g)", worst, largest)
	}
	if os.Getenv("CELLATTN_TIME") == "1" {
		for _, on := range []string{"0", "1", "0", "1"} {
			t.Setenv("MEMDOORLLM_GGML_CELL_ATTN", on)
			best := math.Inf(1)
			for r := 0; r < 5; r++ {
				ys := make([]engine.Tensor, 100)
				start := time.Now()
				for i := range ys {
					ys[i] = g.RelAttendCells(g.ScalarMul(q, float32(r+2)), kc, vc, rl, pj, sk, ti, th, tc, 0.088, 1)
				}
				g.Eval(ys...)
				g.Floats(ys[len(ys)-1])
				best = math.Min(best, float64(time.Since(start).Microseconds())/float64(len(ys)))
				runtime.KeepAlive(ys)
			}
			t.Logf("B %d CELL_ATTN=%s: %.1f us a read (100 in one graph)", B, on, best)
		}
	}
}

func subF(a, b []float32) []float32 {
	d := make([]float32, len(a))
	for i := range a {
		d[i] = a[i] - b[i]
	}
	return d
}

func maxAbsOf(v []float32) float64 {
	_, m := maxAbs(v)
	return m
}
