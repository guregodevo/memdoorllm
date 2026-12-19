//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// The JIT matvec over MLX's layout gives the CPU's f32 matmul (the same
// weights dequantized) to f32 rounding, at every variant: ggml's Q4_1
// kernel, which rounds the rows to 8 bits, is the bound it must stay under.
func TestTheJITMatvecIsTheMatmulsValues(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	c := cpu.New()
	const gs, bits = 64, 4
	for _, sh := range []struct{ in, out int }{{4096, 1024}, {14336, 512}, {576, 192}} {
		P, G := sh.in*bits/32, sh.in/gs
		raw := rndPackedU32(sh.out*P, 71)
		sc, bi := rnd(sh.out*G, 72), rnd(sh.out*G, 73)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		// ggml's Q4_1 repack frees the packed words it read: its own copy.
		gW, gQ, cW := g.FromRaw(engine.U32, raw, sh.out, P), g.FromRaw(engine.U32, raw, sh.out, P), c.FromRaw(engine.U32, raw, sh.out, P)
		gS, gB := g.Cast(g.FromFloats(sc, sh.out, G), engine.F16), g.Cast(g.FromFloats(bi, sh.out, G), engine.F16)
		cS, cB := c.FromFloats(f16Round(sc), sh.out, G), c.FromFloats(f16Round(bi), sh.out, G)
		for _, M := range []int{1, 3, 8} {
			x := rnd(M*sh.in, 74)
			want := c.Floats(c.QuantMatmul(c.FromFloats(x, 1, M, sh.in), cW, cS, cB, true, gs, bits))
			off := func(got []float32) float64 {
				worst, scale := 0.0, 0.0
				for i := range want {
					scale = max(scale, math.Abs(float64(want[i])))
					worst = max(worst, math.Abs(float64(got[i]-want[i])))
				}
				return worst / scale
			}
			base := off(g.Floats(g.QuantMatmul(g.FromFloats(x, 1, M, sh.in), gQ, gS, gB, true, gs, bits)))
			worst := 0.0
			for _, v := range jitGEMVVariants {
				if sh.out%v.Rows != 0 {
					continue
				}
				y, err := g.JITGEMV(g.FromFloats(x, 1, M, sh.in), gW, gS, gB, v)
				if err != nil {
					t.Fatal(err)
				}
				e := off(g.Floats(y))
				worst = max(worst, e)
				if e > max(base, 1e-5) {
					t.Errorf("in=%d out=%d M=%d %v: JIT %.2g off the CPU, ggml %.2g", sh.in, sh.out, M, v, e, base)
				}
			}
			t.Logf("in=%d out=%d M=%d: JIT at most %.2g off the CPU, ggml's Q4_1 %.2g", sh.in, sh.out, M, worst, base)
		}
	}
}

// gemvBenchShapes are a step's weights, (out, in), from config.json: the
// projections as the engine fuses them (q, k and v one weight; gate and up
// one), and the head.
var gemvBenchShapes = map[string][]struct {
	name    string
	out, in int
}{
	"mistral-7b":  {{"qkv", 6144, 4096}, {"o", 4096, 4096}, {"gate+up", 28672, 4096}, {"down", 4096, 14336}, {"head", 32768, 4096}},
	"qwen3.5-9b":  {{"gate+up", 24576, 4096}, {"down", 4096, 12288}, {"delta qkv", 8192, 4096}, {"z / out", 4096, 4096}},
	"qwen3.8-27b": {{"gate+up", 34816, 5120}, {"down", 5120, 17408}, {"delta qkv", 10240, 5120}, {"out", 5120, 6144}},
}

// TestJITMatvecBench times ggml's Q4_1 kernel and every JIT matvec
// variant on each model's weights (synthetic, MLX 4-bit, groups of 64),
// on the device between two clocks after a pass over 256 MB (cold L2), at
// 1, 2, 4 and 8 rows, and the bandwidth each reaches on the bytes it
// reads. GEMV_BENCH=1 runs it; GEMV_BENCH_MODEL=a,b keeps those models.
func TestJITMatvecBench(t *testing.T) {
	if os.Getenv("GEMV_BENCH") != "1" {
		t.Skip("GEMV_BENCH=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	const gs, bits, calls = 64, 4, 40
	evict := g.FromFloats(make([]float32, jitEvictBytes/4), jitEvictBytes/4)
	g.Eval(evict)
	timeIt := func(f func(x engine.Tensor) engine.Tensor, xs []engine.Tensor) float64 {
		best := math.MaxFloat64
		for round := 0; round < 3; round++ {
			ys := make([]engine.Tensor, calls)
			c0, c1 := make([]engine.Tensor, calls), make([]engine.Tensor, calls)
			for i := range ys {
				c0[i] = g.JITClock(g.JITEvict(evict))
				ys[i] = f(xs[i])
				c1[i] = g.JITClock(ys[i])
			}
			g.Eval(ys...)
			var d uint64
			for i := range ys {
				d += g.ClockNS(c1[i]) - g.ClockNS(c0[i])
			}
			runtime.KeepAlive(ys)
			if round > 0 {
				best = min(best, float64(d)/1e3/calls)
			}
		}
		return best
	}
	keep := os.Getenv("GEMV_BENCH_MODEL")
	var sum strings.Builder
	for _, model := range []string{"mistral-7b", "qwen3.5-9b", "qwen3.8-27b"} {
		if keep != "" && !strings.Contains(keep, model) {
			continue
		}
		for _, sh := range gemvBenchShapes[model] {
			P, G := sh.in*bits/32, sh.in/gs
			sc, bi := rnd(sh.out*G, 2), rnd(sh.out*G, 3)
			for i := range sc {
				sc[i] *= 0.02
				bi[i] *= 0.1
			}
			raw := rndPackedU32(sh.out*P, 1)
			// ggml's Q4_1 repack frees the packed words it read: its own copy.
			w, wq := g.FromRaw(engine.U32, raw, sh.out, P), g.FromRaw(engine.U32, raw, sh.out, P)
			s := g.Cast(g.FromFloats(sc, sh.out, G), engine.F16)
			b := g.Cast(g.FromFloats(bi, sh.out, G), engine.F16)
			mlxBytes := float64(sh.out) * float64(sh.in) * 4.5 / 8
			q41Bytes := float64(sh.out) * float64(sh.in) * 5 / 8
			fmt.Fprintf(&sum, "%-11s %-8s %5dx%-5d", model, sh.name, sh.out, sh.in)
			for _, M := range []int{1, 2, 4, 8} {
				xs := make([]engine.Tensor, calls)
				for i := range xs {
					xs[i] = g.FromFloats(rnd(M*sh.in, int64(100+i)), 1, M, sh.in)
				}
				g.Eval()
				base := timeIt(func(x engine.Tensor) engine.Tensor {
					return g.denseBase(x, wq, s, b, gs, bits, true)
				}, xs)
				bestUS, bestV := math.MaxFloat64, jitGEMVVariant{}
				for _, v := range jitGEMVVariants {
					if sh.out%v.Rows != 0 {
						continue
					}
					us := timeIt(func(x engine.Tensor) engine.Tensor {
						y, err := g.JITGEMV(x, w, s, b, v)
						if err != nil {
							t.Fatal(err)
						}
						return y
					}, xs)
					if us < bestUS {
						bestUS, bestV = us, v
					}
				}
				fmt.Fprintf(&sum, " | %d: ggml %5.1f (%4.0f GB/s) jit %5.1f (%4.0f GB/s) %4.2fx %v", M, base, q41Bytes/base/1e3, bestUS, mlxBytes/bestUS/1e3, base/bestUS, bestV)
			}
			sum.WriteString("\n")
		}
	}
	t.Logf("us a call, device clock, cold L2:\n%s", sum.String())
}
