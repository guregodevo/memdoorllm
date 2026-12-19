//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// The dense JIT matmul (the expert kernel with DENSE) at a delta net's and
// an MLP's shapes, 1 to 40 tokens, every PT, with and without the spread:
// as close to the CPU's f32 matmul as ggml's kernel is (which rounds the
// inputs to 8 bits).
func TestTheJITDenseKernelIsTheMatmulsValues(t *testing.T) {
	// No plan: one tuned and saved for these shapes (a model's, on this
	// card) keeps ggml where it is faster, and the variants forced here
	// would not run.
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	// The variants are forced, none tuned: no site's variants compiled on
	// workers, which would write in the cache after the test.
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	c := cpu.New()
	const gs, bits = 64, 4
	for _, sh := range []struct{ in, out int }{{2048, 8192}, {4096, 2048}, {2048, 512}} {
		P, G := sh.in*bits/32, sh.in/gs
		raw := rndPackedU32(sh.out*P, 61)
		sc, bi := rnd(sh.out*G, 62), rnd(sh.out*G, 63)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		gW, cW := g.FromRaw(engine.U32, raw, sh.out, P), c.FromRaw(engine.U32, raw, sh.out, P)
		gS, gB := g.Cast(g.FromFloats(sc, sh.out, G), engine.F16), g.Cast(g.FromFloats(bi, sh.out, G), engine.F16)
		cS, cB := c.FromFloats(f16Round(sc), sh.out, G), c.FromFloats(f16Round(bi), sh.out, G)
		for _, M := range []int{1, 5, 40} {
			t.Run(fmt.Sprintf("in=%d out=%d M=%d", sh.in, sh.out, M), func(t *testing.T) {
				x := rnd(M*sh.in, 64)
				want := c.Floats(c.QuantMatmul(c.FromFloats(x, 1, M, sh.in), cW, cS, cB, true, gs, bits))
				run := func(on string) []float32 {
					t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", on)
					return g.Floats(g.QuantMatmul(g.FromFloats(x, 1, M, sh.in), gW, gS, gB, true, gs, bits))
				}
				off := func(got []float32) float64 {
					worst, scale := 0.0, 0.0
					for i := range want {
						scale = max(scale, math.Abs(float64(want[i])))
						worst = max(worst, math.Abs(float64(got[i]-want[i])))
					}
					return worst / scale
				}
				base := off(run("0"))
				for _, sp := range []string{"0", "1"} {
					for _, pt := range []string{"1", "2", "4", "8"} {
						t.Setenv("MEMDOORLLM_GGML_JIT_MOE_PT", pt)
						t.Setenv("MEMDOORLLM_GGML_JIT_MOE_SPREAD", sp)
						if _, ok := jitMoEPick(M, 1, 1, sh.in, sh.out, false); !ok {
							continue
						}
						before := jitDenseNodes.Load()
						jit := off(run("1"))
						if jitDenseNodes.Load() == before {
							t.Fatalf("PT=%s spread=%s: the JIT kernel did not run", pt, sp)
						}
						if jit > max(base, 1e-5) {
							t.Errorf("PT=%s spread=%s: JIT %.2g off the CPU, ggml %.2g", pt, sp, jit, base)
						}
					}
				}
				t.Logf("ggml %.2g off the CPU", base)
			})
		}
	}
}

// jitBenchShapes are the weights a step of each model reads, (out, in),
// from its config.json; E > 1 is an expert stack (K experts a token).
var jitBenchShapes = map[string][]struct {
	name        string
	out, in, E  int
	K           int
	inputPerTok bool // the input is one a token (gate, up), not one a slot (down)
}{
	"qwen3.5-9b": {
		{"mlp gate/up", 12288, 4096, 1, 1, true}, {"mlp down", 4096, 12288, 1, 1, true},
		{"delta qkv", 8192, 4096, 1, 1, true}, {"delta z / out", 4096, 4096, 1, 1, true},
		{"attn q", 8192, 4096, 1, 1, true}, {"attn k/v", 1024, 4096, 1, 1, true},
	},
	"qwen3.8-27b": {
		{"mlp gate/up", 17408, 5120, 1, 1, true}, {"mlp down", 5120, 17408, 1, 1, true},
		{"delta qkv", 10240, 5120, 1, 1, true}, {"delta z", 6144, 5120, 1, 1, true}, {"delta out / attn o", 5120, 6144, 1, 1, true},
		{"attn q", 12288, 5120, 1, 1, true}, {"attn k/v", 1024, 5120, 1, 1, true},
	},
	"inkling-2-mini": {
		{"attn q", 3072, 2304, 1, 1, true}, {"attn k/v", 1024, 2304, 1, 1, true}, {"attn o", 2304, 3072, 1, 1, true},
		{"experts gate/up", 1152, 2304, 64, 8, true}, {"experts down", 2304, 1152, 64, 8, false},
	},
	"qwen4-35b-a3b": {
		{"delta qkv / attn q", 8192, 2048, 1, 1, true}, {"delta z", 4096, 2048, 1, 1, true}, {"delta out / attn o", 2048, 4096, 1, 1, true},
		{"attn k/v", 512, 2048, 1, 1, true}, {"shared gate/up", 512, 2048, 1, 1, true}, {"shared down", 2048, 512, 1, 1, true},
		{"experts gate/up", 512, 2048, 256, 8, true}, {"experts down", 2048, 512, 256, 8, false},
	},
}

// TestJITKernelBench times ggml's kernel and the tuner's best JIT variant on
// each model's weight shapes (synthetic weights of the shape, MLX 4-bit
// with groups of 64), on the device with a cold L2, at 1, 8, 16 and 40
// tokens: the kernels' own benchmark, before any end-to-end run.
// JIT_BENCH=1 runs it; JIT_BENCH_MODEL=a,b keeps those models.
func TestJITKernelBench(t *testing.T) {
	if os.Getenv("JIT_BENCH") != "1" {
		t.Skip("JIT_BENCH=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	t.Setenv("MEMDOORLLM_GGML_JIT_MOE", "1")
	t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", "1")
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	saved := jitBuckets
	jitBuckets = []int{1, 8, 16, 40}
	defer func() { jitBuckets = saved }()
	const gs, bits = 64, 4
	keep := os.Getenv("JIT_BENCH_MODEL")
	var sum strings.Builder
	for _, model := range []string{"qwen3.5-9b", "qwen3.8-27b", "inkling-2-mini", "qwen4-35b-a3b"} {
		if keep != "" && !strings.Contains(keep, model) {
			continue
		}
		for _, sh := range jitBenchShapes[model] {
			P, G := sh.in*bits/32, sh.in/gs
			sc, bi := rnd(sh.E*sh.out*G, 2), rnd(sh.E*sh.out*G, 3)
			for i := range sc {
				sc[i] *= 0.02
				bi[i] *= 0.1
			}
			lead := []int{sh.out}
			if sh.E > 1 {
				lead = []int{sh.E, sh.out}
			}
			w := g.FromRaw(engine.U32, rndPackedU32(sh.E*sh.out*P, 1), append(lead, P)...)
			s := g.Cast(g.FromFloats(sc, append(lead, G)...), engine.F16)
			b := g.Cast(g.FromFloats(bi, append(lead, G)...), engine.F16)
			site := jitSite{In: sh.in, Out: sh.out, E: sh.E, K: sh.K, A1: sh.inputPerTok, Dense: sh.E == 1}
			plan := g.tuneSite(site, w, s, b, gs, bits)
			fmt.Fprintf(&sum, "%-15s %-20s %6dx%-6d", model, sh.name, sh.out, sh.in)
			for _, bk := range jitBuckets {
				c := plan[bk]
				best, name := c.Times["ggml"], "ggml"
				for n, us := range c.Times {
					if n != "ggml" && us < best {
						best, name = us, n
					}
				}
				fmt.Fprintf(&sum, " | %2d: ggml %6.1f jit %6.1f (%4.2fx) %s", bk, c.Times["ggml"], best, c.Times["ggml"]/best, name)
			}
			sum.WriteString("\n")
			g.Eval()
		}
	}
	t.Logf("us a call, device clock, cold L2; ratio = ggml / best:\n%s", sum.String())
}

// TestGGMLDenseRowsBench times ggml's own product of an MLX 4-bit weight
// (Q4_1 on the device) with a few rows, on the device clock with a cold L2,
// at Qwen3.8-27B's fused shapes (out x in), and gives the weight's bytes
// over the time: what the few-row kernel (mmq-few, on from 4 rows to 40 as
// the 27B runs it) reads at against the one-row kernel. DENSE_BENCH=1 runs
// it; DENSE_BENCH_ROWS=1,8,20 sets the rows.
func TestGGMLDenseRowsBench(t *testing.T) {
	if os.Getenv("DENSE_BENCH") != "1" {
		t.Skip("DENSE_BENCH=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py (the device clock)")
	}
	defer SetMMQFew(SetMMQFew(true))
	defer SetMMQFewRows(SetMMQFewRows(40))
	rows := []int{1, 8, 16, 20, 24, 32, 40}
	if v := os.Getenv("DENSE_BENCH_ROWS"); v != "" {
		rows = nil
		for _, f := range strings.Split(v, ",") {
			var n int
			fmt.Sscan(f, &n)
			rows = append(rows, n)
		}
	}
	const gs, bits = 64, 4
	var sum strings.Builder
	for _, sh := range [][2]int{{34816, 5120}, {5120, 17408}, {16480, 5120}, {5120, 6144}, {14336, 5120}, {248320, 5120}} {
		out, in := sh[0], sh[1]
		P, G := in*bits/32, in/gs
		sc, bi := rnd(out*G, 2), rnd(out*G, 3)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		w := g.FromRaw(engine.U32, rndPackedU32(out*P, 1), out, P)
		s := g.Cast(g.FromFloats(sc, out, G), engine.F16)
		b := g.Cast(g.FromFloats(bi, out, G), engine.F16)
		st := g.newSiteTimer(jitSite{In: in, Out: out, E: 1, K: 1, A1: true, Dense: true}, w, s, b, gs, bits)
		bytes := float64(out) * float64(in) * 20 / 32 // Q4_1: 20 bytes a block of 32
		fmt.Fprintf(&sum, "%6dx%-6d %6.1f MB", out, in, bytes/1e6)
		for _, T := range rows {
			us := st.time(nil, T, 0)
			fmt.Fprintf(&sum, " | %2d: %6.1f us %5.0f GB/s", T, us, bytes/us/1e3)
		}
		sum.WriteString("\n")
		g.Eval()
	}
	t.Logf("ggml's product, device clock, cold L2:\n%s", sum.String())
}

// The few-row kernel gives the CPU's f32 matmul's values to the rounding
// of its 8-bit inputs, as ggml's kernel does, for every variant.
func TestTheJITFewKernelIsTheMatmulsValues(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	c := cpu.New()
	const gs, bits = 64, 4
	for _, sh := range []struct{ in, out int }{{2048, 1000}, {4096, 2048}} {
		P, G := sh.in*bits/32, sh.in/gs
		raw := rndPackedU32(sh.out*P, 71)
		sc, bi := rnd(sh.out*G, 72), rnd(sh.out*G, 73)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		gW, cW := g.FromRaw(engine.U32, raw, sh.out, P), c.FromRaw(engine.U32, raw, sh.out, P)
		gS, gB := g.Cast(g.FromFloats(sc, sh.out, G), engine.F16), g.Cast(g.FromFloats(bi, sh.out, G), engine.F16)
		cS, cB := c.FromFloats(f16Round(sc), sh.out, G), c.FromFloats(f16Round(bi), sh.out, G)
		for _, M := range []int{1, 5, 8, 20, 40} {
			t.Run(fmt.Sprintf("in=%d out=%d M=%d", sh.in, sh.out, M), func(t *testing.T) {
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
				// ggml's own product: the dense JIT kernel, on by default,
				// reads x in f32 and is closer to the CPU than both.
				t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", "0")
				base := off(g.Floats(g.QuantMatmul(g.FromFloats(x, 1, M, sh.in), gW, gS, gB, true, gs, bits)))
				for _, v := range jitFewVariants {
					y, err := g.JITFew(g.FromFloats(x, 1, M, sh.in), gW, gS, gB, gs, bits, v)
					if err != nil {
						t.Fatal(err)
					}
					if got := off(g.Floats(y)); got > max(2*base, 1e-4) {
						t.Errorf("%v: %.2g off the CPU, ggml %.2g", v, got, base)
					}
				}
				t.Logf("ggml %.2g off the CPU", base)
			})
		}
	}
}

// TestGGMLFewRowsBench times the few-row kernel's variants against ggml's
// product on the 27B's weights: FEW_BENCH=1.
func TestGGMLFewRowsBench(t *testing.T) {
	if os.Getenv("FEW_BENCH") != "1" {
		t.Skip("FEW_BENCH=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py (the device clock)")
	}
	defer SetMMQFew(SetMMQFew(true))
	defer SetMMQFewRows(SetMMQFewRows(40))
	rows := []int{1, 8, 20, 32}
	if v := os.Getenv("FEW_BENCH_ROWS"); v != "" {
		rows = nil
		for _, f := range strings.Split(v, ",") {
			var n int
			fmt.Sscan(f, &n)
			rows = append(rows, n)
		}
	}
	const gs, bits = 64, 4
	var sum strings.Builder
	for _, sh := range [][2]int{{34816, 5120}, {5120, 17408}, {16480, 5120}, {5120, 6144}, {248320, 5120}} {
		out, in := sh[0], sh[1]
		P, G := in*bits/32, in/gs
		sc, bi := rnd(out*G, 2), rnd(out*G, 3)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		w := g.FromRaw(engine.U32, rndPackedU32(out*P, 1), out, P)
		s := g.Cast(g.FromFloats(sc, out, G), engine.F16)
		b := g.Cast(g.FromFloats(bi, out, G), engine.F16)
		st := g.newSiteTimer(jitSite{In: in, Out: out, E: 1, K: 1, A1: true, Dense: true}, w, s, b, gs, bits)
		bytes := float64(out) * float64(in) * 20 / 32
		for _, T := range rows {
			st.few = nil
			base := st.time(nil, T, 0)
			best, bv := math.Inf(1), jitFewVariant{}
			for _, v := range jitFewVariants {
				v := v
				st.few = &v
				if us := st.time(nil, T, 0); us < best {
					best, bv = us, v
				}
			}
			fmt.Fprintf(&sum, "%6dx%-6d %2d rows: ggml %6.1f us %5.0f GB/s | few %6.1f us %5.0f GB/s (%v)\n",
				out, in, T, base, bytes/base/1e3, best, bytes/best/1e3, bv)
		}
		g.Eval()
	}
	t.Logf("device clock, cold L2:\n%s", sum.String())
}

// TestGGMLFewOne runs ggml's product and one few-row variant on one shape a
// few times, for a profiler: FEW_ONE="w,rt,u,s" FEW_ONE_SHAPE="out,in,rows".
func TestGGMLFewOne(t *testing.T) {
	spec := os.Getenv("FEW_ONE")
	if spec == "" {
		t.Skip("FEW_ONE=w,rt,u,s runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py")
	}
	defer SetMMQFew(SetMMQFew(true))
	defer SetMMQFewRows(SetMMQFewRows(40))
	var v jitFewVariant
	fmt.Sscanf(spec, "%d,%d,%d,%d", &v.Warps, &v.RT, &v.U, &v.S)
	out, in, M := 34816, 5120, 20
	if s := os.Getenv("FEW_ONE_SHAPE"); s != "" {
		fmt.Sscanf(s, "%d,%d,%d", &out, &in, &M)
	}
	const gs, bits = 64, 4
	P, G := in*bits/32, in/gs
	w := g.FromRaw(engine.U32, rndPackedU32(out*P, 1), out, P)
	s := g.Cast(g.FromFloats(rnd(out*G, 2), out, G), engine.F16)
	b := g.Cast(g.FromFloats(rnd(out*G, 3), out, G), engine.F16)
	x := g.FromFloats(rnd(M*in, 4), 1, M, in)
	for i := 0; i < 3; i++ {
		g.Eval(g.QuantMatmul(x, w, s, b, true, gs, bits))
		y, err := g.JITFew(x, w, s, b, gs, bits, v)
		if err != nil {
			t.Fatal(err)
		}
		g.Eval(y)
	}
}

// TestGGMLFewAblation times mdj_few2's variants whole, without the reads of
// x (Abl 1) and without the products (Abl 2), against ggml: FEW_ABL=1.
func TestGGMLFewAblation(t *testing.T) {
	if os.Getenv("FEW_ABL") != "1" {
		t.Skip("FEW_ABL=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py")
	}
	defer SetMMQFew(SetMMQFew(true))
	defer SetMMQFewRows(SetMMQFewRows(40))
	const gs, bits = 64, 4
	var sum strings.Builder
	for _, sh := range [][2]int{{34816, 5120}, {5120, 17408}} {
		out, in := sh[0], sh[1]
		P, G := in*bits/32, in/gs
		w := g.FromRaw(engine.U32, rndPackedU32(out*P, 1), out, P)
		s := g.Cast(g.FromFloats(rnd(out*G, 2), out, G), engine.F16)
		b := g.Cast(g.FromFloats(rnd(out*G, 3), out, G), engine.F16)
		st := g.newSiteTimer(jitSite{In: in, Out: out, E: 1, K: 1, A1: true, Dense: true}, w, s, b, gs, bits)
		bytes := float64(out) * float64(in) * 20 / 32
		for _, T := range []int{1, 20} {
			st.few = nil
			base := st.time(nil, T, 0)
			fmt.Fprintf(&sum, "%6dx%-6d %2d rows: ggml %6.1f us %5.0f GB/s\n", out, in, T, base, bytes/base/1e3)
			abls := []int{0, 1, 2}
			if os.Getenv("FEW_ABL_ONLY0") == "1" {
				abls = []int{0}
			}
			for _, abl := range abls {
				best, bv := math.Inf(1), jitFewVariant{}
				for _, v := range jitFewVariants {
					if v.S == 0 {
						continue
					}
					v.Abl = abl
					st.few = &v
					if us := st.time(nil, T, 0); us < best {
						best, bv = us, v
					}
				}
				fmt.Fprintf(&sum, "    abl %d: %6.1f us %5.0f GB/s (%v)\n", abl, best, bytes/best/1e3, bv)
			}
		}
		g.Eval()
	}
	t.Logf("device clock, cold L2:\n%s", sum.String())
}
