//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// The JIT expert kernel at a Qwen MoE's shapes (hidden 2048, experts 512
// wide: gate/up 2048 -> 512 with one input a token, down 512 -> 2048 with
// one a slot), 8 experts a token, 1 to 40 tokens: as close to the CPU's
// f32 gather as ggml_mul_mat_id is (which rounds the inputs to 8 bits).
func TestTheJITExpertKernelIsTheGathersValues(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	c := cpu.New()
	const E, K, gs, bits = 16, 8, 64, 4
	for _, sh := range []struct{ in, out, A int }{{2048, 512, 1}, {512, 2048, K}} {
		P, G := sh.in*bits/32, sh.in/gs
		raw := rndPackedU32(E*sh.out*P, 51)
		sc, bi := rnd(E*sh.out*G, 52), rnd(E*sh.out*G, 53)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		gW, cW := g.FromRaw(engine.U32, raw, E, sh.out, P), c.FromRaw(engine.U32, raw, E, sh.out, P)
		gS, gB := g.Cast(g.FromFloats(sc, E, sh.out, G), engine.F16), g.Cast(g.FromFloats(bi, E, sh.out, G), engine.F16)
		cS, cB := c.FromFloats(f16Round(sc), E, sh.out, G), c.FromFloats(f16Round(bi), E, sh.out, G)
		for _, T := range []int{1, 5, 40} {
			t.Run(fmt.Sprintf("in=%d out=%d T=%d", sh.in, sh.out, T), func(t *testing.T) {
				r := rand.New(rand.NewSource(int64(T)))
				ids := make([]int32, 0, T*K)
				for i := 0; i < T; i++ {
					for _, e := range r.Perm(E)[:K] {
						ids = append(ids, int32(e))
					}
				}
				x := rnd(T*sh.A*sh.in, 54)
				want := c.Floats(c.GatherQuantMatmul(c.FromFloats(x, 1, T, sh.A, 1, sh.in), cW, cS, cB, c.FromInt32(ids, 1, T, K), true, gs, bits))
				run := func(on string) []float32 {
					t.Setenv("MEMDOORLLM_GGML_JIT_MOE", on)
					return g.Floats(g.GatherQuantMatmul(g.FromFloats(x, 1, T, sh.A, 1, sh.in), gW, gS, gB, g.FromInt32(ids, 1, T, K), true, gs, bits))
				}
				off := func(got []float32) float64 {
					worst, scale := 0.0, 0.0
					for i := range want {
						scale = max(scale, math.Abs(float64(want[i])))
						worst = max(worst, math.Abs(float64(got[i]-want[i])))
					}
					return worst / scale
				}
				mmid := off(run("0"))
				for _, pt := range []string{"1", "2", "4", "8"} {
					t.Setenv("MEMDOORLLM_GGML_JIT_MOE_PT", pt)
					if _, ok := jitMoEPick(T, E, K, sh.in, sh.out, false); !ok {
						t.Logf("PT=%s: the variant does not fit these shapes", pt)
						continue
					}
					before := jitMoENodes.Load()
					jit := off(run("1"))
					if jitMoENodes.Load() == before {
						t.Fatal("the JIT kernel did not run")
					}
					t.Logf("PT=%s off the CPU (relative to the largest): mul_mat_id %.2g, JIT %.2g", pt, mmid, jit)
					if jit > max(mmid, 1e-5) {
						t.Errorf("PT=%s: JIT %.2g off the CPU, mul_mat_id %.2g", pt, jit, mmid)
					}
				}
			})
		}
	}
}

func f16Round(v []float32) []float32 {
	out := make([]float32, len(v))
	for i, f := range v {
		out[i] = f16tof32(f32tof16(f))
	}
	return out
}

// The gate and up projections in one pass (GATED) give silu(g)*u of the two
// passes, to f32 rounding (the same sums; __expf for the sigmoid).
func TestTheJITGatedPassIsTheTwoPasses(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	t.Setenv("MEMDOORLLM_GGML_JIT_MOE", "1")
	const E, K, in, out, gs, bits = 16, 8, 2048, 512, 64, 4
	P, G := in*bits/32, in/gs
	stack := func(seed int64) (w, s, b engine.Tensor) {
		sc, bi := rnd(E*out*G, seed+1), rnd(E*out*G, seed+2)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		return g.FromRaw(engine.U32, rndPackedU32(E*out*P, seed), E, out, P), g.Cast(g.FromFloats(sc, E, out, G), engine.F16), g.Cast(g.FromFloats(bi, E, out, G), engine.F16)
	}
	gw, gsc, gbi := stack(61)
	uw, usc, ubi := stack(71)
	for _, T := range []int{1, 7, 40} {
		r := rand.New(rand.NewSource(int64(T)))
		ids := make([]int32, 0, T*K)
		for i := 0; i < T; i++ {
			for _, e := range r.Perm(E)[:K] {
				ids = append(ids, int32(e))
			}
		}
		x := g.FromFloats(rnd(T*in, 81), 1, T, 1, 1, in)
		idx := g.FromInt32(ids, 1, T, K)
		t.Setenv("MEMDOORLLM_GGML_JIT_GATED", "1")
		fused := g.GatherQuantGated(x, gw, gsc, gbi, uw, usc, ubi, idx, gs, bits)
		if _, ok := jitMoEPick(T, E, K, in, out, true); !ok {
			t.Logf("T=%d: the variant does not fit these shapes", T)
			continue
		}
		if fused == nil {
			t.Fatal("no gated node")
		}
		got := g.Floats(fused)
		want := g.Floats(g.Mul(g.SiLU(g.GatherQuantMatmul(x, gw, gsc, gbi, idx, true, gs, bits)), g.GatherQuantMatmul(x, uw, usc, ubi, idx, true, gs, bits)))
		worst, scale := 0.0, 0.0
		for i := range want {
			scale = max(scale, math.Abs(float64(want[i])))
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("T=%d: fused %.2g off the two passes (relative to the largest)", T, worst/scale)
		if worst/scale > 1e-5 {
			t.Errorf("T=%d: fused %.2g off", T, worst/scale)
		}
	}
}

// THE TUNER at a Qwen MoE's shapes (Qwen4-35B-A3B, Qwen3.5-35B-A3B: 256
// experts, hidden 2048, 512 wide, 8 a token): every variant against ggml's
// kernel at every bucket, printed; the plan written to a temporary cache.
//
//	JIT_TUNE_RUN=1 go test -tags ggml ./ggml -run TheTunerPicks -v
func TestTheTunerPicksAKernelForEachBucket(t *testing.T) {
	if os.Getenv("JIT_TUNE_RUN") != "1" {
		t.Skip("JIT_TUNE_RUN=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	t.Setenv("MEMDOORLLM_GGML_JIT_MOE", "1")
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	const E, K, H, I, gs, bits = 256, 8, 2048, 512, 64, 4
	stack := func(out, in int, seed int64) (w, s, b engine.Tensor) {
		P, G := in*bits/32, in/gs
		sc, bi := rnd(E*out*G, seed+1), rnd(E*out*G, seed+2)
		for i := range sc {
			sc[i] *= 0.02
			bi[i] *= 0.1
		}
		return g.FromRaw(engine.U32, rndPackedU32(E*out*P, seed), E, out, P), g.Cast(g.FromFloats(sc, E, out, G), engine.F16), g.Cast(g.FromFloats(bi, E, out, G), engine.F16)
	}
	gw, gsc, gbi := stack(I, H, 91)
	dw, dsc, dbi := stack(H, I, 95)
	g.TuneMoE(gw, gsc, gbi, dw, dsc, dbi, K, gs, bits, t.Logf)
	jitPlanMu.Lock()
	defer jitPlanMu.Unlock()
	for s, p := range jitPlans {
		for _, bk := range jitBuckets {
			c := p[bk]
			names := make([]string, 0, len(c.Times))
			for n := range c.Times {
				names = append(names, n)
			}
			sort.Strings(names)
			line := ""
			for _, n := range names {
				line += fmt.Sprintf(" %s=%.1f", n, c.Times[n])
			}
			if s.A1 || bk == 16 || bk == 40 {
				t.Logf("%dx%d T=%d: %s wins (us a call:%s)", s.In, s.Out, bk, c.V, line)
			}
		}
	}
}
