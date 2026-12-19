//go:build ggml

package ggml

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// jitReadBody streams source 0 (param 0 float4s) through the SMs: a
// block's 4 loads in flight a thread, the sum kept so nothing is skipped.
const jitReadBody = `
extern "C" __global__ void __launch_bounds__(256) mdj_read(const mdj_args a) {
	const float4 * p = (const float4 *) a.src[0];
	const mdj_i64 n = a.p[0], step = (mdj_i64) gridDim.x * blockDim.x;
	float acc = 0.f;
	mdj_i64 i = (mdj_i64) blockIdx.x * blockDim.x + threadIdx.x;
	for (; i + 3 * step < n; i += 4 * step) {
		const float4 v0 = __ldcs(p + i), v1 = __ldcs(p + i + step), v2 = __ldcs(p + i + 2 * step), v3 = __ldcs(p + i + 3 * step);
		acc += v0.x + v1.y + v2.z + v3.w;
	}
	for (; i < n; i += step) acc += __ldcs(p + i).x;
	if (acc == 1234.5f) *(float *) a.dst = acc;
}
`

const jitEmptyBody = `extern "C" __global__ void mdj_empty(const mdj_args a) {}`

// TestJITLimits measures what the card allows and how far each kernel is
// from it: the read bandwidth (a buffer streamed once, by the device's
// clock), a kernel's launch floor, and, at each model's weight shapes, ggml's
// time against the floor of the bytes it reads (Q4_1, 5 bits a weight) and
// of the bytes the checkpoint's own format would read (4.5 bits). Experts
// count the ones a call's routing touches (the saved routings where there
// are). JIT_LIMIT=1 runs it; JIT_BENCH_MODEL=a,b keeps those models.
func TestJITLimits(t *testing.T) {
	if os.Getenv("JIT_LIMIT") != "1" {
		t.Skip("JIT_LIMIT=1 runs it")
	}
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	read, err := g.JIT(JITSource{Name: "mdj_read", Body: jitReadBody})
	if err != nil {
		t.Fatal(err)
	}
	empty, err := g.JIT(JITSource{Name: "mdj_empty", Body: jitEmptyBody})
	if err != nil {
		t.Fatal(err)
	}
	clocked := func(run func(dep engine.Tensor) engine.Tensor, dep engine.Tensor) float64 {
		best := 1e18
		for round := 0; round < 6; round++ {
			c0 := g.JITClock(dep)
			y := run(c0)
			c1 := g.JITClock(y)
			g.Eval(y)
			if d := float64(g.ClockNS(c1) - g.ClockNS(c0)); round > 0 && d < best {
				best = d
			}
		}
		return best / 1e3 // us
	}
	var bw float64 // GB/s, the best over the sizes
	for _, mb := range []int{256, 1024, 2048} {
		n := mb << 20 / 4
		buf := g.FromFloats(make([]float32, n), n)
		g.Eval(buf)
		us := clocked(func(engine.Tensor) engine.Tensor {
			return g.JITRun(read, JITLaunch{Grid: [3]int{170 * 8, 1, 1}, Block: [2]int{256, 1}, NoPDL: true, Params: [6]int32{int32(n / 4)}}, engine.F32, []int{1}, buf)
		}, buf)
		gbs := float64(mb<<20) / us / 1e3
		bw = max(bw, gbs)
		t.Logf("read %5d MB: %8.1f us, %6.0f GB/s", mb, us, gbs)
	}
	dep := g.FromFloats([]float32{0}, 1)
	launch := clocked(func(d engine.Tensor) engine.Tensor {
		return g.JITRun(empty, JITLaunch{Grid: [3]int{1, 1, 1}, Block: [2]int{32, 1}, NoPDL: true}, engine.F32, []int{1}, d)
	}, dep) - clocked(func(d engine.Tensor) engine.Tensor { return d }, dep)
	t.Logf("a kernel's launch floor, clock to clock: %.2f us", launch)

	t.Setenv("MEMDOORLLM_GGML_JIT_MOE", "1")
	t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", "1")
	const gs, bits = 64, 4
	keep := os.Getenv("JIT_BENCH_MODEL")
	var sum strings.Builder
	fmt.Fprintf(&sum, "read %.0f GB/s, launch %.1f us; floor = bytes / read + launch; %% = floor / ggml\n", bw, launch)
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
			st := g.newSiteTimer(site, w, s, b, gs, bits)
			fmt.Fprintf(&sum, "%-15s %-20s %6dx%-6d", model, sh.name, sh.out, sh.in)
			for _, T := range []int{1, 8, 16, 40} {
				us := st.time(nil, T, 0)
				weights := st.in(T).distinct * float64(sh.out*sh.in)
				A := 1
				if !sh.inputPerTok {
					A = sh.K
				}
				act := float64(T*A*sh.in*4 + T*sh.K*sh.out*4)
				q41 := (weights*5/8+act)/bw/1e3 + launch
				own := (weights*4.5/8+act)/bw/1e3 + launch
				fmt.Fprintf(&sum, " | %2d: ggml %6.1f floor %5.1f (%3.0f%%) own %5.1f", T, us, q41, 100*q41/us, own)
			}
			sum.WriteString("\n")
		}
	}
	t.Logf("us a call, device clock, cold L2:\n%s", sum.String())
}
