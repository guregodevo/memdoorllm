//go:build ggml

package ggml

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// jitAxpy is out = A*x + y over x and y of the same shape at any strides (y
// a transposed view): A a compile-key constant, the scale a float parameter.
var jitAxpy = JITSource{
	Name: "mdj_axpy",
	Body: `
extern "C" __global__ void mdj_axpy(const mdj_args a) {
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
	const mdj_i64 n0 = a.ne[MDJ_DST][0], n1 = a.ne[MDJ_DST][1];
	const mdj_i64 i = (mdj_i64) blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n0 * n1) return;
	const mdj_i64 c = i % n0, r = i / n0;
	const float x = *(const float *) (a.src[0] + c * a.nb[0][0] + r * a.nb[0][1]);
	const float y = *(const float *) (a.src[1] + c * a.nb[1][0] + r * a.nb[1][1]);
	*(float *) (a.dst + c * a.nb[MDJ_DST][0] + r * a.nb[MDJ_DST][1]) = A * mdj_pf(a, 0) * x + y;
}
`,
	Defines: map[string]int{"A": 3},
}

// A kernel compiled while the process runs reads its sources where they lie
// (a transposed view too) and gives the CPU's values; a second process
// would read the image from the disk cache, as the second compile here does.
func TestAJITKernelRunsInTheGraph(t *testing.T) {
	cacheTime := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	cache := t.TempDir()
	t.Setenv("MEMDOORLLM_JIT_CACHE", cache)
	k, err := g.JIT(jitAxpy)
	if err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(cache, "*.cubin"))
	if len(files) != 1 {
		t.Fatalf("%d images cached, 1 wanted", len(files))
	}
	// Another compile key: compiled; the same: the process's kernel.
	k2, err := g.JIT(JITSource{Name: jitAxpy.Name, Body: jitAxpy.Body, Defines: map[string]int{"A": 3}})
	if err != nil || k2 != k {
		t.Fatalf("the same source gave another kernel (%v)", err)
	}
	// The process's table forgotten: the image is read back from the cache.
	jitMu.Lock()
	jitLoaded = map[string]*jitResult{}
	jitMu.Unlock()
	if err := os.Chtimes(files[0], cacheTime, cacheTime); err != nil {
		t.Fatal(err)
	}
	k3, err := g.JIT(jitAxpy)
	if err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(files[0])
	if !st.ModTime().Equal(cacheTime) {
		t.Error("the image was compiled again, not read from the cache")
	}

	const R, C = 37, 129
	xs, ys := rnd(R*C, 1), rnd(R*C, 2)
	x := g.FromFloats(xs, R, C)
	yT := g.Transpose(g.FromFloats(ys, C, R), 1, 0) // [R, C]
	n := R * C
	out := g.Floats(g.JITRun(k3, JITLaunch{Grid: [3]int{(n + 255) / 256, 1, 1}, Block: [2]int{256, 1}, Params: [6]int32{JITFloat(0.5)}}, 0, []int{R, C}, x, yT))
	worst := 0.0
	for r := 0; r < R; r++ {
		for c := 0; c < C; c++ {
			want := 1.5*xs[r*C+c] + ys[c*R+r]
			worst = max(worst, math.Abs(float64(out[r*C+c]-want)))
		}
	}
	if worst > 1e-6 {
		t.Errorf("JIT kernel %g off", worst)
	}
}
