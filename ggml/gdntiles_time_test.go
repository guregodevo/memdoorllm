//go:build ggml

package ggml

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"testing"
	"time"
)

// THE GATED DELTA NET'S TIME AT THE 27B'S SIZES, the kernel as it was,
// tiled layouts (MEMDOORLLM_GGML_GDN_TILES=1, 4, 6, 7) and llama.cpp's chunked
// kernel (MEMDOORLLM_GGML_GDN_MMA, "mma" in the log): 48 value heads of 128, a
// 1,124-token prompt. Ten scans run one after another, each on the state
// the last gave, and only the last state is read back, so the time is the
// kernels'. For a profiler (ncu) more than a verdict: it checks nothing.
//
//	MEMDOORLLM_GDN_TIME=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run GatedDeltaNetTime -v
func TestTheGatedDeltaNetTimeAtThe27BsSizes(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_GDN_TIME") != "1" {
		t.Skip("set MEMDOORLLM_GDN_TIME=1 to run")
	}
	b := New()
	defer b.Close()
	const Hk, Hv, D, T, runs = 16, 48, 128, 1124, 10
	lg, bb := rnd(T*Hv, 71), rnd(T*Hv, 72)
	g := make([]float32, len(lg))
	for i := range lg {
		g[i] = float32(math.Exp(-0.1 * math.Abs(float64(lg[i]))))
		bb[i] = 0.5 + 0.5*float32(math.Abs(float64(bb[i])))
	}
	q, k := b.FromFloats(rnd(T*Hk*D, 73), 1, T, Hk, D), b.FromFloats(rnd(T*Hk*D, 74), 1, T, Hk, D)
	v, gt, bt := b.FromFloats(rnd(T*Hv*D, 75), 1, T, Hv, D), b.FromFloats(g, 1, T, Hv), b.FromFloats(bb, 1, T, Hv)
	st0 := b.FromFloats(rnd(Hv*D*D, 76), 1, Hv, D, D)
	defer func(was int, mma bool) { gdnTiles, gdnMMAWanted = was, mma }(gdnTiles, gdnMMAWanted)
	for _, layout := range []int{0, 1, 4, 6, 7, -1, 0, 6, 7, -1} {
		gdnTiles, gdnMMAWanted = max(layout, 0), layout < 0
		name := fmt.Sprint(layout)
		if layout < 0 {
			name = "mma"
		}
		t0 := time.Now()
		st := st0
		for i := 0; i < runs; i++ {
			_, st = b.GatedDeltaScan(q, k, v, gt, bt, st)
		}
		b.Floats(st)
		t.Logf("layout %s: %.3f ms a scan (%d scans, one read back)", name, float64(time.Since(t0).Microseconds())/1000/runs, runs)
	}
}
