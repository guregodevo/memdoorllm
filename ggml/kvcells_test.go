//go:build ggml

package ggml

import (
	"bytes"
	"math"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// A READ THROUGH SHARED CELLS GIVES WHAT THE POOL'S GIVES (llama.cpp's
// kv_rows), and what each costs: B rows of n slots, heads of 128. The keys
// and values of every row are one tensor of cells, and each row lists its
// own: paged attention, a row holding the cells it wrote and no more.
//
//	MEMDOORLLM_GGML_DEVICE=gpu KVCELLS_B=40 KVCELLS_N=1024 go test -tags ggml ./ggml -run SharedCells -v
func TestAReadThroughSharedCellsGivesWhatThePoolsGives(t *testing.T) {
	B, n := 4, 288
	if v, err := strconv.Atoi(os.Getenv("KVCELLS_B")); err == nil {
		B = v
	}
	if v, err := strconv.Atoi(os.Getenv("KVCELLS_N")); err == nil {
		n = v
	}
	const H, G, D, dr, R = 4, 2, 128, 4, 8
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	g := New()
	defer g.Close()
	if !g.fattnLivePatched() {
		t.Skip("no flash pool read in this ggml")
	}
	g.ReserveCache(1024)
	pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
	var ks, vs, qs, rels, sinks []engine.Tensor
	var kc, vc engine.Tensor
	for j := 0; j < B; j++ {
		k := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16)
		vf := rnd(G*n*D, int64(181+j))
		v := g.Cast(g.FromFloats(vf, 1, G, n, D), engine.F16)
		ks, vs = append(ks, k), append(vs, v)
		if kc == nil {
			kc, vc = k, v
		} else {
			kc, vc = g.Concat(kc, k, 2), g.Concat(vc, v, 2)
		}
		qs = append(qs, g.FromFloats(rnd(H*D, int64(331+j)), 1, 1, H, D))
		rels = append(rels, g.FromFloats(rnd(H*dr, int64(441+j)), 1, 1, H, dr))
		sinks = append(sinks, g.FromFloats(rnd(H, int64(551+j)), 1, 1, H))
	}
	g.Eval(kc, vc)
	kp, vp := g.RelPool(ks, vs, n, n)
	join := func(ts []engine.Tensor, shape ...int) engine.Tensor {
		out := ts[0]
		for _, x := range ts[1:] {
			out = g.Concat(out, x, 1)
		}
		return g.Reshape(out, shape...)
	}
	idx := make([]int32, n)
	hidden := make([]float32, B*n)
	cells := make([]int32, B*n)
	for i := range idx {
		idx[i] = int32(i % (R + 1))
		for j := 0; j < B; j++ {
			cells[j*n+i] = int32(j*n + i)
			if i >= n-j%7 {
				hidden[j*n+i] = float32(math.Inf(-1))
			}
		}
	}
	q, rl, sk := join(qs, B, H, 1, D), join(rels, B, 1, H, dr), join(sinks, B, 1, H)
	ti, th, tc := g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), g.FromInt32(cells, B, n)
	g.Eval(q, rl, sk)
	pool := func() engine.Tensor { return g.RelAttendPool(q, kp, vp, rl, pj, sk, ti, th, 0, n, 0.2, 1) }
	shared := func() engine.Tensor { return g.RelAttendCells(q, kc, vc, rl, pj, sk, ti, th, tc, 0.2, 1) }
	// The two kernels tile the slots differently (16 columns a block
	// against 8), so the sums may part in the last bit.
	if a, c := g.Bytes(pool()), g.Bytes(shared()); !bytes.Equal(a, c) {
		fa, fc := g.Floats(pool()), g.Floats(shared())
		worst := 0.0
		for i := range fa {
			worst = math.Max(worst, math.Abs(float64(fa[i]-fc[i])))
		}
		t.Logf("the read through cells parts from the pool's by at most %g", worst)
		if worst > 1e-6 {
			t.Errorf("the read through cells parts from the pool's: largest difference %g", worst)
		}
	}
	for _, x := range []struct {
		name string
		f    func() engine.Tensor
	}{{"pool", pool}, {"cells", shared}, {"pool", pool}, {"cells", shared}} {
		const reps = 200
		start := time.Now()
		for i := 0; i < reps; i++ {
			g.Bytes(x.f())
		}
		t.Logf("B %d n %d %s: %.1f us a read", B, n, x.name, float64(time.Since(start).Microseconds())/reps)
	}
}
