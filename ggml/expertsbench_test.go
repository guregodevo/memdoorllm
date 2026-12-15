//go:build ggml

package ggml

import (
	"math/rand"
	"os"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE EXPERTS' MATMUL ALONE, at Inkling 2 Mini's shape: 128 NVFP4 experts
// of 2,304 by 2,304, T tokens each routed to 8 of them (EXPERTS_T, 12),
// EXPERTS_N calls (200). Timed as one graph:
//
//	EXPERTS_RUN=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ExpertsMatmulAlone
func TestTheExpertsMatmulAlone(t *testing.T) {
	T, N := 12, 200
	if v, err := strconv.Atoi(os.Getenv("EXPERTS_T")); err == nil {
		T = v
	}
	if v, err := strconv.Atoi(os.Getenv("EXPERTS_N")); err == nil {
		N = v
	}
	hot, _ := strconv.Atoi(os.Getenv("EXPERTS_HOT"))
	if os.Getenv("EXPERTS_RUN") != "1" {
		t.Skip("EXPERTS_RUN=1 runs it")
	}
	const E, out, K = 128, 2304, 8
	in := 2304
	if v, err := strconv.Atoi(os.Getenv("EXPERTS_IN")); err == nil {
		in = v
	}
	t.Setenv("MEMDOORLLM_GGML_EXPERT_SCALE", "1")
	b := New()
	defer b.Close()
	scales := make([]byte, E*out*in/16)
	for i := range scales {
		scales[i] = byte(0x30 + i%8)
	}
	w := b.FromRaw(engine.U32, rndPackedU32(E*out*in/8, 6), E, out, in/8)
	s := b.FromRaw(engine.U8, scales, E, out, in/16)
	ones := make([]float32, E)
	for i := range ones {
		ones[i] = 1
	}
	es := b.FromFloats(ones, E)
	r := rand.New(rand.NewSource(7))
	b.Eval(w, s, es)
	xs, ids := make([]engine.Tensor, N), make([]engine.Tensor, N)
	for i := range xs {
		id := make([]int32, T*K)
		for j := 0; j < T; j++ {
			// The first EXPERTS_HOT experts are every token's, the rest drawn.
			for k := 0; k < hot; k++ {
				id[j*K+k] = int32(k)
			}
			for k, e := range r.Perm(E - hot)[:K-hot] {
				id[j*K+hot+k] = int32(hot + e)
			}
		}
		xs[i], ids[i] = b.FromFloats(rnd(T*in, int64(i)), 1, T, 1, 1, in), b.FromInt32(id, 1, T, K)
		b.Eval(xs[i], ids[i])
	}
	rounds := 4
	if v, err := strconv.Atoi(os.Getenv("EXPERTS_ROUNDS")); err == nil {
		rounds = v
	}
	best := time.Duration(1 << 62)
	for round := 0; round < rounds; round++ {
		ys := make([]engine.Tensor, N)
		start := time.Now()
		for i := range ys {
			x := b.ScalarMul(xs[i], float32(round+1)) // a new input each round: nothing computed before is reused
			if ys[i] = b.GatherModeMatmulScaled(x, w, s, es, ids[i], 16, 4, "nvfp4"); ys[i] == nil {
				t.Fatal("no scaled NVFP4 matmul")
			}
		}
		b.Eval(ys...)
		b.Floats(ys[N-1]) // waits for the device
		runtime.KeepAlive(ys)
		if d := time.Since(start); d < best {
			best = d
		}
	}
	t.Logf("T=%d: %.1f us a call (%d calls in one graph, best of 4)", T, float64(best.Microseconds())/float64(N), N)
}
