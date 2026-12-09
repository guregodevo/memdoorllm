//go:build ggml

package inkling2

import (
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// AN EXPERT'S SCALE GIVEN TO THE MATMUL IS THE PRODUCT SCALED.
//
// Each nvfp4 stack of the tiny model, 3 and 256 random rows each routed
// to two experts (the few-row kernel and the tiled one on CUDA):
// GatherModeMatmulScaled with a scale per expert gives GatherModeMatmul's
// product with each row multiplied by its expert's scale.
func TestGGMLAnExpertsScaleInTheMatmulIsTheProductScaled(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_EXPERT_SCALE", "1")
	b := ggml.New()
	defer b.Close()
	r := rand.New(rand.NewSource(1))
	st, err := safetensors.OpenModel(filepath.Join("testdata", "tiny-f32"))
	if err != nil {
		t.Fatal(err)
	}
	stacks := 0
	for _, name := range st.Names() {
		if len(name) < 7 || name[len(name)-7:] != ".weight" {
			continue
		}
		base := name[:len(name)-7]
		wdt, ws, _ := st.Info(name)
		sdt, ss, err := st.Info(base + ".scales")
		if err != nil || wdt != "U32" || len(ws) != 3 || sdt != "U8" || ws[2]*32/(ss[2]*16) != 4 {
			continue
		}
		in, E := ss[2]*16, ws[0]
		scale := make([]float32, E)
		for e := range scale {
			scale[e] = 0.25 + float32(e)
		}
		w, _ := qwen.LoadTensor(b, st, name)
		sc, _ := qwen.LoadTensor(b, st, base+".scales")
		for _, n := range []int{3, 256} {
			xi := make([]float32, n*in)
			for i := range xi {
				xi[i] = float32(r.NormFloat64())
			}
			ids := make([]int32, 2*n)
			for i := range ids {
				ids[i] = int32((i/2 + i%2*(1+i/7)) % E)
			}
			x, idx := b.FromFloats(xi, 1, n, 1, 1, in), b.FromInt32(ids, 1, n, 2)
			got := b.GatherModeMatmulScaled(x, w, sc, b.FromFloats(scale, E), idx, 16, 4, "nvfp4")
			if got == nil {
				t.Fatalf("%s: no scaled matmul for nvfp4", base)
			}
			plain := b.Floats(b.GatherModeMatmul(x, w, sc, idx, 16, 4, "nvfp4"))
			g := b.Floats(got)
			out := len(plain) / len(ids)
			worst, top := 0.0, 0.0
			for i, v := range plain {
				want := float64(v) * float64(scale[ids[i/out]])
				worst = math.Max(worst, math.Abs(float64(g[i])-want))
				top = math.Max(top, math.Abs(want))
			}
			if worst > 1e-4*top {
				t.Errorf("%s, %d rows: scaled in the matmul differs from the product scaled by %g (largest %g)", base, n, worst, top)
			}
		}
		stacks++
	}
	if stacks == 0 {
		t.Fatal("no nvfp4 stack in the tiny model")
	}
	var _ engine.ScaledExperts = b
}
