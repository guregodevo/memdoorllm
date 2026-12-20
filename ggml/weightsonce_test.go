//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A router's logits (x times its bf16 weight cast and transposed) and a
// small weight read in another shape and cast give the same bits whether
// the weight's cast, transpose and reshape are made once (weightsOnce) or
// copied every forward, and a second forward takes what the first made.
func TestAWeightsCastTransposeAndReshapeAreMadeOnceWithTheSameBits(t *testing.T) {
	run := func(on bool) (logits, mixed [][]float32, g *Backend, w, hc *tensor) {
		was := weightsOnce
		weightsOnce = on
		defer func() { weightsOnce = was }()
		g = New()
		pinned := func(v []float32, shape ...int) *tensor {
			x := g.Cast(g.FromFloats(v, shape...), engine.BF16)
			g.Eval(x)
			g.Pin(x)
			return as(x)
		}
		w, hc = pinned(rnd(8*16, 11), 8, 16), pinned(rnd(16, 12), 16)
		x := g.FromFloats(rnd(3*16, 13), 3, 16)
		for i := 0; i < 2; i++ {
			wT := g.Transpose(g.Cast(w, engine.F32), 1, 0)
			if on && as(wT).transposeOf == nil {
				t.Fatal("a weight's transpose is not a view of it")
			}
			logits = append(logits, g.Floats(g.MatMul(x, wT)))
			r := g.Reshape(hc, 1, 16)
			if on && as(r).aliasOf == nil {
				t.Fatal("a weight read in another shape is a copy")
			}
			mixed = append(mixed, g.Floats(g.Mul(x, g.Cast(r, engine.F32))))
		}
		return
	}
	offL, offM, _, _, _ := run(false)
	onL, onM, _, w, _ := run(true)
	if w.made["f32"] == nil {
		t.Fatal("the router weight's f32 copy was not kept")
	}
	same := func(what string, a, b [][]float32) {
		for f := range a {
			for i := range a[f] {
				if math.Float32bits(a[f][i]) != math.Float32bits(b[f][i]) {
					t.Fatalf("%s, forward %d, value %d: %v made once, %v copied", what, f, i, b[f][i], a[f][i])
				}
			}
		}
	}
	same("the logits", offL, onL)
	same("the mix", offM, onM)
}
