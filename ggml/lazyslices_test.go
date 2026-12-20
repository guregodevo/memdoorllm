//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A cut of a result's last axis gives its readers the same bits whether
// the ones whose kernels take strides (SiLU, Sigmoid, RMSNorm, Cast, a
// reshape its strides allow, a cut of the cut) read its view where it lies
// (lazySlices) or its copy, and a reader that takes none still reads the
// copy.
func TestACutsReadersReadItInPlaceWithTheSameBits(t *testing.T) {
	run := func(on bool) [][]float32 {
		was := lazySlices
		lazySlices = on
		defer func() { lazySlices = was }()
		g := New()
		w := g.FromFloats(rnd(8, 21), 8)
		var out [][]float32
		for pass := 0; pass < 2; pass++ { // the second after a flush: the first's views are of another recording
			x := g.Add(g.FromFloats(rnd(5*12, 22), 1, 5, 12), g.FromFloats(rnd(5*12, 23), 1, 5, 12))
			low, gate := g.Slice(x, 2, 0, 8), g.Slice(x, 2, 8, 12)
			silu := g.SiLU(low)
			if tl := as(low); on && (tl.view == nil || as(silu).t.src[0] != tl.view) {
				t.Fatal("SiLU of a cut does not read the cut's view")
			} else if !on && tl.view != nil {
				t.Fatal("a cut keeps a view with lazySlices off")
			}
			heads := g.Reshape(low, 1, 5, 2, 4) // rows split in two: its strides do not allow a view
			if as(heads).view != nil {
				t.Fatal("a cut's rows split into heads are read as a view")
			}
			wide := g.Reshape(low, 5, 8)
			if on && as(wide).view == nil {
				t.Fatal("a cut read in a shape its strides allow is not a view")
			}
			results := []engine.Tensor{
				silu,
				g.Sigmoid(gate),
				g.RMSNorm(low, w, 1e-6),
				g.Cast(g.Cast(low, engine.F16), engine.F32),
				g.SiLU(heads),
				g.Sigmoid(wide),
				g.Sigmoid(g.Slice(low, 2, 2, 6)),
				g.Mul(low, low),
				g.MatMul(low, g.FromFloats(rnd(8*3, 24), 8, 3)),
			}
			for _, r := range results {
				out = append(out, g.Floats(r))
			}
			// After the flush the cut's view is of a recording that is gone.
			out = append(out, g.Floats(g.SiLU(low)))
		}
		return out
	}
	off, on := run(false), run(true)
	for r := range off {
		if len(off[r]) != len(on[r]) {
			t.Fatalf("result %d: %d values in place, %d copied", r, len(on[r]), len(off[r]))
		}
		for i := range off[r] {
			if math.Float32bits(off[r][i]) != math.Float32bits(on[r][i]) {
				t.Fatalf("result %d, value %d: %v in place, %v copied", r, i, on[r][i], off[r][i])
			}
		}
	}
}
