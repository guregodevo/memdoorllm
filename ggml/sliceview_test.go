//go:build ggml

package ggml

import (
	"testing"
)

// A CUT OF A RESULT'S LAST AXIS READ AS A VIEW IS THE CUT COPIED.
//
// MEMDOORLLM_GGML_SLICE_VIEWS=1: SliceView of a joint projection's output
// stays a strided view, and a reshape that splits its rows into heads is a
// view too. Read by a norm over the heads and a multiply, as attention
// reads its q and gate, they give what Slice's copy gives.
func TestASliceViewIsTheSliceCopied(t *testing.T) {
	const L, H, D, other = 7, 3, 16, 10
	t.Setenv("MEMDOORLLM_GGML_SLICE_VIEWS", "1")
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(L*(H*D+other), 81), 1, L, H*D+other)
	run := func(view bool) ([]float32, []float32) {
		y := g.Mul(x, g.FromFloats([]float32{2}, 1)) // a result, not a leaf
		var q, gate = g.Slice(y, 2, other, other+H*D), g.Slice(y, 2, 0, H*D)
		if view {
			q, gate = g.SliceView(y, 2, other, other+H*D), g.SliceView(y, 2, 0, H*D)
			if q == nil || gate == nil {
				t.Fatal("no view")
			}
		}
		heads := g.L2Unit(g.Reshape(q, 1, L, H, D), 1)
		return g.Floats(heads), g.Floats(g.Mul(gate, g.Sigmoid(gate)))
	}
	c1, c2 := run(false)
	v1, v2 := run(true)
	diffOK(t, "the heads' norm", 1e-6, v1, c1)
	diffOK(t, "the gate", 1e-6, v2, c2)
}

// A RESHAPE IS A VIEW WHERE THE STRIDES ALLOW IT, AS NUMPY'S.
func TestViewStridesAreNumpys(t *testing.T) {
	for _, c := range []struct {
		name      string
		ne, nb, m [4]int64
		want      [4]int64
		ok        bool
	}{
		{"a cut row split into heads", [4]int64{48, 7, 1, 1}, [4]int64{4, 232, 1624, 1624}, [4]int64{16, 3, 7, 1}, [4]int64{4, 64, 232, 1624}, true},
		{"a pick's axis of one dropped", [4]int64{8, 1, 5, 1}, [4]int64{4, 32, 96, 480}, [4]int64{8, 5, 1, 1}, [4]int64{4, 96, 480, 480}, true},
		{"strided rows merged", [4]int64{8, 5, 1, 1}, [4]int64{4, 96, 480, 480}, [4]int64{40, 1, 1, 1}, [4]int64{}, false},
		{"a strided element", [4]int64{8, 5, 1, 1}, [4]int64{12, 96, 480, 480}, [4]int64{8, 5, 1, 1}, [4]int64{}, false},
	} {
		got, ok := viewStrides(c.ne, c.nb, c.m, 4)
		if ok != c.ok || (ok && got != c.want) {
			t.Errorf("%s: %v %v, want %v %v", c.name, got, ok, c.want, c.ok)
		}
	}
}
