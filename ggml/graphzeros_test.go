//go:build ggml

package ggml

import "testing"

// ZEROS MADE BY THE GRAPH ARE THE ZEROS UPLOADED.
//
// MEMDOORLLM_GGML_GRAPH_ZEROS=1 makes a conv's zero tail a fill node, not a
// leaf: concatenated before a row as the short conv's window, it reads as the
// uploaded zeros do.
func TestZerosMadeByTheGraphAreTheZerosUploaded(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(2*5*6, 7), 2, 5, 6)
	window := func(on string) []float32 {
		t.Setenv("MEMDOORLLM_GGML_GRAPH_ZEROS", on)
		z := g.ZerosNode(2, 3, 6)
		if on == "1" && z == nil {
			t.Fatal("no zeros node")
		}
		if z == nil {
			z = g.FromFloats(make([]float32, 2*3*6), 2, 3, 6)
		}
		return g.Floats(g.Concat(z, x, 1))
	}
	leaf, node := window("0"), window("1")
	for i := range leaf {
		if leaf[i] != node[i] {
			t.Fatalf("element %d: node %g, leaf %g", i, node[i], leaf[i])
		}
	}
}
