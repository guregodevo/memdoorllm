//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// TestDiagWhereAPassOfMoreTokensParts: the first n tokens read alone
// against the same n inside a pass of 2n, layer by layer (#497).
func TestDiagWhereAPassOfMoreTokensParts(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S := len(ids)
	n := S / 2
	run := func(k int) map[int][]float32 {
		out := map[int][]float32{}
		m.hyperStreams(b, b.FromInt32(ids[:k], k), k, 0, m.newCaches(), func(i int, h engine.Tensor) {
			sh := h.Shape()
			ax := -1
			for a, d := range sh {
				if d == k {
					ax = a
				}
			}
			if ax < 0 {
				t.Fatalf("layer %d: no axis of %d in %v", i, k, sh)
			}
			out[i] = b.Floats(b.Slice(h, ax, 0, n))
		})
		return out
	}
	alone, inPass := run(n), run(S)
	first := -2
	for i := -1; i < len(m.Blocks); i++ {
		a, p := alone[i], inPass[i]
		d, sc := 0.0, 0.0
		for j := range a {
			d = math.Max(d, math.Abs(float64(a[j]-p[j])))
			sc = math.Max(sc, math.Abs(float64(p[j])))
		}
		kind := "?"
		if i >= 0 {
			kind = blockKind(m, i)
		}
		t.Logf("layer %2d %-10s off by %.3g of %.3g", i, kind, d, sc)
		if d > 0 && first == -2 {
			first = i
		}
	}
	t.Logf("first layer that parts: %d", first)
}

func blockKind(m *Model, i int) string {
	l := m.Blocks[i]
	s := "attn"
	if l.Linear != nil {
		s = "deltanet"
	}
	if l.indexed != nil {
		s = "indexed"
	}
	if l.Experts != nil {
		s += "+moe"
	}
	if l.ple != nil {
		s += "+ple"
	}
	return s
}
