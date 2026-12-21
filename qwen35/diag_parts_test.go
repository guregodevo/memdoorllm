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

// TestDiagWhereLayerOneParts: layer 1's parts one at a time, from layer
// 0's output (the same bits for a pass of n and of 2n) as a fresh input.
func TestDiagWhereLayerOneParts(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S := len(ids)
	n := S / 2
	const L = 1
	run := func(k int) map[string][]float32 {
		caches := m.newCaches()
		var h0 []float32
		var sh []int
		m.hyperStreams(b, b.FromInt32(ids[:k], k), k, 0, m.newCaches(), func(i int, h engine.Tensor) {
			if i == L-1 {
				h0, sh = b.Floats(h), h.Shape()
			}
		})
		out := map[string][]float32{}
		ax := -1
		for a, d := range sh {
			if d == k {
				ax = a
			}
		}
		keep := func(name string, x engine.Tensor) {
			xs := x.Shape()
			a := -1
			for j, d := range xs {
				if d == k {
					a = j
				}
			}
			if a < 0 {
				t.Fatalf("%s: no axis of %d in %v", name, k, xs)
			}
			out[name] = b.Floats(b.Slice(x, a, 0, n))
		}
		_ = ax
		l := m.Blocks[L]
		h := b.FromFloats(h0, sh...)
		h = l.ple.Forward(b, h, ids[:k], []int{0}, false,
			[]*histCache{caches[m.hc.histAt[L]].(*histCache)}, []*LinearCache{caches[m.hc.tailAt[L]].(*LinearCache)}, nil)
		keep("1 ple", h)
		mix, inject := l.mixHC.Forward(b, h)
		keep("2 mixHC", mix)
		mo := m.hyperMixer(b, L, mix, caches, 0)
		keep("3 mixer", mo)
		h = l.mixHC.injectInto(b, h, mo, inject)
		keep("4 after mixer", h)
		mix, inject = l.ffnHC.Forward(b, h)
		keep("5 ffnHC", mix)
		fo := l.hyperFFN(b, mix)
		keep("6 ffn", fo)
		keep("7 out", l.ffnHC.injectInto(b, h, fo, inject))
		return out
	}
	alone, inPass := run(n), run(S)
	for _, name := range []string{"1 ple", "2 mixHC", "3 mixer", "4 after mixer", "5 ffnHC", "6 ffn", "7 out"} {
		a, p := alone[name], inPass[name]
		d, sc := 0.0, 0.0
		for j := range a {
			d = math.Max(d, math.Abs(float64(a[j]-p[j])))
			sc = math.Max(sc, math.Abs(float64(p[j])))
		}
		t.Logf("%-14s off by %.3g of %.3g", name, d, sc)
	}
}
