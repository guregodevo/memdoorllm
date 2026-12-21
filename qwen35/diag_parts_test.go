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

// firstAlong is the first n along axis ax of vals shaped sh.
func firstAlong(vals []float32, sh []int, ax, n int) ([]float32, []int) {
	outer, inner := 1, 1
	for i := 0; i < ax; i++ {
		outer *= sh[i]
	}
	for i := ax + 1; i < len(sh); i++ {
		inner *= sh[i]
	}
	var out []float32
	for o := 0; o < outer; o++ {
		base := o * sh[ax] * inner
		out = append(out, vals[base:base+n*inner]...)
	}
	ns := append([]int(nil), sh...)
	ns[ax] = n
	return out, ns
}

// TestDiagWhichPartOfLayerOnePartsAlone: each part of layer 1 given the
// same input in both passes (the 2n pass's, its first n for the other).
func TestDiagWhichPartOfLayerOnePartsAlone(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S := len(ids)
	n := S / 2
	const L = 1
	axis := func(sh []int, k int) int {
		for a, d := range sh {
			if d == k {
				return a
			}
		}
		t.Fatalf("no axis of %d in %v", k, sh)
		return -1
	}
	type in struct {
		v  []float32
		sh []int
	}
	ins := map[string]in{}
	host := func(x engine.Tensor) in { return in{b.Floats(x), x.Shape()} }
	// The 2n pass, keeping each part's input.
	var h0 in
	m.hyperStreams(b, b.FromInt32(ids, S), S, 0, m.newCaches(), func(i int, h engine.Tensor) {
		if i == L-1 {
			h0 = host(h)
		}
	})
	l := m.Blocks[L]
	{
		caches := m.newCaches()
		h := b.FromFloats(h0.v, h0.sh...)
		h = l.ple.Forward(b, h, ids, []int{0}, false,
			[]*histCache{caches[m.hc.histAt[L]].(*histCache)}, []*LinearCache{caches[m.hc.tailAt[L]].(*LinearCache)}, nil)
		ins["mixHC"] = host(h)
		mix, inject := l.mixHC.Forward(b, h)
		ins["mixer"] = host(mix)
		h = l.mixHC.injectInto(b, h, m.hyperMixer(b, L, mix, caches, 0), inject)
		ins["ffnHC"] = host(h)
		mix, _ = l.ffnHC.Forward(b, h)
		ins["ffn"] = host(mix)
	}
	part := func(name string, k int) []float32 {
		x := ins[name]
		v, sh := x.v, x.sh
		if k != S {
			v, sh = firstAlong(v, sh, axis(sh, S), k)
		}
		caches := m.newCaches()
		t := b.FromFloats(v, sh...)
		var o engine.Tensor
		switch name {
		case "mixHC":
			o, _ = l.mixHC.Forward(b, t)
		case "mixer":
			o = m.hyperMixer(b, L, t, caches, 0)
		case "ffnHC":
			o, _ = l.ffnHC.Forward(b, t)
		case "ffn":
			o = l.hyperFFN(b, t)
		}
		ov, osh := b.Floats(o), o.Shape()
		if k == S {
			ov, _ = firstAlong(ov, osh, axis(osh, S), n)
		}
		return ov
	}
	for _, name := range []string{"mixHC", "mixer", "ffnHC", "ffn"} {
		a, p := part(name, n), part(name, S)
		d, sc := 0.0, 0.0
		for j := range a {
			d = math.Max(d, math.Abs(float64(a[j]-p[j])))
			sc = math.Max(sc, math.Abs(float64(p[j])))
		}
		t.Logf("%-6s alone off by %.3g of %.3g", name, d, sc)
	}
}

// TestDiagWhichOpOfThePLEParts: the PLE's steps, as its Forward takes
// them, on layer 0's output for a pass of n and of 2n.
func TestDiagWhichOpOfThePLEParts(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S := len(ids)
	n := S / 2
	p := m.Blocks[1].ple
	lo := engine.Backend(b).(engine.LoopOps)
	run := func(k int) map[string][]float32 {
		var h engine.Tensor
		m.hyperStreams(b, b.FromInt32(ids[:k], k), k, 0, m.newCaches(), func(i int, x engine.Tensor) {
			if i == 0 {
				h = b.FromFloats(b.Floats(x), x.Shape()...)
			}
		})
		caches := m.newCaches()
		vals, err := p.embed(ids[:k], []int{0}, false, []*histCache{caches[m.hc.histAt[1]].(*histCache)})
		if err != nil {
			t.Fatal(err)
		}
		emb := b.FromFloats(vals, 1, k, p.Dim)
		out := map[string][]float32{}
		keep := func(name string, x engine.Tensor) {
			out[name] = b.Floats(b.Slice(x, 1, 0, n))
		}
		keep("emb", emb)
		kp := p.KeyProj.Forward(b, emb)
		keep("keyproj", kp)
		key := b.Reshape(p.NormKey.Forward(b, kp), 1, k, p.HC, p.D)
		keep("key", key)
		value := p.ValueProj.Forward(b, emb)
		keep("value", value)
		query := b.Reshape(p.NormQuery.Forward(b, h), 1, k, p.HC, p.D)
		keep("query", query)
		g := b.ScalarMul(b.Mean(b.Cast(b.Mul(key, query), engine.F32), 3), sqrt32(float64(p.D)))
		keep("g", g)
		gate := b.Sigmoid(signedRoot(b, lo, g))
		keep("gate", gate)
		return out
	}
	a, q := run(n), run(S)
	for _, name := range []string{"emb", "keyproj", "key", "value", "query", "g", "gate"} {
		d, sc := 0.0, 0.0
		for j := range a[name] {
			d = math.Max(d, math.Abs(float64(a[name][j]-q[name][j])))
			sc = math.Max(sc, math.Abs(float64(q[name][j])))
		}
		t.Logf("%-8s off by %.3g of %.3g", name, d, sc)
	}
	t.Logf("emb %d, keyproj weight %v", p.Dim, p.KeyProj)
}
