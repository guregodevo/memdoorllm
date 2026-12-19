//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A graph of pointwise chains (a transposed input made contiguous, products
// broadcast over rows, SiLU, a sigmoid gate, a scale, adds, a cast to f16)
// gives the same bits with its regions fused into JIT kernels as without.
func TestTheFusedGraphGivesTheSameBits(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	const R, C = 40, 512
	xs, ys, zs := rnd(C*R, 71), rnd(C, 72), rnd(R*C, 73)
	run := func(fuse bool) ([]float32, []float32) {
		saved := jitFuseOn
		jitFuseOn = fuse
		defer func() { jitFuseOn = saved }()
		x := g.Transpose(g.FromFloats(xs, C, R), 1, 0) // [R, C], strided
		y := g.FromFloats(ys, 1, C)
		z := g.FromFloats(zs, R, C)
		h := g.Mul(g.SiLU(g.Mul(x, y)), g.Sigmoid(z))
		out := g.Add(g.ScalarMul(h, 0.0883883), z)
		half := g.Cast(g.Add(g.Exp(g.ScalarMul(z, -0.5)), out), engine.F16)
		// A step's protocol: what the model holds is pinned, the sweep
		// computes, the rest are temporaries a region may keep in registers.
		as(out).pin, as(half).pin = true, true // held, not computed yet (Pin computes now)
		g.Sweep()
		return g.Floats(out), g.Floats(half)
	}
	before := jitFuseRegions.Load()
	a1, a2 := run(false)
	if jitFuseRegions.Load() != before {
		t.Fatal("regions fused with the pass off")
	}
	b1, b2 := run(true)
	if jitFuseRegions.Load() == before {
		t.Fatal("no region fused")
	}
	t.Logf("%d regions fused", jitFuseRegions.Load()-before)
	for _, p := range []struct {
		name string
		a, b []float32
	}{{"f32", a1, b1}, {"f16", a2, b2}} {
		for i := range p.a {
			if math.Float32bits(p.a[i]) != math.Float32bits(p.b[i]) {
				t.Fatalf("%s %d: fused %v, unfused %v", p.name, i, p.b[i], p.a[i])
			}
		}
	}
}

// A region that ends in a copy into a buffer of its own (a result held
// while it is pending, MEMDOORLLM_MOVE_ROWS=1) writes there with the same
// bits, the buffer kept in the graph for the allocator.
func TestAFusedCopyIntoABufferGivesTheSameBits(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	saved := engine.MoveRows
	engine.MoveRows = true
	defer func() { engine.MoveRows = saved }()
	const R, C = 24, 384
	xs, zs := rnd(R*C, 81), rnd(R*C, 82)
	run := func(fuse bool) []float32 {
		savedFuse := jitFuseOn
		jitFuseOn = fuse
		defer func() { jitFuseOn = savedFuse }()
		x, z := g.FromFloats(xs, R, C), g.FromFloats(zs, R, C)
		out := g.Mul(g.SiLU(x), g.Sigmoid(z))
		g.Pin(out) // pending: copied into a buffer of its own at the flush
		g.Sweep()
		return g.Floats(out)
	}
	before := jitFuseRegions.Load()
	a := run(false)
	b := run(true)
	if jitFuseRegions.Load() == before {
		t.Fatal("no region fused")
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			t.Fatalf("%d: fused %v, unfused %v", i, b[i], a[i])
		}
	}
}
