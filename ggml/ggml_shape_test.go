//go:build ggml

package ggml

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// The q_proj of Qwen3-0.6B: [2048, 1024] affine 4-bit against 13 tokens in
// a 3-D batch, the first quantized matmul of a real forward. On the CPU the
// weight goes Q4_K in the repack buffer, quantized again from the affine
// values (within Q4_K's rounding: random scales, a different one every 64
// values, are its worst case); with the repack off it is Q4_1, the same
// blocks as the source.
func TestQuantMatmulAtModelShape(t *testing.T) {
	for _, tc := range []struct {
		name   string
		repack bool
		typ    int
		tol    float64
	}{{"Q4_K", true, 12, 3e-2}, {"Q4_1", false, 3, 1.5e-2}} {
		g := New()
		if !tc.repack {
			g.repack = nil
		} else if g.repack == nil {
			g.Close()
			continue
		}
		c := cpu.New()
		const out, in, gs, bits = 2048, 1024, 64, 4
		P, G := in*bits/32, in/gs
		raw := rndPackedU32(out*P, 1)
		sc, bi := rnd(out*G, 2), rnd(out*G, 3)
		x := rnd(1*13*in, 4)
		gW, cW := g.FromRaw(engine.U32, raw, out, P), c.FromRaw(engine.U32, raw, out, P)
		gS, gB := g.Cast(g.FromFloats(sc, out, G), engine.F16), g.Cast(g.FromFloats(bi, out, G), engine.F16)
		cS, cB := c.FromFloats(sc, out, G), c.FromFloats(bi, out, G)
		relOK(t, "QuantMatmul(M=13, 3-D) on "+tc.name, tc.tol,
			g.Floats(g.QuantMatmul(g.FromFloats(x, 1, 13, in), gW, gS, gB, true, gs, bits)),
			c.Floats(c.QuantMatmul(c.FromFloats(x, 1, 13, in), cW, cS, cB, true, gs, bits)))
		x1 := rnd(in, 5)
		relOK(t, "QuantMatmul(M=1, 3-D) on "+tc.name, tc.tol,
			g.Floats(g.QuantMatmul(g.FromFloats(x1, 1, 1, in), gW, gS, gB, true, gs, bits)),
			c.Floats(c.QuantMatmul(c.FromFloats(x1, 1, 1, in), cW, cS, cB, true, gs, bits)))
		if typ := int(gW.(*tensor).q4.t._type); typ != tc.typ {
			t.Errorf("the weight is type %d, want %d (%s)", typ, tc.typ, tc.name)
		}
		g.Close()
	}
}

// The MoE gather: a stack of E experts, K picked per token by global id,
// the gate/up shape (one input vector per token shared by the K slots) and
// the down shape (one vector per slot). Against the CPU backend's gather.
func TestGatherQuantMatmulMatchesCPU(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	const E, out, in, gs, K, seq = 4, 8, 128, 64, 2, 3
	ids := []int32{0, 3, 1, 2, 3, 0} // [1, seq, K]
	gI, cI := g.FromInt32(ids, 1, seq, K), c.FromInt32(ids, 1, seq, K)
	x := rnd(seq*in, 34)
	xk := rnd(seq*K*in, 35)
	for _, bits := range []int{4, 2} {
		P, G := in*bits/32, in/gs
		raw := rndPackedU32(E*out*P, 31)
		sc, bi := rnd(E*out*G, 32), rnd(E*out*G, 33)
		gW, cW := g.FromRaw(engine.U32, raw, E, out, P), c.FromRaw(engine.U32, raw, E, out, P)
		gS, gB := g.FromFloats(sc, E, out, G), g.FromFloats(bi, E, out, G)
		cS, cB := c.FromFloats(sc, E, out, G), c.FromFloats(bi, E, out, G)
		at := fmt.Sprintf(" (%d bits)", bits)
		relOK(t, "gather, one vector per token (gate/up)"+at, 1.5e-2,
			g.Floats(g.GatherQuantMatmul(g.FromFloats(x, 1, seq, 1, 1, in), gW, gS, gB, gI, true, gs, bits)),
			c.Floats(c.GatherQuantMatmul(c.FromFloats(x, 1, seq, 1, 1, in), cW, cS, cB, cI, true, gs, bits)))
		relOK(t, "gather, one vector per slot (down)"+at, 1.5e-2,
			g.Floats(g.GatherQuantMatmul(g.FromFloats(xk, 1, seq, K, 1, in), gW, gS, gB, gI, true, gs, bits)),
			c.Floats(c.GatherQuantMatmul(c.FromFloats(xk, 1, seq, K, 1, in), cW, cS, cB, cI, true, gs, bits)))
		if got := g.GatherQuantMatmul(g.FromFloats(x, 1, seq, 1, 1, in), gW, gS, gB, gI, true, gs, bits).Shape(); fmt.Sprint(got) != fmt.Sprint([]int{1, seq, K, 1, out}) {
			t.Fatalf("%d bits: shape [lead…, K, 1, out]: %v", bits, got)
		}
	}
}

// The MoE gather over dense weights (an fp8 checkpoint's experts decoded to
// bf16 at load, DeepSeek V3 as published): one vector a token for gate/up,
// one a slot for down, against the CPU backend's gather.
func TestGatherDenseMatmulMatchesCPU(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	const E, out, in, K, seq = 4, 8, 32, 2, 3
	w := rnd(E*out*in, 51)
	ids := []int32{0, 3, 1, 2, 3, 0} // [1, seq, K]
	gW, cW := g.FromFloats(w, E, out, in), c.FromFloats(w, E, out, in)
	gI, cI := g.FromInt32(ids, 1, seq, K), c.FromInt32(ids, 1, seq, K)
	x := rnd(seq*in, 52)
	relOK(t, "dense gather, one vector per token (gate/up)", 1e-5,
		g.Floats(g.GatherDenseMatmul(g.FromFloats(x, 1, seq, 1, 1, in), gW, gI)),
		c.Floats(c.GatherDenseMatmul(c.FromFloats(x, 1, seq, 1, 1, in), cW, cI)))
	xk := rnd(seq*K*in, 53)
	relOK(t, "dense gather, one vector per slot (down)", 1e-5,
		g.Floats(g.GatherDenseMatmul(g.FromFloats(xk, 1, seq, K, 1, in), gW, gI)),
		c.Floats(c.GatherDenseMatmul(c.FromFloats(xk, 1, seq, K, 1, in), cW, cI)))
	if got := g.GatherDenseMatmul(g.FromFloats(x, 1, seq, 1, 1, in), gW, gI).Shape(); fmt.Sprint(got) != fmt.Sprint([]int{1, seq, K, 1, out}) {
		t.Fatalf("shape [lead…, K, 1, out]: %v", got)
	}
}

// An 8-bit affine weight (the MoE routers) has no ggml block type: it goes
// to the device as f16 and must still match the oracle.
func TestEightBitWeightsMatchCPU(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	const out, in, gs, bits = 16, 128, 64, 8
	P, G := in*bits/32, in/gs
	raw := rndPackedU32(out*P, 41)
	sc, bi := rnd(out*G, 42), rnd(out*G, 43)
	x := rnd(3*in, 44)
	gW, cW := g.FromRaw(engine.U32, raw, out, P), c.FromRaw(engine.U32, raw, out, P)
	gS, gB := g.FromFloats(sc, out, G), g.FromFloats(bi, out, G)
	cS, cB := c.FromFloats(sc, out, G), c.FromFloats(bi, out, G)
	relOK(t, "QuantMatmul 8-bit (f16 on the device)", 5e-3,
		g.Floats(g.QuantMatmul(g.FromFloats(x, 1, 3, in), gW, gS, gB, true, gs, bits)),
		c.Floats(c.QuantMatmul(c.FromFloats(x, 1, 3, in), cW, cS, cB, true, gs, bits)))
}

// The MoE block as moeApply runs it, at the 30B's widths: gate and up
// gathers on one token, SiLU, the product, the down gather, the weighted
// mean. Against the CPU backend, so a device's kernels are tested too.
func TestMoEBlockMatchesCPU(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	t.Log(g.Version())
	const E, hidden, inter, gs, bits, K = 16, 2048, 768, 64, 4, 8
	mk := func(rows, in int, seed int64) (engine.Tensor, engine.Tensor, engine.Tensor, engine.Tensor, engine.Tensor, engine.Tensor) {
		P, G := in*bits/32, in/gs
		raw := rndPackedU32(E*rows*P, seed)
		sc, bi := rnd(E*rows*G, seed+1), rnd(E*rows*G, seed+2)
		return g.FromRaw(engine.U32, raw, E, rows, P), g.FromFloats(sc, E, rows, G), g.FromFloats(bi, E, rows, G),
			c.FromRaw(engine.U32, raw, E, rows, P), c.FromFloats(sc, E, rows, G), c.FromFloats(bi, E, rows, G)
	}
	gGW, gGS, gGB, cGW, cGS, cGB := mk(inter, hidden, 51) // gate: hidden -> inter
	gUW, gUS, gUB, cUW, cUS, cUB := mk(inter, hidden, 61) // up
	gDW, gDS, gDB, cDW, cDS, cDB := mk(hidden, inter, 71) // down: inter -> hidden
	ids := []int32{3, 0, 15, 7, 9, 1, 12, 5}
	scores := []float32{0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05}
	x := rnd(hidden, 81)
	run := func(b engine.Backend, w, s, bb, uw, us, ub, dw, ds, db engine.Tensor) []float32 {
		xe := b.FromFloats(x, 1, 1, 1, 1, hidden)
		ri := b.FromInt32(ids, 1, 1, K)
		gt := b.GatherQuantMatmul(xe, w, s, bb, ri, true, gs, bits)
		ut := b.GatherQuantMatmul(xe, uw, us, ub, ri, true, gs, bits)
		hh := b.Mul(b.SiLU(gt), ut)
		d := b.GatherQuantMatmul(hh, dw, ds, db, ri, true, gs, bits)
		d2 := b.Reshape(d, 1, 1, K, hidden)
		sc := b.FromFloats(scores, 1, 1, K, 1)
		return b.Floats(b.ScalarMul(b.Mean(b.Mul(d2, sc), 2), float32(K)))
	}
	got := run(g, gGW, gGS, gGB, gUW, gUS, gUB, gDW, gDS, gDB)
	want := run(c, cGW, cGS, cGB, cUW, cUS, cUB, cDW, cDS, cDB)
	bad := 0
	for _, v := range got {
		if v != v || v > 1e30 || v < -1e30 {
			bad++
		}
	}
	if bad > 0 {
		t.Fatalf("%d of %d NaN/Inf in the MoE block output on %s", bad, len(got), g.Version())
	}
	relOK(t, "MoE block (gate, up, SiLU, product, down, weighted mean)", 3e-2, got, want)
}

// An input with a channel past 2,000 (Qwen3's attention outputs have them)
// overflows ggml's q8_1 block sum on a Q4_1 weight; the weight that meets
// such an input is kept as Q8_0 and must still match the oracle.
func TestAnOutlierInputKeepsTheWeightExact(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	const out, in, gs, bits = 32, 512, 64, 4
	P, G := in*bits/32, in/gs
	raw := rndPackedU32(out*P, 91)
	sc, bi := rnd(out*G, 92), rnd(out*G, 93)
	x := rnd(in, 94)
	x[37] = 5000 // one outlier channel
	gW, cW := g.FromRaw(engine.U32, raw, out, P), c.FromRaw(engine.U32, raw, out, P)
	gS, gB := g.FromFloats(sc, out, G), g.FromFloats(bi, out, G)
	cS, cB := c.FromFloats(sc, out, G), c.FromFloats(bi, out, G)
	got := g.Floats(g.QuantMatmul(g.FromFloats(x, 1, 1, in), gW, gS, gB, true, gs, bits))
	for _, v := range got {
		if v != v {
			t.Fatal("NaN in the output: the q8_1 overflow")
		}
	}
	relOK(t, "QuantMatmul with an outlier input (Q8_0 weight)", 1e-2, got,
		c.Floats(c.QuantMatmul(c.FromFloats(x, 1, 1, in), cW, cS, cB, true, gs, bits)))
	if gW.(*tensor).q4.t._type != 8 { // GGML_TYPE_Q8_0
		t.Fatalf("the weight that met the outlier is Q8_0, got type %d", int(gW.(*tensor).q4.t._type))
	}
}

// A pinned result leaves its batch (its own buffer, the same values) and
// is still right in a later graph after the batch's other results are
// swept.
func TestPinnedResultsLeaveTheirBatch(t *testing.T) {
	g := New()
	defer g.Close()
	a := g.FromFloats(rnd(64, 101), 8, 8)
	sq := g.Mul(a, a) // a result in a batch, with others
	tmp := g.SiLU(a)  // the same batch
	g.Eval(sq, tmp)
	want := g.Floats(sq)
	g.Pin(sq)
	if x := sq.(*tensor); x.grp != nil || x.buf == nil {
		t.Fatalf("pinned: own buffer, no batch: grp=%v buf=%v", x.grp, x.buf)
	}
	g.Sweep() // frees tmp and the batch
	got := g.Floats(g.Add(sq, g.FromFloats(make([]float32, 64), 8, 8)))
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("value %d changed after the batch was swept: %v vs %v", i, got[i], want[i])
		}
	}
}

// The KV cache is f16: attention over f16 keys and values, concatenated as
// the cache grows, matches the oracle's f32 within f16's precision.
func TestAttentionOverAnF16Cache(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	q, k1, v1, k2, v2 := rnd(1*4*1*8, 111), rnd(1*2*5*8, 112), rnd(1*2*5*8, 113), rnd(1*2*1*8, 114), rnd(1*2*1*8, 115)
	scale := float32(1.0 / math.Sqrt(8))
	gk := g.Concat(g.Cast(g.FromFloats(k1, 1, 2, 5, 8), engine.F16), g.Cast(g.FromFloats(k2, 1, 2, 1, 8), engine.F16), 2)
	gv := g.Concat(g.Cast(g.FromFloats(v1, 1, 2, 5, 8), engine.F16), g.Cast(g.FromFloats(v2, 1, 2, 1, 8), engine.F16), 2)
	if gk.(*tensor).dt != engine.F16 || fmt.Sprint(gk.Shape()) != "[1 2 6 8]" {
		t.Fatalf("the concatenated cache stays f16 and grows: %v %v", gk.(*tensor).dt, gk.Shape())
	}
	ck := c.Concat(c.FromFloats(k1, 1, 2, 5, 8), c.FromFloats(k2, 1, 2, 1, 8), 2)
	cv := c.Concat(c.FromFloats(v1, 1, 2, 5, 8), c.FromFloats(v2, 1, 2, 1, 8), 2)
	diffOK(t, "SDPA over an f16 cache (decode, GQA)", 5e-3,
		g.Floats(g.SDPA(g.FromFloats(q, 1, 4, 1, 8), gk, gv, scale, true)),
		c.Floats(c.SDPA(c.FromFloats(q, 1, 4, 1, 8), ck, cv, scale, true)))
	// Truncate slices the cache; it stays f16.
	if s := g.Slice(gk, 2, 0, 3); s.(*tensor).dt != engine.F16 || fmt.Sprint(s.Shape()) != "[1 2 3 8]" {
		t.Fatalf("a sliced cache stays f16: %v %v", s.(*tensor).dt, s.Shape())
	}
}

// The cache grows a token at a time past its spare room, is truncated and
// grown again, and reads back exactly what the oracle's concatenations hold.
func TestTheCacheGrowsInPlace(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	var gk, ck engine.Tensor
	for i := 0; i < cacheGrow+40; i++ {
		step := rnd(1*2*1*8, int64(1000+i))
		gs, cs := g.Cast(g.FromFloats(step, 1, 2, 1, 8), engine.F16), c.FromFloats(step, 1, 2, 1, 8)
		if gk == nil {
			gk, ck = gs, cs
			continue
		}
		gk, ck = g.Concat(gk, gs, 2), c.Concat(ck, cs, 2)
		if i%97 == 0 {
			g.Pin(gk)
			g.Eval(gk)
			g.Sweep()
			g.Unpin(gk)
		}
	}
	if fmt.Sprint(gk.Shape()) != fmt.Sprint(ck.Shape()) {
		t.Fatalf("shapes: %v vs %v", gk.Shape(), ck.Shape())
	}
	diffOK(t, "cache after growth past its room", 2e-3, g.Floats(gk), c.Floats(ck))
	// Truncate, then append: a copy, a new buffer, the same values.
	gk, ck = g.Slice(gk, 2, 0, 100), c.Slice(ck, 2, 0, 100)
	more := rnd(1*2*3*8, 5000)
	gk, ck = g.Concat(gk, g.Cast(g.FromFloats(more, 1, 2, 3, 8), engine.F16), 2), c.Concat(ck, c.FromFloats(more, 1, 2, 3, 8), 2)
	diffOK(t, "cache after truncate and append", 2e-3, g.Floats(gk), c.Floats(ck))
	if gk.(*tensor).grp == nil || gk.(*tensor).grp.base == nil || gk.(*tensor).cacheLen != 103 {
		t.Fatalf("a cache view with its buffer: %+v", gk.(*tensor))
	}
}

// TestTemporariesShareTheBatch: a chain of ops whose intermediates the
// model drops gets a batch the size of what is held, not of every result.
// 200 results of 1 MiB each, only the last one held: the batch is a few
// MiB, where it was 200 before the flush asked the collector (2026-10-26,
// the 27B hybrid's prefill on an L4).
func TestTemporariesShareTheBatch(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(512*512, 40), 512, 512) // 1 MiB
	y := x
	for i := 0; i < 200; i++ {
		y = g.SiLU(y) // each result a temporary once the next is recorded
	}
	got := g.Floats(y)
	if len(got) != 512*512 {
		t.Fatalf("%d values", len(got))
	}
	t.Logf("batch: %d results, %d held, %.1f MiB on the device", g.lastBatch.results, g.lastBatch.held, float64(g.lastBatch.bytes)/(1<<20))
	if g.lastBatch.held > 8 {
		t.Errorf("%d results held of %d: the dropped temporaries were kept", g.lastBatch.held, g.lastBatch.results)
	}
	if g.lastBatch.bytes > 16<<20 {
		t.Errorf("the batch took %.1f MiB for 1 MiB of held results", float64(g.lastBatch.bytes)/(1<<20))
	}
}

// TestADroppedChainKeepsItsLeaf: the model drops every link of a chain but
// the last, the collector runs before the flush (reuseAbove 0), and the
// leaf at the bottom must still be there when the graph reads it: a node
// inherits a pending input's dependencies. Without that the 27B's load
// freed a weight under the graph and died in ggml_build_forward_expand.
func TestADroppedChainKeepsItsLeaf(t *testing.T) {
	g := New()
	defer g.Close()
	c := cpu.New()
	saved := reuseAbove
	reuseAbove = 0
	defer func() { reuseAbove = saved }()
	data := rnd(64*64, 41)
	chain := func(b engine.Backend) engine.Tensor {
		y := b.SiLU(b.FromFloats(data, 64, 64)) // the leaf is held by nothing but the chain
		for i := 0; i < 5; i++ {
			y = b.SiLU(y)
		}
		return y
	}
	y := chain(g)
	runtime.GC()
	runtime.GC()
	diffOK(t, "dropped chain", 2e-3, g.Floats(y), c.Floats(chain(c)))
	t.Logf("batch: %d results, %d held", g.lastBatch.results, g.lastBatch.held)
}

// TestAResidualChainHoldsItsAncestryOnce: h = h + silu(h) sixty times, every
// link dropped but the last; the two inputs of each Add share their ancestry,
// and a holder that copied lists doubled per layer (64 GB of host memory on
// the 27B's prefill, 2026-10-26). By reference it is linear and instant.
func TestAResidualChainHoldsItsAncestryOnce(t *testing.T) {
	g := New()
	defer g.Close()
	saved := reuseAbove
	reuseAbove = 0
	defer func() { reuseAbove = saved }()
	start := time.Now()
	h := g.SiLU(g.FromFloats(rnd(32*32, 42), 32, 32))
	for i := 0; i < 60; i++ {
		h = g.Add(h, g.SiLU(h))
	}
	runtime.GC()
	out := g.Floats(h)
	if len(out) != 32*32 || time.Since(start) > 5*time.Second {
		t.Fatalf("%d values in %s", len(out), time.Since(start))
	}
	t.Logf("60 residual links in %s; batch: %d results, %d held", time.Since(start).Round(time.Millisecond), g.lastBatch.results, g.lastBatch.held)
}

// An MLX row (codes 0..15, a positive scale and a negative bias per group of
// 64) packed to Q4_K comes back through ggml's own dequantization within
// Q4_K's rounding: the 6-bit scales and mins are the only loss.
func TestPackQ4KKeepsAnAffineRow(t *testing.T) {
	const in, gs = 1024, 64
	codes, sc, bi := rndPackedU32(in/8, 7), rnd(in/gs, 8), rnd(in/gs, 9)
	row := make([]float32, in)
	var span float64
	for g := range sc {
		sc[g] = 0.002 + float32(math.Abs(float64(sc[g])))*0.01
		bi[g] = -8 * sc[g] * (1 + bi[g]*0.2)
		span = math.Max(span, float64(15*sc[g]))
	}
	for e := range row {
		q := (binary.LittleEndian.Uint32(codes[4*(e/8):]) >> uint((e%8)*4)) & 0xF
		row[e] = float32(q)*sc[e/gs] + bi[e/gs]
	}
	words := make([]int32, in/8)
	for i := range words {
		words[i] = int32(binary.LittleEndian.Uint32(codes[4*i:]))
	}
	raw := make([]byte, in/256*q4KBlock)
	packQ4KRow(words, sc, bi, gs, raw)
	worst := 0.0
	for i, v := range unpackQ4K(raw, in) {
		worst = math.Max(worst, math.Abs(float64(v-row[i])))
	}
	if worst > span/30 {
		t.Fatalf("worst |Q4_K - source| %.4g, more than a 30th of the widest group's range %.4g", worst, span)
	}
	t.Logf("worst |Q4_K - source| %.4g against a widest range of %.4g", worst, span)
}

// TestADecodeStepIsOneGraph: a step of about 2,600 results, the size of a
// Qwen3.8-27B decode step, is computed as one graph. At 512 results a flush
// it was six, each a blocking compute (13.5 against 17.5 tok/s on an A6000,
// 2026-11-24).
func TestADecodeStepIsOneGraph(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(64, 41), 8, 8)
	y := x
	for i := 0; i < 2600; i++ {
		y = g.SiLU(y)
	}
	g.Eval(y)
	if g.lastBatch.results != 2600 {
		t.Fatalf("the last graph computed %d results of 2600: the step was split", g.lastBatch.results)
	}
}

// A FLUSH WITH NO ROOM LEAVES THE BACKEND USABLE.
//
// A layout that fails as on a full device, and again after the device is
// given back what nothing holds, panics, through a readback and through a
// recording that fills a flush; the server recovers the panic, and the
// backend's next call must not wait forever on the lock the panic left.
func TestAFlushWithNoRoomLeavesTheBackendUsable(t *testing.T) {
	g := New()
	defer g.Close()
	defer func() { failAllocs = 0 }()
	noRoom := func(name string, f func()) {
		t.Helper()
		failAllocs = 1 + reclaimRounds // the first layout and the one after each round
		got := make(chan any)
		go func() {
			defer func() { got <- recover() }()
			f()
		}()
		select {
		case r := <-got:
			if r == nil || !strings.Contains(fmt.Sprint(r), "no room on the device") {
				t.Errorf("%s: %v, want the no-room panic", name, r)
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("%s waits on the lock an earlier panic left", name)
		}
	}
	usable := func(name string) {
		t.Helper()
		done := make(chan []float32)
		go func() { done <- g.Floats(g.SiLU(g.FromFloats(rnd(4, 3), 4))) }()
		select {
		case v := <-done:
			if len(v) != 4 {
				t.Errorf("after %s: %d values", name, len(v))
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("after %s the backend's next call waits on its lock", name)
		}
	}
	x := g.FromFloats(rnd(64, 1), 8, 8)
	g.Pin(x)
	noRoom("a readback", func() { g.Floats(g.SiLU(x)) })
	usable("a readback")
	noRoom("a full recording", func() {
		y := x
		for i := 0; i <= flushEvery; i++ {
			y = g.SiLU(y)
		}
	})
	usable("a full recording")
}

// A FLUSH THAT FINDS NO ROOM ONCE IS COMPUTED AFTER THE DEVICE IS GIVEN
// BACK WHAT NOTHING HOLDS.
//
// A layout that fails once (a full device) is tried again after a
// collection and the pool of freed buffers emptied, and gives the values a
// flush with room gives.
func TestAFlushThatFindsNoRoomOnceIsComputedAfterAReclaim(t *testing.T) {
	g := New()
	defer g.Close()
	defer func() { failAllocs = 0 }()
	in := rnd(64, 5)
	want := g.Floats(g.SiLU(g.FromFloats(in, 8, 8)))
	for range 8 { // results nothing holds, their buffers to give back
		g.Floats(g.Add(g.FromFloats(rnd(4096, 6), 4096), g.FromFloats(rnd(4096, 7), 4096)))
	}
	failAllocs = 1
	got := g.Floats(g.SiLU(g.FromFloats(in, 8, 8)))
	if failAllocs != 0 {
		t.Fatalf("the failing layout was not tried")
	}
	diffOK(t, "SiLU after a reclaim", 0, got, want)
}

// An 8-bit weight stays 8 bits on the device: its codes as Q8_0 and one
// offset a group, against the CPU backend's affine product. With
// MEMDOORLLM_GGML_AFFINE8=0 it is the f16 copy, as before.
func TestAn8BitWeightStays8Bits(t *testing.T) {
	const out, in, gs, bits = 2048, 1024, 64, 8
	P, G := in*bits/32, in/gs
	raw := rndPackedU32(out*P, 1)
	sc, bi := rnd(out*G, 2), rnd(out*G, 3)
	for _, tc := range []struct {
		name string
		on   bool
		typ  int
		tol  float64
	}{{"Q8_0 and offsets", true, 8, 1.5e-2}, {"f16", false, 1, 1e-2}} {
		was, always := affine8On, affine8Always
		affine8On, affine8Always = tc.on, tc.on
		g, c := New(), cpu.New()
		gW, cW := g.FromRaw(engine.U32, raw, out, P), c.FromRaw(engine.U32, raw, out, P)
		gS, gB := g.Cast(g.FromFloats(sc, out, G), engine.F16), g.Cast(g.FromFloats(bi, out, G), engine.F16)
		// The CPU reads the scales and biases the device holds: f16 values.
		cS, cB := c.FromFloats(g.Floats(gS), out, G), c.FromFloats(g.Floats(gB), out, G)
		for _, m := range []int{13, 1} {
			x := rnd(m*in, int64(4+m))
			relOK(t, fmt.Sprintf("QuantMatmul(M=%d) on %s", m, tc.name), tc.tol,
				g.Floats(g.QuantMatmul(g.FromFloats(x, 1, m, in), gW, gS, gB, true, gs, bits)),
				c.Floats(c.QuantMatmul(c.FromFloats(x, 1, m, in), cW, cS, cB, true, gs, bits)))
		}
		// A second weight on the same input reads the sums the first made.
		gW2, cW2 := g.FromRaw(engine.U32, rndPackedU32(out*P, 9), out, P), c.FromRaw(engine.U32, rndPackedU32(out*P, 9), out, P)
		x := rnd(3*in, 11)
		gx := g.FromFloats(x, 1, 3, in)
		y1 := g.QuantMatmul(gx, gW, gS, gB, true, gs, bits)
		first := gx.(*tensor).sums
		y2 := g.QuantMatmul(gx, gW2, gS, gB, true, gs, bits)
		if tc.on && (first == nil || gx.(*tensor).sums != first) {
			t.Errorf("%s: two weights on one input did not share its extended input", tc.name)
		}
		relOK(t, "the first of two weights on one input, "+tc.name, tc.tol, g.Floats(y1), c.Floats(c.QuantMatmul(c.FromFloats(x, 1, 3, in), cW, cS, cB, true, gs, bits)))
		relOK(t, "the second of two weights on one input, "+tc.name, tc.tol, g.Floats(y2), c.Floats(c.QuantMatmul(c.FromFloats(x, 1, 3, in), cW2, cS, cB, true, gs, bits)))
		q := gW.(*tensor).q4
		if typ := int(q.t._type); typ != tc.typ {
			t.Errorf("%s: the weight is type %d, want %d", tc.name, typ, tc.typ)
		}
		if (q.offCols > 0) != tc.on {
			t.Errorf("%s: %d offset columns, on: %v", tc.name, q.offCols, tc.on)
		}
		g.Close()
		affine8On, affine8Always = was, always
	}
}

// An 8-bit weight is kept as affine8 by the input it first multiplies: on
// an input of like magnitudes its product is within affine8Bound of the
// exact one; an outlier among the inputs, on a channel the weight reads
// little, makes the 8-bit rounding of the others in its block coarse, and
// the weight is kept as f16.
func TestAn8BitWeightsFormIsItsFirstInputs(t *testing.T) {
	const out, in, gs, bits = 256, 4096, 64, 8
	P, G := in*bits/32, in/gs
	sc := rnd(out*G, 2)
	for i := range sc {
		sc[i] = 0.01 + 0.002*sc[i]
	}
	bi := make([]float32, out*G)
	for i := range bi {
		bi[i] = -128 * sc[i] // centred groups
	}
	const spike = 7
	raw := rndPackedU32(out*P, 1)
	for r := 0; r < out; r++ {
		raw[(r*P+spike/4)*4+spike%4] = 128 // the channel reads nothing
	}
	smooth := rnd(2*in, 5)
	spiky := append([]float32(nil), smooth...)
	spiky[spike], spiky[in+spike] = 400, 400
	for _, tc := range []struct {
		name   string
		x      []float32
		affine bool
	}{{"an input of like magnitudes", smooth, true}, {"an outlier", spiky, false}} {
		g := New()
		w := g.FromRaw(engine.U32, raw, out, P)
		s, b := g.Cast(g.FromFloats(sc, out, G), engine.F16), g.Cast(g.FromFloats(bi, out, G), engine.F16)
		g.Pin(w)
		g.Floats(g.QuantMatmul(g.FromFloats(tc.x, 1, 2, in), w, s, b, true, gs, bits))
		if got := as(w).q4.offCols > 0; got != tc.affine {
			t.Errorf("%s: affine8 %v, want %v (%s)", tc.name, got, tc.affine, g.Affine8Summary())
		}
		g.Close()
	}
}

// A reshape of a result an earlier flush computed has memory of its own: the
// result is not held once the reshape is computed, and a view would read its
// memory after it was given back. Qwen3's attention reshapes each projection
// after the weight's first use flushed it; on a 1,500-token prompt that was a
// CUDA illegal memory access. Within one graph the reshape stays a view.
func TestAReshapeOfAnEarlierResultIsNotAViewOfIt(t *testing.T) {
	g := New()
	defer g.Close()
	const n = 1 << 18
	vals := rnd(n, 40)
	for name, shape := range map[string]func(x engine.Tensor) engine.Tensor{
		"Reshape":   func(x engine.Tensor) engine.Tensor { return g.Reshape(x, 8, n/8) },
		"Transpose": func(x engine.Tensor) engine.Tensor { return g.Transpose(x, 1, 0, 2) },
	} {
		x := g.ScalarMul(g.FromFloats(vals, 1, 8, n/8), 1)
		g.Eval(x)
		y := shape(x)
		g.Eval(y)
		if as(y).t.data == as(x).t.data {
			t.Errorf("%s of an earlier result reads that result's memory", name)
		}
		x = nil
		for i := 0; i < 3; i++ {
			runtime.GC()
			time.Sleep(10 * time.Millisecond)
			g.Eval(g.ScalarMul(g.FromFloats(rnd(n, int64(41+i)), 1, 8, n/8), 1))
		}
		diffOK(t, name+" of an earlier result, after that result is gone", 0, g.Floats(y), vals)

		v := shape(g.ScalarMul(g.FromFloats(vals, 1, 8, n/8), 1))
		if as(v).t.view_src == nil {
			t.Errorf("%s of a result of the same graph is a copy", name)
		}
		diffOK(t, name+" in one graph", 0, g.Floats(v), vals)
	}
}

// An 8-bit weight's offset, written as three base-128 digits of its row's
// scale, is the offset to 2^-21 of the row's largest: for offsets across the
// range, and a row scale that 127 times reaches the largest.
func TestAnOffsetsDigitsAreTheOffset(t *testing.T) {
	for _, most := range []float64{1e-4, 0.03, 0.7531, 2, 41.9} {
		d := float64(f16tof32(offsetScale(most)))
		if d*127 < most {
			t.Fatalf("the scale %g times 127 does not reach %g", d, most)
		}
		for i := -1000; i <= 1000; i++ {
			off := most * float64(i) / 1000
			var got, unit float64 = 0, d
			for _, c := range offsetDigits(off / d) {
				got += float64(c) * unit
				unit /= 128
			}
			if math.Abs(got-off) > most/(1<<21) {
				t.Fatalf("offset %g of a row reaching %g reads %g from its digits: off by %g", off, most, got, got-off)
			}
		}
	}
}

// A HALF MADE HERE IS THE HALF GGML MAKES.
func TestF16BitsIsGGMLsHalf(t *testing.T) {
	for _, v := range []float32{0, 1, -1, 0.1, -3.14159, 65504, 1e-5, 6e-8, 3e-8, 448 * 6, 1.0009766, 1.0004883, 1.0014648, 5.9e-8, -2.5e-6} {
		if got, want := f16bits(v), ggmlHalf(v); got != want {
			t.Errorf("f16bits(%g) = %#04x, ggml gives %#04x", v, got, want)
		}
	}
}

// A RESERVATION LARGER THAN THE DEVICE HOLDS IS CUT TO WHAT IT HOLDS.
//
// A request's max_tokens reserves each cache's room. 8 GB free and a cache
// of 2 KB a token: 16,384 tokens are a 256th of it, so a reservation of
// 10,000 tokens stands, one of 120,000 is cut to 16,384, and a cache
// already past that keeps the spare room of one with no reservation.
func TestAReservationIsCutToWhatTheDeviceHolds(t *testing.T) {
	const free, perToken = 8 << 30, 2048
	for _, c := range []struct{ need, reserved, want int }{
		{1000, 10000, 9000},
		{1000, 120000, 16384 - 1000},
		{1000, 0, cacheSpare(1000)},
		{30000, 120000, cacheSpare(30000)},
	} {
		if got := reservedSpare(c.need, c.reserved, perToken, free, 0); got != c.want {
			t.Errorf("%d tokens, %d reserved: %d spare, want %d", c.need, c.reserved, got, c.want)
		}
	}
	// A device that does not say what it has free keeps the reservation.
	if got := reservedSpare(1000, 120000, perToken, 0, 0); got != 119000 {
		t.Errorf("no free figure: %d spare, want 119000", got)
	}
}

// A CONVERSATION'S CACHES RESERVE WHAT THE FREE MEMORY HOLDS OF THEM ALL.
//
// Given the bytes a token of all a conversation's caches (the config's),
// each cache reserves up to the tokens the free memory holds at that
// rate, not a 256th of it: 1.6 GB free and 24.5 KB a token hold 66,873
// tokens, so a prompt of 64,000 reserves its own. A cache grown with no
// reservation grows no further than that: at 53,504 tokens, half again
// (80,256) does not fit, and it grows to the 66,873.
func TestAConversationsCachesReserveWhatTheFreeMemoryHoldsOfThemAll(t *testing.T) {
	const free, total, perToken = 1600 << 20, 24<<10 + 512, 1024
	fits := int(int64(free) / int64(total))
	for _, c := range []struct{ need, reserved, want int }{
		{512, 64256, 64256 - 512},
		{512, 120000, fits - 512},
		{53504, 0, fits - 53504},
		{1000, 0, cacheSpare(1000)},
	} {
		if got := reservedSpare(c.need, c.reserved, perToken, free, total); got != c.want {
			t.Errorf("%d tokens, %d reserved: %d spare, want %d", c.need, c.reserved, got, c.want)
		}
	}
}

// A LAYER'S KEYS AND VALUES GET THE SAME ROOM.
//
// A reservation cut by the free memory is cut once, by the figure read
// when it was made: the keys' buffer and the values' buffer of a layer,
// made one after the other, are the same length, and both are cut.
func TestALayersKeysAndValuesGetTheSameRoom(t *testing.T) {
	b := New()
	defer b.Close()
	b.ReserveCache(100000)
	b.reservedFree = 256 * 4096 * 2 * 8 * 64 // a 256th holds 4,096 tokens of 8 heads of 64
	f16 := func(n int) engine.Tensor {
		return b.Cast(b.FromFloats(make([]float32, 8*n*64), 1, 8, n, 64), engine.F16)
	}
	k := b.Concat(f16(10), f16(1), 2)
	v := b.AppendValues(f16(10), f16(1))
	kc, vc := as(k).grp, as(v).grp
	if kc == nil || vc == nil {
		t.Fatal("the caches are not buffers with room")
	}
	if kc.cap != vc.cap {
		t.Errorf("keys' room %d, values' %d: want the same", kc.cap, vc.cap)
	}
	if kc.cap >= 100000 {
		t.Errorf("room for %d tokens: the reservation was not cut", kc.cap)
	}
}

// A SWEEP'S BATCH HOLDS ONLY THE PINNED RESULTS. 200 results of 1 MiB, every
// one still held by the caller, the last pinned: Sweep frees the others right
// after its flush, so the batch lays them out as temporaries, without asking
// the collector (a collection cost 7 ms with 20 conversations of the 27B in
// memory, 2026-12-01). Floats in its place gives each held result its own.
// With engine.MoveRows, as the rows a batch moves are pinned (qwen.Mover).
func TestASweepsBatchHoldsOnlyThePinnedResults(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(512*512, 41), 512, 512) // 1 MiB
	chain := func() []engine.Tensor {
		ys := []engine.Tensor{x}
		for i := 0; i < 200; i++ {
			ys = append(ys, g.SiLU(ys[len(ys)-1]))
		}
		return ys
	}
	saved := engine.MoveRows
	engine.MoveRows = true // Pin records the copy into the result's own buffer; the flush is Sweep's
	defer func() { engine.MoveRows = saved }()
	first := chain()
	want := g.Floats(first[len(first)-1])
	read := g.lastBatch
	runtime.KeepAlive(first)
	ys := chain()
	g.Pin(ys[len(ys)-1])
	g.Sweep()
	swept := g.lastBatch
	got := g.Floats(ys[len(ys)-1])
	t.Logf("read: %d results, %d held, %.1f MiB; swept: %d results, %d held, %.1f MiB", read.results, read.held, float64(read.bytes)/(1<<20), swept.results, swept.held, float64(swept.bytes)/(1<<20))
	if read.held < 200 {
		t.Errorf("a read held %d of the 200 results the caller holds", read.held)
	}
	if swept.held > 1 || swept.bytes > 16<<20 {
		t.Errorf("a sweep held %d results in %.1f MiB: the unpinned ones are freed after it", swept.held, float64(swept.bytes)/(1<<20))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("value %d: %v swept, %v read", i, got[i], want[i])
		}
	}
	runtime.KeepAlive(ys)
}

// ZEROS ARE ZEROS, MADE WHERE THEY LIVE: the state a conversation's first
// prompt begins from, [1, 48, 128, 128] as the 27B's, read back and used.
func TestZerosAreZerosMadeWhereTheyLive(t *testing.T) {
	g := New()
	defer g.Close()
	for i := 0; i < 3; i++ {
		_ = g.Floats(g.FromFloats(rnd(48*128*128, int64(50+i)), 1, 48, 128, 128)) // memory that held values
		g.Sweep()
		z := g.Zeros(engine.F32, 1, 48, 128, 128)
		if s := z.Shape(); len(s) != 4 || s[1] != 48 || s[3] != 128 {
			t.Fatalf("shape %v", s)
		}
		for j, v := range g.Floats(g.Add(z, z)) {
			if v != 0 {
				t.Fatalf("round %d: value %d is %v", i, j, v)
			}
		}
	}
}

// A FLUSH THAT FINDS NO ROOM AFTER THE RECLAIM IS COMPUTED AFTER SOMETHING
// IS GIVEN UP FOR IT.
//
// A layout that fails before and after the device is given back what
// nothing holds asks OnNoRoom's function, frees the tensor it gives up, a
// pinned one, and gives the values a flush with room gives. When the
// function gives nothing the flush panics as it did.
func TestAFlushWithNoRoomIsComputedAfterATensorIsGivenUp(t *testing.T) {
	g := New()
	defer g.Close()
	defer func() { failAllocs = 0 }()
	in := rnd(64, 5)
	want := g.Floats(g.SiLU(g.FromFloats(in, 8, 8)))
	held := g.FromFloats(rnd(4096, 6), 4096)
	g.Pin(held)
	asked := 0
	g.OnNoRoom(func() []engine.Tensor {
		asked++
		if asked > 1 {
			return nil
		}
		return []engine.Tensor{held}
	})
	failAllocs = 1 + reclaimRounds // the first layout and the one after each round
	got := g.Floats(g.SiLU(g.FromFloats(in, 8, 8)))
	if asked != 1 || !as(held).freed {
		t.Fatalf("asked %d times, the tensor given up freed: %v; want once, freed", asked, as(held).freed)
	}
	diffOK(t, "SiLU after a tensor was given up", 0, got, want)

	failAllocs = 1 + reclaimRounds // the first layout and the one after each round
	func() {
		defer func() {
			if r := recover(); r == nil || !strings.Contains(fmt.Sprint(r), "no room on the device") {
				t.Errorf("with nothing to give up: %v, want the no-room panic", r)
			}
		}()
		g.Floats(g.SiLU(g.FromFloats(in, 8, 8)))
	}()
	if asked != 2 {
		t.Errorf("asked %d times in all, want 2", asked)
	}
	failAllocs = 0
	if v := g.Floats(g.SiLU(g.FromFloats(in, 8, 8))); len(v) != 64 {
		t.Errorf("after the panic the backend gives %d values", len(v))
	}
}

// ROWS WRITTEN TOGETHER WITH NO ROOM LEAVE THE BACKEND USABLE: the flush
// that ends WriteRowsTogether panics, and the lock is back for the reset
// that follows. It was kept: the engine waited for ever, and every request
// after with it, while /health answered 200.
func TestRowsWrittenTogetherWithNoRoomLeaveTheBackendUsable(t *testing.T) {
	g := New()
	defer g.Close()
	defer func() { failAllocs = 0 }()
	in := rnd(64, 5)
	var held engine.Tensor
	func() {
		defer func() {
			if r := recover(); r == nil || !strings.Contains(fmt.Sprint(r), "no room on the device") {
				t.Errorf("rows written with no room: %v, want the no-room panic", r)
			}
		}()
		g.WriteRowsTogether(func() {
			held = g.SiLU(g.FromFloats(in, 8, 8))
			failAllocs = 1 + reclaimRounds // the first layout and the one after each round
		})
	}()
	failAllocs = 0
	_ = held
	if !g.mu.TryLock() {
		t.Fatal("the lock is still held after the panic")
	}
	g.mu.Unlock()
	g.AbortStep()
	if v := g.Floats(g.SiLU(g.FromFloats(in, 8, 8))); len(v) != 64 {
		t.Errorf("after the panic the backend gives %d values", len(v))
	}
}

// A TENSOR COPIED TO HOST MEMORY IN THE MIDDLE OF A CALL COMES BACK THE SAME.
//
// ToHostNow copies a computed result's bytes without a flush or a lock, for
// the function a backend out of room asks (OnNoRoom); FromHost makes the
// tensor again with the same values. A result not computed yet and a view
// that is not contiguous are refused.
func TestATensorCopiedToHostMemoryInTheMiddleOfACallComesBackTheSame(t *testing.T) {
	g := New()
	defer g.Close()
	in := rnd(4096, 9)
	x := g.SiLU(g.FromFloats(in, 64, 64))
	want := g.Floats(x)
	g.Pin(x)
	h := g.ToHostNow(x)
	if h == nil || h.Size() != 4096*4 {
		t.Fatalf("a computed result: %v, want 16,384 bytes", h)
	}
	g.Free(x)
	diffOK(t, "the result made again from host memory", 0, g.Floats(g.FromHost(h)), want)
	if h := g.ToHostNow(g.SiLU(g.FromFloats(in, 64, 64))); h != nil {
		t.Errorf("a result not computed yet was copied (%d bytes)", h.Size())
	}
	y := g.SiLU(g.FromFloats(in, 64, 64))
	g.Floats(y)
	if h := g.ToHostNow(g.Slice(y, 1, 0, 32)); h != nil {
		t.Errorf("a view that is not contiguous was copied (%d bytes)", h.Size())
	}
}

// A STRIDED VIEW HELD ACROSS A FLUSH KEEPS ITS VALUES.
//
// With MEMDOORLLM_GGML_SLICE_VIEWS=1 a slice of a result along an inner
// axis is a view with the result's strides. Held while the graph fills and
// flushes (flushEvery results), it gets memory of its own: it is made
// contiguous in that graph, and reads the values the slice has. The copy
// took only the same layout, and a forward of 7 conversations that held
// one across a flush aborted the server.
func TestAStridedViewHeldAcrossAFlushKeepsItsValues(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_SLICE_VIEWS", "1")
	g := New()
	defer g.Close()
	in := rnd(2*5*3*4, 9)
	want := g.Floats(g.Slice(g.SiLU(g.FromFloats(in, 2, 5, 3, 4)), 2, 1, 2))
	x := g.SiLU(g.FromFloats(in, 2, 5, 3, 4)) // not computed yet: its slice is a view
	v := g.SliceView(x, 2, 1, 2)
	if v == nil {
		t.Skip("the backend makes no strided view")
	}
	y := g.FromFloats(rnd(4, 3), 4)
	for i := 0; i <= flushEvery; i++ {
		y = g.SiLU(y) // the graph fills and is flushed with the view held
	}
	got := g.Floats(v)
	if len(got) != len(want) {
		t.Fatalf("the view holds %d values, want %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("value %d of the view is %g after the flush, want %g", i, got[i], want[i])
		}
	}
}

// TestThePeakSaysWhatItHeld: a forward's buffer is the results alive
// together at its peak, and BatchPeakOps names them by op. Two results of
// 1 MiB read by a concatenation of 2 MiB are alive together when it is laid
// out: 4 MiB, 2 of them the concatenation's.
func TestThePeakSaysWhatItHeld(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(512*512, 42), 512, 512) // 1 MiB
	g.Eval()
	g.ResetBatchPeak()
	g.TraceSites(true)
	_, before, _ := g.ForwardSizes()
	y := g.SiLU(g.Concat(g.SiLU(x), g.Exp(x), 0))
	if got := g.Floats(y); len(got) != 2*512*512 {
		t.Fatalf("%d values", len(got))
	}
	ops, said := g.BatchPeakOps()
	t.Logf("%s", said)
	var live int64
	for op, v := range ops {
		if op != "buffer" {
			live += v
		}
	}
	if ops["CONCAT"] != 2<<20 {
		t.Errorf("the concatenation's 2 MiB: %d bytes", ops["CONCAT"])
	}
	if live < 4<<20 || live > ops["buffer"] {
		t.Errorf("%d bytes alive at the peak of a buffer of %d: want 4 MiB at least, within the buffer", live, ops["buffer"])
	}
	// Called from inside the package, the code named is the test.
	if !strings.Contains(said, "CONCAT at TestThePeakSaysWhatItHeld <") {
		t.Errorf("the concatenation's code not named: %s", said)
	}
	if sizes := g.BatchSizes(); sizes.N() != 1 || int64(sizes.Max()) != ops["buffer"] {
		t.Errorf("the batches since the reset: %d, the largest %.0f, want one of %d", sizes.N(), sizes.Max(), ops["buffer"])
	}
	var n0, n1 int64
	_, after, _ := g.ForwardSizes()
	for i := range after {
		n0, n1 = n0+before[i], n1+after[i]
	}
	if n1 != n0+1 {
		t.Errorf("batches counted since the backend opened: %d then %d", n0, n1)
	}
	if fp := g.ForwardPeak(); fp["buffer"] < ops["buffer"] {
		t.Errorf("the peak since the backend opened, %d, under the last one's, %d", fp["buffer"], ops["buffer"])
	}
}
