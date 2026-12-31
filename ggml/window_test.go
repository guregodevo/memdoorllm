//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// headsRange is tokens [from, to) of each head of x [1, Hk, total, D].
func headsRange(x []float32, Hk, total, from, to, D int) []float32 {
	out := make([]float32, 0, Hk*(to-from)*D)
	for h := 0; h < Hk; h++ {
		out = append(out, x[(h*total+from)*D:(h*total+to)*D]...)
	}
	return out
}

// A SLIDING WINDOW READS WHAT ATTENTION OVER THE WINDOW'S KEYS READS.
//
// Each windowed op (a prompt's causal attention, one query's, a batched
// step's rows, a pool's rows) against the CPU backend's plain attention
// over the w keys up to each query's own: a query at position p reads keys
// p-w+1..p. Rows shorter than the window read all their keys.
func TestASlidingWindowReadsTheWindowsKeys(t *testing.T) {
	const H, Hk, D, w = 4, 2, 64, 5
	scale := float32(1.0 / math.Sqrt(D))
	g := New()
	defer g.Close()
	c := cpu.New()
	window := func(q, k, v []float32, total, p int) []float32 {
		from := max(0, p-w+1)
		return c.Floats(c.SDPA(c.FromFloats(q, 1, H, 1, D),
			c.FromFloats(headsRange(k, Hk, total, from, p+1, D), 1, Hk, p+1-from, D),
			c.FromFloats(headsRange(v, Hk, total, from, p+1, D), 1, Hk, p+1-from, D), scale, false))
	}
	// queryAt is query i of each head of q [1, H, L, D].
	queryAt := func(q []float32, L, i int) []float32 { return headsAt(q, H, L, i, D) }

	// A prompt's last L of T positions, causal.
	const T, L = 20, 6
	k, v, q := rnd(Hk*T*D, 1), rnd(Hk*T*D, 2), rnd(H*L*D, 3)
	got := g.Floats(g.SDPAWindow(g.FromFloats(q, 1, H, L, D), g.FromFloats(k, 1, Hk, T, D), g.FromFloats(v, 1, Hk, T, D), scale, true, w))
	// Several query rows are a cuBLAS matmul on a GPU, in TF32: ~1e-3
	// (AGENTS.md); a key read outside the window would be ~0.1.
	tol := 1e-4
	if !g.cpu {
		tol = 2e-3
	}
	for i := 0; i < L; i++ {
		want := window(queryAt(q, L, i), k, v, T, T-L+i)
		diffOK(t, fmt.Sprintf("prompt query %d", i), tol, headsAt(got, H, L, i, D), want)
	}

	// One query, the last position.
	q1 := rnd(H*D, 4)
	got = g.Floats(g.SDPAWindow(g.FromFloats(q1, 1, H, 1, D), g.FromFloats(k, 1, Hk, T, D), g.FromFloats(v, 1, Hk, T, D), scale, false, w))
	diffOK(t, "one query", 1e-4, got, window(q1, k, v, T, T-1))

	// A batched step's rows, one past the window and one inside it.
	lens := []int{T, 3}
	B := len(lens)
	qB := rnd(B*H*D, 5)
	var ks, vs []engine.Tensor
	var kAll, vAll [][]float32
	for j, n := range lens {
		kj, vj := rnd(Hk*n*D, int64(10+j)), rnd(Hk*n*D, int64(20+j))
		kAll, vAll = append(kAll, kj), append(vAll, vj)
		ks, vs = append(ks, g.FromFloats(kj, 1, Hk, n, D)), append(vs, g.FromFloats(vj, 1, Hk, n, D))
	}
	got = g.Floats(g.SDPARowsWindow(g.FromFloats(qB, B, H, 1, D), ks, vs, scale, w))
	for j, n := range lens {
		diffOK(t, fmt.Sprintf("row %d of %d keys", j, n), 1e-4, got[j*H*D:(j+1)*H*D], window(qB[j*H*D:(j+1)*H*D], kAll[j], vAll[j], n, n-1))
	}

	// A pool's rows: 40, 7 and 3 tokens, one appended to each.
	const room = 96
	plens := []int{40, 7, 3}
	B = len(plens)
	ks, vs, kAll, vAll = nil, nil, nil, nil
	for j, n := range plens {
		kj, vj := rnd(Hk*(n+1)*D, int64(100+j)), rnd(Hk*(n+1)*D, int64(200+j))
		kAll, vAll = append(kAll, kj), append(vAll, vj)
		gk, gv := kvCaches(g, headsPrefix(kj, Hk, n+1, n, D), headsPrefix(vj, Hk, n+1, n, D), Hk, D, []int{n - 1, 1})
		ks, vs = append(ks, gk), append(vs, gv)
	}
	pool := g.PoolKV(ks, vs, Hk, D, D, room).(*kvPool)
	kNew, vNew := make([]float32, 0, B*Hk*D), make([]float32, 0, B*Hk*D)
	after := make([]int, B)
	for j, n := range plens {
		kNew = append(kNew, headsAt(kAll[j], Hk, n+1, n, D)...)
		vNew = append(vNew, headsAt(vAll[j], Hk, n+1, n, D)...)
		after[j] = n + 1
	}
	pool.Append(g.Cast(g.FromFloats(kNew, B, Hk, 1, D), engine.F16), g.Cast(g.FromFloats(vNew, B, Hk, 1, D), engine.F16), plens)
	qP := rnd(B*H*D, 300)
	got = g.Floats(pool.AttendWindow(g.FromFloats(qP, B, H, 1, D), after, w, scale))
	for j, n := range plens {
		// The pool keeps f16: the tolerance of the pool's own test.
		diffOK(t, fmt.Sprintf("pool row %d of %d keys", j, n+1), 2e-2, got[j*H*D:(j+1)*H*D], window(qP[j*H*D:(j+1)*H*D], kAll[j], vAll[j], n+1, n))
	}
	// And the window changes what a row past it reads.
	all := g.Floats(pool.Attend(g.FromFloats(qP, B, H, 1, D), after, scale))
	d := 0.0
	for i := 0; i < H*D; i++ {
		d = math.Max(d, math.Abs(float64(all[i]-got[i])))
	}
	if d < 1e-2 {
		t.Errorf("pool row 0: the window read what every key reads (%.2g apart)", d)
	}
}

// THE WINDOWED MASKS: a key is read when offset-w < key <= offset.
func TestAWindowedMaskKeepsTheWindow(t *testing.T) {
	inf := float32(math.Inf(-1))
	for _, c := range []struct {
		offset, n, w int
		want         []float32
	}{
		{3, 6, 0, []float32{0, 0, 0, 0, inf, inf}},
		{3, 6, 2, []float32{inf, inf, 0, 0, inf, inf}},
		{1, 4, 5, []float32{0, 0, inf, inf}},
	} {
		got := maskAt(c.offset, c.n, c.w)
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("maskAt(%d, %d, %d) = %v, want %v", c.offset, c.n, c.w, got, c.want)
				break
			}
		}
	}
}

// A PROMPT PAST ITS WINDOW IS GIVEN THE WINDOW'S KEYS ALONE, and reads what it
// read with every key under a mask: a cache of 700 tokens, its values kept
// transposed or side by side, 40 queries of a window of 100 (139 keys wanted,
// 188 given). The keys not given are NaN: one read would show.
func TestAPromptIsGivenItsWindowsKeysAlone(t *testing.T) {
	const H, Hk, D, T, L, w = 4, 2, 64, 700, 40, 100
	scale := float32(1.0 / math.Sqrt(D))
	g := New()
	defer g.Close()
	from := engine.WindowFrom(T, L+w-1)
	if from != 512 {
		t.Fatalf("the keys are cut at %d, want 512", from)
	}
	k, v, q := rnd(Hk*T*D, 1), rnd(Hk*T*D, 2), rnd(H*L*D, 3)
	nan := float32(math.NaN())
	kn, vn := append([]float32(nil), k...), append([]float32(nil), v...)
	for h := 0; h < Hk; h++ {
		for i := h * T * D; i < (h*T+from)*D; i++ {
			kn[i], vn[i] = nan, nan
		}
	}
	tol := 1e-4
	if !g.cpu {
		tol = 2e-3 // cuBLAS in TF32, as above
	}
	gq := g.FromFloats(q, 1, H, L, D)
	want := g.Floats(g.SDPAWindow(gq, g.FromFloats(headsRange(k, Hk, T, from, T, D), 1, Hk, T-from, D),
		g.FromFloats(headsRange(v, Hk, T, from, T, D), 1, Hk, T-from, D), scale, true, w))
	diffOK(t, "keys side by side", tol, g.Floats(g.SDPAWindow(gq, g.FromFloats(kn, 1, Hk, T, D), g.FromFloats(vn, 1, Hk, T, D), scale, true, w)), want)
	ck, cv := kvCaches(g, kn, vn, Hk, D, []int{T - L, L})
	diffOK(t, "a cache", 2e-2, g.Floats(g.SDPAWindow(gq, ck, cv, scale, true, w)), want) // f16
	n := len(g.masks)
	for _, m := range g.masks {
		if m.shape[1] > T-from+kvPad {
			t.Errorf("a mask of %v for %d keys", m.shape, T-from)
		}
	}
	// The next chunk's mask is this one's.
	kl, vl := rnd(Hk*(T+256)*D, 4), rnd(Hk*(T+256)*D, 5)
	g.Floats(g.SDPAWindow(gq, g.FromFloats(kl, 1, Hk, T+256, D), g.FromFloats(vl, 1, Hk, T+256, D), scale, true, w))
	if len(g.masks) != n {
		t.Errorf("%d masks after a longer prompt's chunk, %d before", len(g.masks), n)
	}
}

// THE STORE GIVES A PROMPT ITS WINDOW'S TOKENS: those from the middle of a
// conversation are the last of the whole one's, from a block's start or not.
func TestTheStoreGathersAConversationsLastTokens(t *testing.T) {
	const G, D, n = 2, 16, 700
	g := New()
	defer g.Close()
	tb := engine.NewCellTable(16 * engine.CellBlock)
	st := g.CellStore(tb, G, D, D)
	a, _ := tb.Add(1)
	o, _ := tb.Add(1)
	for i := engine.CellBlock; i < n+engine.CellBlock; i += engine.CellBlock {
		if !tb.Extend(a, min(i, n)) || !tb.Extend(o, min(i, n)) { // the blocks of two conversations in turn
			t.Fatal("no block")
		}
	}
	k, v := rnd(G*n*D, 71), rnd(G*n*D, 72)
	st.Write(a, 0, g.Cast(g.FromFloats(k, 1, G, n, D), engine.F16), g.Cast(g.FromFloats(v, 1, G, n, D), engine.F16))
	for _, from := range []int{0, 130, 256, 512} {
		gk, gv := st.Tokens(a, from, n)
		diffOK(t, fmt.Sprintf("keys from %d", from), 1e-2, g.Floats(g.Cast(gk, engine.F32)), headsRange(k, G, n, from, n, D))
		diffOK(t, fmt.Sprintf("values from %d", from), 1e-2, g.Floats(g.Cast(gv, engine.F32)), headsRange(v, G, n, from, n, D))
	}
}
