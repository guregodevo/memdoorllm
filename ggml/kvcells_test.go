//go:build ggml

package ggml

import (
	"bytes"
	"math"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// A READ THROUGH SHARED CELLS GIVES WHAT THE POOL'S GIVES (llama.cpp's
// kv_rows), and what each costs: B rows of n slots, heads of 128. The keys
// and values of every row are one tensor of cells, and each row lists its
// own: paged attention, a row holding the cells it wrote and no more.
//
//	MEMDOORLLM_GGML_DEVICE=gpu KVCELLS_B=40 KVCELLS_N=1024 go test -tags ggml ./ggml -run SharedCells -v
func TestAReadThroughSharedCellsGivesWhatThePoolsGives(t *testing.T) {
	B, n := 4, 288
	if v, err := strconv.Atoi(os.Getenv("KVCELLS_B")); err == nil {
		B = v
	}
	if v, err := strconv.Atoi(os.Getenv("KVCELLS_N")); err == nil {
		n = v
	}
	const H, G, D, dr, R = 4, 2, 128, 4, 8
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	g := New()
	defer g.Close()
	g.ReserveCache(1024)
	pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
	var ks, vs, qs, rels, sinks []engine.Tensor
	var kc, vc engine.Tensor
	for j := 0; j < B; j++ {
		k := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16)
		vf := rnd(G*n*D, int64(181+j))
		v := g.Cast(g.FromFloats(vf, 1, G, n, D), engine.F16)
		ks, vs = append(ks, k), append(vs, v)
		if kc == nil {
			kc, vc = k, v
		} else {
			kc, vc = g.Concat(kc, k, 2), g.Concat(vc, v, 2)
		}
		qs = append(qs, g.FromFloats(rnd(H*D, int64(331+j)), 1, 1, H, D))
		rels = append(rels, g.FromFloats(rnd(H*dr, int64(441+j)), 1, 1, H, dr))
		sinks = append(sinks, g.FromFloats(rnd(H, int64(551+j)), 1, 1, H))
	}
	g.Eval(kc, vc)
	kp, vp := g.RelPool(ks, vs, n, n)
	join := func(ts []engine.Tensor, shape ...int) engine.Tensor {
		out := ts[0]
		for _, x := range ts[1:] {
			out = g.Concat(out, x, 1)
		}
		return g.Reshape(out, shape...)
	}
	idx := make([]int32, n)
	hidden := make([]float32, B*n)
	cells := make([]int32, B*n)
	for i := range idx {
		idx[i] = int32(i % (R + 1))
		for j := 0; j < B; j++ {
			cells[j*n+i] = int32(j*n + i)
			if i >= n-j%7 {
				hidden[j*n+i] = float32(math.Inf(-1))
			}
		}
	}
	q, rl, sk := join(qs, B, H, 1, D), join(rels, B, 1, H, dr), join(sinks, B, 1, H)
	ti, th, tc := g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), g.FromInt32(cells, B, n)
	g.Eval(q, rl, sk)
	pool := func() engine.Tensor { return g.RelAttendPool(q, kp, vp, rl, pj, sk, ti, th, 0, n, 0.2, 1) }
	shared := func() engine.Tensor { return g.RelAttendCells(q, kc, vc, rl, pj, sk, ti, th, tc, 0.2, 1) }
	// The two kernels tile the slots differently (16 columns a block
	// against 8), so the sums may part in the last bit.
	if a, c := g.Bytes(pool()), g.Bytes(shared()); !bytes.Equal(a, c) {
		fa, fc := g.Floats(pool()), g.Floats(shared())
		worst := 0.0
		for i := range fa {
			worst = math.Max(worst, math.Abs(float64(fa[i]-fc[i])))
		}
		t.Logf("the read through cells parts from the pool's by at most %g", worst)
		if worst > 1e-6 {
			t.Errorf("the read through cells parts from the pool's: largest difference %g", worst)
		}
	}
	for _, x := range []struct {
		name string
		f    func() engine.Tensor
	}{{"pool", pool}, {"cells", shared}, {"pool", pool}, {"cells", shared}} {
		const reps = 200
		start := time.Now()
		for i := 0; i < reps; i++ {
			g.Bytes(x.f())
		}
		t.Logf("B %d n %d %s: %.1f us a read", B, n, x.name, float64(time.Since(start).Microseconds())/reps)
	}
}

// A STEP WRITTEN INTO CELLS IS READ AS THE STEP WRITTEN INTO A POOL: B rows
// of n tokens in a pool with room for one more, and the same tokens as one
// run of cells a row in a store with B cells past them. The step's keys
// and values go to slot n of every row there, and here to a cell a row,
// the rows' cells in the reverse order; both are then read over n+1 slots.
//
// With MEMDOORLLM_GGML_CAST_VIEWS=1 the cells' set_rows reads the step's
// rows through a permuted view, not a reordered copy (finding 298): both
// settings are run.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run WrittenIntoCells -v
func TestAStepWrittenIntoCellsIsReadAsTheStepWrittenIntoAPool(t *testing.T) {
	for _, views := range []string{"0", "1"} {
		t.Run("CAST_VIEWS="+views, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_CAST_VIEWS", views)
			stepWrittenIntoCells(t)
		})
	}
}

func stepWrittenIntoCells(t *testing.T) {
	const B, n, room, H, G, D, dr, R = 5, 95, 128, 4, 2, 128, 4, 8
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	g := New()
	defer g.Close()
	g.ReserveCache(256)
	pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
	var ks, vs []engine.Tensor
	var kAll, vAll engine.Tensor
	for j := 0; j < B; j++ {
		k := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16)
		v := g.Cast(g.FromFloats(rnd(G*n*D, int64(181+j)), 1, G, n, D), engine.F16)
		ks, vs = append(ks, k), append(vs, v)
		if kAll == nil {
			kAll, vAll = k, v
		} else {
			kAll, vAll = g.Concat(kAll, k, 2), g.Concat(vAll, v, 2)
		}
	}
	g.Eval(kAll, vAll)
	kp, vp := g.RelPool(ks, vs, n, room)
	kc, vc := g.RelPool([]engine.Tensor{kAll}, []engine.Tensor{vAll}, B*n, B*n+B)
	nk, nv := g.FromFloats(rnd(B*G*D, 301), 1, B, G, D), g.FromFloats(rnd(B*G*D, 302), 1, B, G, D)
	cols := make([]int32, B*G*D)
	for i := range cols {
		cols[i] = int32(n + room*i)
	}
	g.RelPoolWrite(kp, vp, nk, nv, g.FromInt32([]int32{n}, 1), g.FromInt32(cols, B*G*D))
	at := make([]int32, B)
	cells := make([]int32, B*room)
	hidden := make([]float32, B*room)
	idx := make([]int32, room)
	for j := 0; j < B; j++ {
		at[j] = int32(B*n + B - 1 - j)
		for i := 0; i < room; i++ {
			idx[i] = int32(i % (R + 1))
			switch {
			case i < n:
				cells[j*room+i] = int32(j*n + i)
			case i == n:
				cells[j*room+i] = at[j]
			default:
				cells[j*room+i] = -1
				hidden[j*room+i] = float32(math.Inf(-1))
			}
		}
	}
	g.RelCellsWrite(kc, vc, nk, nv, g.FromInt32(at, B))
	q := g.FromFloats(rnd(B*H*D, 331), B, H, 1, D)
	rl, sk := g.FromFloats(rnd(B*H*dr, 441), B, 1, H, dr), g.FromFloats(rnd(B*H, 551), B, 1, H)
	ti, th := g.FromInt32(idx, room), g.FromFloats(hidden, B, 1, 1, room)
	want := g.Floats(g.RelAttendPool(q, kp, vp, rl, pj, sk, ti, th, 0, room, 0.2, 1))
	got := g.Floats(g.RelAttendCells(q, kc, vc, rl, pj, sk, ti, th, g.FromInt32(cells, B, room), 0.2, 1))
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(want[i]-got[i])))
	}
	_, largest := maxAbs(want)
	t.Logf("largest difference %g, largest value %g", worst, largest)
	if worst > 1e-6 || largest == 0 {
		t.Errorf("the step read from cells parts from the pool's by %g (largest value %g)", worst, largest)
	}
}

// A CONVERSATION'S TOKENS READ TOGETHER GIVE WHAT EACH READ ALONE GIVES:
// B conversations each with some tokens held in cells of a shared store,
// in an order of their own, and n new tokens a conversation. RelAttendCells
// reads them a row a token, each over the cells it sees, newest first;
// RelReadCells reads a conversation's n queries in one pass over its cells,
// oldest first, each query masked to what it sees and taking its own
// column of the bias. With a sliding window and without.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ReadTogether -v
func TestAConversationsTokensReadTogetherGiveWhatEachReadAloneGives(t *testing.T) {
	const H, G, D, dr, R = 6, 2, 128, 4, 40
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	g := New()
	defer g.Close()
	held := []int{0, 37, 300, 5, 130}
	B, n := len(held), 21
	S := 512 // cells a conversation
	perm := make([]int32, B*S)
	for i := range perm {
		perm[i] = int32((i*7919 + 13) % (B * S))
	}
	cellOf := func(j, p int) int32 { return perm[j*S+p] }
	// The store as RelCells makes one, filled.
	kc, vc := g.RelCells(G, D, B*S)
	g.RelCellsWrite(kc, vc, g.FromFloats(rnd(G*B*S*D, 801), 1, B*S, G, D), g.FromFloats(rnd(G*B*S*D, 802), 1, B*S, G, D),
		g.FromInt32(func() []int32 {
			c := make([]int32, B*S)
			for i := range c {
				c[i] = int32(i)
			}
			return c
		}(), B*S))
	pj := g.FromFloats(rnd(dr*(R+1), 803), dr, R+1)
	L := B * n
	q := g.FromFloats(rnd(L*H*D, 804), L, H, 1, D)
	rl := g.FromFloats(rnd(L*H*dr, 805), L, 1, H, dr)
	sk := g.FromFloats(rnd(L*H, 806), L, 1, H)
	g.Eval(q, rl, sk)
	ninf := float32(math.Inf(-1))
	kf, vf := g.Floats(g.Cast(kc, engine.F32)), g.Floats(g.Cast(vc, engine.F32)) // [G, cells, D]
	qf, rf, sf, pf := g.Floats(q), g.Floats(rl), g.Floats(sk), g.Floats(pj)
	// exact is the attention in float64 of query t, which sees the cells
	// cs at the bias columns ds.
	exact := func(t int, cs, ds []int32) []float64 {
		out := make([]float64, H*D)
		for h := 0; h < H; h++ {
			kh := h / (H / G)
			sink := float64(sf[t*H+h])
			sc := make([]float64, len(cs))
			top := 0.0 // the sink's logit, zero once the sink is out of the bias
			for x, c := range cs {
				dot := 0.0
				for d := 0; d < D; d++ {
					dot += float64(qf[(t*H+h)*D+d]) * float64(kf[(kh*B*S+int(c))*D+d])
				}
				bias := -sink
				for k := 0; k < dr; k++ {
					bias += float64(rf[(t*H+h)*dr+k]) * float64(pf[k*(R+1)+int(ds[x])])
				}
				sc[x] = 0.2*dot + bias
				top = math.Max(top, sc[x])
			}
			sum := math.Exp(-top)
			for x := range sc {
				sc[x] = math.Exp(sc[x] - top)
				sum += sc[x]
			}
			for x, c := range cs {
				for d := 0; d < D; d++ {
					out[h*D+d] += sc[x] / sum * float64(vf[(kh*B*S+int(c))*D+d])
				}
			}
		}
		return out
	}
	for _, W := range []int{0, 17} {
		// A row a token, newest first.
		see := func(own int) int {
			if W > 0 {
				return min(own+1, W)
			}
			return own + 1
		}
		cols := 0
		for j := range held {
			cols = max(cols, see(held[j]+n-1))
		}
		cols = (cols + 255) / 256 * 256
		idx := make([]int32, cols)
		for s := range idx {
			idx[s] = int32(min(s, R))
		}
		table, hidden := make([]int32, L*cols), make([]float32, L*cols)
		// Together, oldest first.
		first := make([]int, B)
		span := 0
		for j, h := range held {
			if W > 0 {
				first[j] = max(0, h-(W-1))
			}
			span = max(span, h+n-first[j])
		}
		span = (span + 255) / 256 * 256
		conv, dist, seen := make([]int32, B*span), make([]int32, L*span), make([]float32, L*span)
		for i := range hidden {
			hidden[i] = ninf
		}
		for i := range seen {
			seen[i] = ninf
		}
		for j, h := range held {
			for p := first[j]; p < h+n; p++ {
				conv[j*span+p-first[j]] = cellOf(j, p)
			}
			for i := 0; i < n; i++ {
				tk, own := j*n+i, h+i
				for s := 0; s < see(own); s++ {
					table[tk*cols+s], hidden[tk*cols+s] = cellOf(j, own-s), 0
				}
				for s := 0; s < h+n-first[j]; s++ {
					if d := own - (first[j] + s); d >= 0 && (W == 0 || d < W) {
						seen[tk*span+s], dist[tk*span+s] = 0, int32(min(d, R))
					}
				}
			}
		}
		alone := func() engine.Tensor {
			return g.RelAttendCells(q, kc, vc, rl, pj, sk, g.FromInt32(idx, cols), g.FromFloats(hidden, L, 1, 1, cols),
				g.FromInt32(table, L, cols), 0.2, 1)
		}
		together := func() engine.Tensor {
			return g.RelReadCells(q, kc, vc, rl, pj, sk, g.FromInt32(dist, L, span), g.FromFloats(seen, B, n, 1, span),
				g.FromInt32(conv, B, span), n, 0.2, 1)
		}
		fa, fc := g.Floats(alone()), g.Floats(together())
		most := 0.0
		for _, x := range fa {
			most = math.Max(most, math.Abs(float64(x)))
		}
		ea, ec := 0.0, 0.0
		for tk := 0; tk < L; tk++ {
			var cs, ds []int32
			for s := 0; s < cols; s++ {
				if hidden[tk*cols+s] == 0 {
					cs, ds = append(cs, table[tk*cols+s]), append(ds, idx[s])
				}
			}
			for i, x := range exact(tk, cs, ds) {
				ea = math.Max(ea, math.Abs(float64(fa[tk*H*D+i])-x))
				ec = math.Max(ec, math.Abs(float64(fc[tk*H*D+i])-x))
			}
		}
		t.Logf("window %d: from float64, alone %g, together %g", W, ea, ec)
		// The GPU's tile kernel, which reads a conversation's queries
		// together, works in half precision as a fresh prompt's read does:
		// 1.1e-3 from float64 where the vector kernel of a token at a time
		// is 2.4e-4 (RTX 5090). The CPU's are within 3e-7.
		tol := 1e-5
		if !g.cpu {
			tol = 4e-3
		}
		if ea > tol*most || ec > tol*most || most == 0 {
			t.Errorf("window %d: from float64 (largest %g), alone %g, together %g, want within %g", W, most, ea, ec, tol*most)
		}
		for _, x := range []struct {
			name string
			f    func() engine.Tensor
		}{{"alone", alone}, {"together", together}, {"alone", alone}, {"together", together}} {
			const reps = 50
			start := time.Now()
			for i := 0; i < reps; i++ {
				g.Bytes(x.f())
			}
			t.Logf("window %d %s: %.1f us a read", W, x.name, float64(time.Since(start).Microseconds())/reps)
		}
	}
}
