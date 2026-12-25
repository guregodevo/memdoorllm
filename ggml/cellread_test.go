//go:build ggml

package ggml

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// What a prompt chunk pays to read a conversation of the store as tokens
// side by side: one layer's keys and values copied out, the blocks in order
// and every other one another conversation's.
func TestCellStoreReadSpeed(t *testing.T) {
	if os.Getenv("CELLSTORE_SPEED") == "" {
		t.Skip("CELLSTORE_SPEED unset")
	}
	const G, D, reps = 2, 256, 10
	for _, n := range []int{8192, 32768} {
		for _, scattered := range []bool{false, true} {
			func() {
				g := New()
				defer g.Close()
				tb := engine.NewCellTable(75008)
				st := g.CellStore(tb, G, D, D)
				a, _ := tb.Add(1)
				o, _ := tb.Add(1)
				for i := engine.CellBlock; i <= n; i += engine.CellBlock {
					if !tb.Extend(a, i) || (scattered && !tb.Extend(o, i)) {
						t.Fatal("no block")
					}
				}
				k := g.Cast(g.FromFloats(rnd(G*n*D, 71), 1, G, n, D), engine.F16)
				v := g.Cast(g.FromFloats(rnd(G*n*D, 72), 1, G, n, D), engine.F16)
				st.Write(a, 0, k, v)
				g.Eval(k, v)
				g.Pin(k, v)
				g.Pin(st.Tensors()...)
				for _, x := range []struct {
					name string
					f    func(id, n int) (engine.Tensor, engine.Tensor)
				}{{"runs", st.Read}, {"list", func(id, n int) (engine.Tensor, engine.Tensor) { return st.Tokens(id, 0, n) }}} {
					// Ten layers of a chunk: each reads the tokens and leaves
					// a number, as an attention over them would.
					read := func() {
						outs := make([]engine.Tensor, 10)
						for l := range outs {
							rk, rv := x.f(a, n)
							outs[l] = g.Add(g.Slice(rk, 2, n-1, n), g.Slice(rv, 2, n-1, n))
						}
						g.Eval(outs...)
						g.Floats(outs[9])
						g.Sweep()
					}
					read()
					start := time.Now()
					for range reps {
						read()
					}
					ms := time.Since(start).Seconds() * 1000 / reps
					rk, rv := x.f(a, n)
					wk, wv, gk, gv := g.Floats(k), g.Floats(v), g.Floats(rk), g.Floats(rv)
					for i := range wk {
						if wk[i] != gk[i] || wv[i] != gv[i] {
							t.Fatalf("%s: value %d differs", x.name, i)
						}
					}
					t.Logf("n %5d scattered %-5v %s: %3d runs, %.3f ms a layer read", n, scattered, x.name, len(tb.Runs(a, n)), ms/10)
				}
			}()
		}
	}
}

// A STEP IS THE SAME WHEREVER A CONVERSATION'S BLOCKS LIE, bit for bit.
//
// One conversation twice in a store, its blocks in order and, backwards,
// between another's, past the indexer's budget; most of the groups' scores
// are 0 (the ReLU), so that ties choose the last picks. With the picks made
// in the order of the store, a Qwen4-35B-A3B reply past 2,048 tokens did not
// repeat (RTX 3090, 2026-12-25).
func TestAStepIsTheSameWhereverTheBlocksLie(t *testing.T) {
	const H, G, D, IH, ID, r, k, n = 16, 2, 256, 4, 128, 4, 64, 1001
	g := New()
	defer g.Close()
	tb := engine.NewCellTable(4096)
	st, ix := g.CellStore(tb, G, D, D), g.CellStore(tb, 1, ID, 0)
	a, _ := tb.Add(n)
	x, _ := tb.Add(1)
	o, _ := tb.Add(1)
	for i := engine.CellBlock; i < n+engine.CellBlock; i += engine.CellBlock {
		if !tb.Extend(x, i) || !tb.Extend(o, min(i, n)) {
			t.Fatal("no block")
		}
	}
	if len(tb.Runs(a, n)) >= len(tb.Runs(o, n)) {
		t.Fatalf("runs %v and %v", tb.Runs(a, n), tb.Runs(o, n))
	}
	// The groups' keys: few of them on the queries' side.
	raw := rnd(n*ID, 91)
	for i := 0; i < n; i++ {
		if i/r%8 != 0 {
			for d := 0; d < ID; d++ {
				raw[i*ID+d] = -float32(math.Abs(float64(raw[i*ID+d])))
			}
		}
	}
	iq := rnd(IH*ID, 92)
	for i := range iq {
		iq[i] = float32(math.Abs(float64(iq[i])))
	}
	keys, vals, q := rnd(G*n*D, 93), rnd(G*n*D, 94), rnd(H*D, 95)
	out := map[int][]float32{}
	for _, id := range []int{a, o} {
		st.Write(id, 0, g.FromFloats(keys, 1, G, n, D), g.FromFloats(vals, 1, G, n, D))
		ix.Write(id, 0, g.FromFloats(raw, 1, 1, n, ID), nil)
		st.On([]int{id})
		ix.On([]int{id})
		s := g.Mean(g.ReLU(ix.GroupScores(g.FromFloats(iq, 1, IH, ID), r)), 1)
		out[id] = g.Floats(st.Attend(g.FromFloats(q, 1, H, 1, D), []int{n}, 0.06, ix.PickGroups(s, []int{n}, r, k)))
	}
	for i := range out[a] {
		if out[a][i] != out[o][i] {
			t.Fatalf("value %d: %g with the blocks in order, %g between another's", i, out[a][i], out[o][i])
		}
	}
}
