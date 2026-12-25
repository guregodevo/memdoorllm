//go:build ggml

package ggml

import (
	"math"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// A STEP THROUGH THE TABLE IS THE ATTENTION WRITTEN OUT: three conversations
// whose blocks lie between one another's, one under the budget, one past it
// and one that ends a block, take a token each. The picks and the attention
// are worked out here in Go from the same keys and values, and the
// conversations read back are the tokens that were written.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run StepThroughTheTable -v
func TestAStepThroughTheTableIsTheAttentionWrittenOut(t *testing.T) {
	const H, G, D, IH, ID, r, k = 4, 2, 256, 2, 128, 4, 8 // Qwen4's widths: the card's kernels have no other for heads of 32
	const scale = 0.0625
	g := New()
	defer g.Close()
	tb := engine.NewCellTable(16 * engine.CellBlock)
	st, ix := g.CellStore(tb, G, D, D), g.CellStore(tb, 1, ID, 0)
	at := []int{20, 299, 255} // the third's token ends its group and its block
	B := len(at)
	ids := make([]int, B)
	half := func(x []float32) []float32 { return g.Floats(g.Cast(g.FromFloats(x, len(x)), engine.F16)) }
	keys, vals, raw := make([][]float32, B), make([][]float32, B), make([][]float32, B)
	for j := range ids {
		ids[j], _ = tb.Add(1)
	}
	// Written in two parts, turn about, so that their blocks interleave.
	for part := 0; part < 2; part++ {
		for j, id := range ids {
			n := at[j]
			if part == 0 {
				keys[j], vals[j], raw[j] = half(rnd(G*(n+1)*D, int64(10+j))), half(rnd(G*(n+1)*D, int64(20+j))), half(rnd((n+1)*ID, int64(30+j)))
			}
			lo, hi := 0, n/2
			if part == 1 {
				lo, hi = n/2, n
			}
			cut := func(x []float32, heads, d int) engine.Tensor {
				return g.Cast(g.Slice(g.FromFloats(x, 1, heads, n+1, d), 2, lo, hi), engine.F16)
			}
			st.Write(id, lo, cut(keys[j], G, D), cut(vals[j], G, D))
			ix.Write(id, lo, cut(raw[j], 1, ID), nil)
		}
	}
	last := func(x [][]float32, heads, d int) engine.Tensor {
		var out []float32
		for j := range x {
			for h := 0; h < heads; h++ {
				o := (h*(at[j]+1) + at[j]) * d
				out = append(out, x[j][o:o+d]...)
			}
		}
		return g.FromFloats(out, B, heads, 1, d)
	}
	st.On(ids)
	ix.On(ids)
	q, iq := rnd(B*H*D, 40), rnd(B*IH*ID, 41)
	lens := []int{at[0] + 1, at[1] + 1, at[2] + 1}
	ix.Append(last(raw, 1, ID), nil, at)
	st.Append(last(keys, G, D), last(vals, G, D), at)
	// The indexer's score of a group: its heads' relu'd products, their mean.
	s := g.Mean(g.ReLU(ix.GroupScores(g.FromFloats(iq, B, IH, ID), r)), 1)
	picks := ix.PickGroups(s, lens, r, k)
	got := g.Floats(st.Attend(g.FromFloats(q, B, H, 1, D), lens, scale, picks))
	dot := func(a, b []float32) (v float64) {
		for i := range a {
			v += float64(a[i]) * float64(b[i])
		}
		return v
	}
	for j := range ids {
		n := lens[j]
		type block struct {
			i int
			s float64
		}
		var blocks []block
		for i := 0; i < n/r; i++ {
			key, v := raw[j][(i*r+r-1)*ID:(i*r+r)*ID], 0.0
			for h := 0; h < IH; h++ {
				v += math.Max(0, dot(iq[(j*IH+h)*ID:(j*IH+h+1)*ID], key))
			}
			blocks = append(blocks, block{i, v})
		}
		sort.SliceStable(blocks, func(a, b int) bool { return blocks[a].s > blocks[b].s })
		var toks []int
		for _, bl := range blocks[:min(k, len(blocks))] {
			for i := 0; i < r; i++ {
				toks = append(toks, bl.i*r+i)
			}
		}
		for i := n / r * r; i < n; i++ {
			toks = append(toks, i)
		}
		for h := 0; h < H; h++ {
			gh, qq := h/(H/G), q[(j*H+h)*D:(j*H+h+1)*D]
			w, sum, top := make([]float64, len(toks)), 0.0, math.Inf(-1)
			for i, tok := range toks {
				o := (gh*n + tok) * D
				w[i] = scale * dot(qq, keys[j][o:o+D])
				top = math.Max(top, w[i])
			}
			for i := range w {
				w[i] = math.Exp(w[i] - top)
				sum += w[i]
			}
			for d := 0; d < D; d++ {
				want := 0.0
				for i, tok := range toks {
					want += w[i] / sum * float64(vals[j][(gh*n+tok)*D+d])
				}
				if have := float64(got[(j*H+h)*D+d]); math.Abs(have-want) > 2e-3 {
					t.Fatalf("conversation %d head %d dim %d: %g, written out %g", j, h, d, have, want)
				}
			}
		}
		kk, vv := st.Read(ids[j], n)
		for name, x := range map[string][2][]float32{"keys": {g.Floats(kk), keys[j]}, "values": {g.Floats(vv), vals[j]}} {
			for i := range x[1] {
				if x[0][i] != x[1][i] {
					t.Fatalf("conversation %d: %s read back differ at %d: %g, wrote %g", j, name, i, x[0][i], x[1][i])
				}
			}
		}
	}
}

// A GROUP'S KEY LIES IN ITS LAST CELL: of two conversations between one
// another's blocks, the one whose token ends a group gets the mean of the
// group's keys, normed and rotated at the group's place in the conversation,
// worked out here in Go. The other's finished groups stay as they were.
func TestAGroupsKeyLiesInItsLastCell(t *testing.T) {
	const D, rope, r, eps, base = 32, 16, 4, 1e-6, 10000.0
	g := New()
	defer g.Close()
	tb := engine.NewCellTable(8 * engine.CellBlock)
	ix := g.CellStore(tb, 1, D, 0)
	at := []int{203, 161} // ends its group; does not
	half := func(x []float32) []float32 { return g.Floats(g.Cast(g.FromFloats(x, len(x)), engine.F16)) }
	w := rnd(D, 7)
	ids, raw := make([]int, 2), make([][]float32, 2)
	for j := range ids {
		ids[j], _ = tb.Add(1)
	}
	for j, id := range []int{ids[0], ids[1]} {
		raw[j] = half(rnd((at[j]+1)*D, int64(50+j)))
		all := g.Cast(g.FromFloats(raw[j], 1, 1, at[j]+1, D), engine.F16)
		ix.Write(id, 0, g.Slice(all, 2, 0, 100), nil)
	}
	for j, id := range ids { // the rest, in blocks past the other's
		all := g.Cast(g.FromFloats(raw[j], 1, 1, at[j]+1, D), engine.F16)
		ix.Write(id, 100, g.Slice(all, 2, 100, at[j]), nil)
	}
	ix.On(ids)
	k := append(append([]float32(nil), raw[0][at[0]*D:]...), raw[1][at[1]*D:]...)
	ix.Append(g.FromFloats(k, 2, 1, 1, D), nil, at)
	ix.KeyGroups(at, r, g.FromFloats(w, D), eps, rope, base)
	first := at[0] / r * r
	mean, sq := make([]float64, D), 0.0
	for d := range mean {
		for i := 0; i < r; i++ {
			mean[d] += float64(raw[0][(first+i)*D+d]) / r
		}
		sq += mean[d] * mean[d]
	}
	for d := range mean {
		mean[d] *= float64(w[d]) / math.Sqrt(sq/D+eps)
	}
	want := append([]float64(nil), mean...)
	for i := 0; i < rope/2; i++ {
		a := float64(at[0]/r) * r * math.Pow(base, -2*float64(i)/rope)
		x, y := mean[i], mean[i+rope/2]
		want[i], want[i+rope/2] = x*math.Cos(a)-y*math.Sin(a), x*math.Sin(a)+y*math.Cos(a)
	}
	for j, id := range ids {
		kk, _ := ix.Read(id, at[j]+1)
		for i, v := range g.Floats(kk) {
			x, tol := float64(raw[j][i]), 0.0
			if j == 0 && i >= at[0]*D {
				x, tol = want[i-at[0]*D], 2e-3
			}
			if math.Abs(float64(v)-x) > tol {
				t.Fatalf("conversation %d token %d dim %d: %g, want %g", j, i/D, i%D, v, x)
			}
		}
	}
}

// WHAT A STEP'S READS COST through the table and from the pools, at
// Qwen4-35B-A3B's sizes: the blocks scored, picked and attended to, ten
// layers a step, the store with room for 75,000 tokens whatever is in it.
//
//	CELLSTORE_SPEED=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run CellStoreSpeed -v
func TestCellStoreSpeed(t *testing.T) {
	if os.Getenv("CELLSTORE_SPEED") == "" {
		t.Skip("CELLSTORE_SPEED unset")
	}
	const H, G, D, IH, ID, r, budget, layers, reps = 16, 2, 256, 4, 128, 4, 2048, 10, 100
	old := sparseDecode
	sparseDecode = true
	defer func() { sparseDecode = old }()
	for _, c := range []struct{ B, n int }{{1, 4096}, {2, 4096}, {1, 32768}, {2, 32768}, {1, 65536}} {
		func() {
			B, n := c.B, c.n
			g := New()
			defer g.Close()
			g.ReserveCache(n + 256)
			tb := engine.NewCellTable(75008)
			st, ix := g.CellStore(tb, G, D, D), g.CellStore(tb, 1, ID, 0)
			var ids, lens []int
			var ks, vs, xs []engine.Tensor
			for j := 0; j < B; j++ {
				k, v := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16), g.Cast(g.FromFloats(rnd(G*n*D, int64(181+j)), 1, G, n, D), engine.F16)
				x := g.Cast(g.FromFloats(rnd(n*ID, int64(281+j)), 1, 1, n, ID), engine.F16)
				id, ok := tb.Add(1)
				if !ok {
					t.Fatal("no block")
				}
				st.Write(id, 0, k, v)
				ix.Write(id, 0, x, nil)
				ids, lens = append(ids, id), append(lens, n)
				ks, vs, xs = append(ks, k), append(vs, v), append(xs, x)
			}
			st.On(ids)
			ix.On(ids)
			p, px := g.PoolKV(ks, vs, G, D, D, n), g.PoolKV(xs, make([]engine.Tensor, B), 1, ID, 0, n)
			q, iq := g.FromFloats(rnd(B*H*D, 331), B, H, 1, D), g.FromFloats(rnd(B*IH*ID, 332), B, IH, ID)
			g.Eval(q, iq)
			pool := func() engine.Tensor {
				s := g.Mean(g.ReLU(g.StridedScores(iq, px.Tensors()[0], r, r-1, n/r)), 1)
				picks, sv := g.PickBlocks(s, ends(lens), r, budget/r)
				return p.(engine.PickedPool).AttendPicked(q, lens, 0.06, picks, sv, r, budget+r)
			}
			cells := func() engine.Tensor {
				s := g.Mean(g.ReLU(ix.GroupScores(iq, r)), 1)
				return st.Attend(q, lens, 0.06, ix.PickGroups(s, lens, r, budget/r))
			}
			a, b := g.Floats(pool()), g.Floats(cells())
			worst, size := 0.0, 0.0
			for i := range a {
				worst, size = math.Max(worst, math.Abs(float64(a[i]-b[i]))), math.Max(size, math.Abs(float64(a[i])))
			}
			t.Logf("B %d n %5d: largest difference %.2g of values up to %.2g", B, n, worst, size)
			for _, x := range []struct {
				name string
				f    func() engine.Tensor
			}{{"pool ", pool}, {"cells", cells}, {"pool ", pool}, {"cells", cells}} {
				start := time.Now()
				for i := 0; i < reps; i++ {
					outs := make([]engine.Tensor, layers)
					for l := range outs {
						outs[l] = x.f()
					}
					g.Eval(outs...)
					g.Floats(outs[layers-1])
				}
				t.Logf("B %d n %5d %s: %.3f ms a step of %d layers", B, n, x.name, time.Since(start).Seconds()*1000/reps, layers)
			}
			// As decoding runs: recorded once, then replayed.
			offs, toks := ends(lens), make([]int32, B)
			for _, x := range []struct {
				name string
				f    func() engine.Tensor
			}{{"pool ", pool}, {"cells", cells}, {"pool ", pool}, {"cells", cells}} {
				stack := g.Add(g.FromFloats(rnd(B*16, 71), B, 16), g.FromFloats(make([]float32, B*16), B, 16))
				g.Pin(stack)
				g.Floats(stack)
				moved := g.BeginBatchStep(offs, []engine.Tensor{stack})
				if moved == nil {
					t.Fatal("no recording")
				}
				sum := x.f()
				for l := 1; l < layers; l++ {
					sum = g.Add(sum, x.f())
				}
				step, first := g.EndBatchStep(g.FromInt32(toks, B), g.Reshape(sum, B, H*D), []engine.Tensor{g.ScalarMul(moved[0], 1)})
				if step == nil {
					t.Fatal("the step was not recorded")
				}
				var out []float32
				start := time.Now()
				for i := 0; i < reps; i++ {
					out = step.RunRows(toks, offs)
				}
				took := time.Since(start).Seconds() * 1000 / reps
				diffOK(t, "replayed", 1e-3, out, first)
				t.Logf("B %d n %5d %s: %.3f ms a replayed step of %d layers", B, n, x.name, took, layers)
				step.Close()
			}
		}()
	}
}
