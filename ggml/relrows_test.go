//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A POOL OF ROWS READS AS EACH CONVERSATION'S OWN CACHES.
//
// Three conversations of 71, 42 and 56 tokens, 2 key heads of 32: their
// key and value caches (by Concat and AppendValuesT) go into a pool with
// every row's next token at slot 71, each conversation's new key and value
// are written there, and one RelAttendPool reads every row from slot 0
// (full) or from the window's start (a window of 16) to 256. Each row is
// RelAttend's of that conversation alone, over its own caches with the
// token appended; a row taken back from the pool holds what the
// conversation's caches hold. With f16 caches and with MEMDOORLLM_KV=q8_0
// (Q8_0 keys, f16 values in both).
func TestARelPoolReadsAsEachConversationsOwn(t *testing.T) {
	const H, G, dr, R, at, room = 4, 2, 4, 8, 70, 512
	lens := []int{70, 41, 55}
	B := len(lens)
	for _, fa := range []string{"0", "1"} {
		for _, kv := range []string{"f16", "q8_0"} {
			for _, window := range []int{0, 16} {
				// Flash attention over the pool: heads of 128 (CUDA builds its
				// kernels with a bias for 64 and 128), its f16 rounding.
				D, tol := 32, 1e-5
				if fa == "1" {
					D, tol = 128, 1e-2
				}
				t.Run(fmt.Sprintf("MEMDOORLLM_GGML_REL_FA_POOL=%s,MEMDOORLLM_KV=%s,window=%d", fa, kv, window), func(t *testing.T) {
					t.Setenv(kvEnv, kv)
					t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", fa)
					g := New()
					defer g.Close()
					tol := tol
					if !g.cpu {
						// ggml-cuda multiplies f16 values in f16 (cuBLAS's
						// CUBLAS_COMPUTE_16F), its output f16's 11 bits: the
						// window of a row alone (a view at an odd slot) and
						// the pool's take other kernels and round apart, by
						// 3.9e-4 at most of 0.46 (RTX 5090, ggml b13070).
						tol = max(tol, 2e-3)
					}
					g.ReserveCache(128)
					pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
					var ks, vs, kNew, vNew, qs, rels, sinks []engine.Tensor
					var want [][]float32
					var full [][2]engine.Tensor
					for j, n := range lens {
						kc := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16)
						vc := g.Cast(g.FromFloats(rnd(G*n*D, int64(81+j)), 1, G, n, D), engine.F16)
						kc = g.Concat(kc, g.Cast(g.FromFloats(rnd(G*D, int64(91+j)), 1, G, 1, D), engine.F16), 2)
						vc = g.AppendValuesT(vc, g.Cast(g.FromFloats(rnd(G*D, int64(101+j)), 1, G, 1, D), engine.F16))
						kn, vn := g.FromFloats(rnd(G*D, int64(111+j)), 1, 1, G, D), g.FromFloats(rnd(G*D, int64(121+j)), 1, 1, G, D)
						q := g.FromFloats(rnd(H*D, int64(131+j)), 1, H, 1, D)
						rel := g.FromFloats(rnd(H*dr, int64(141+j)), 1, 1, H, dr)
						sk := g.FromFloats(rnd(H, int64(151+j)), 1, 1, H)
						ks, vs = append(ks, kc), append(vs, vc)
						kNew, vNew, qs, rels, sinks = append(kNew, kn), append(vNew, vn), append(qs, q), append(rels, rel), append(sinks, sk)
						k1 := g.Concat(kc, g.Cast(g.Transpose(kn, 0, 2, 1, 3), engine.F16), 2)
						v1 := g.AppendValuesT(vc, g.Cast(g.Transpose(vn, 0, 2, 1, 3), engine.F16))
						one := g.RelAttend(q, k1, v1, rel, pj, sk, n+1, window, 0.2, 1)
						if one == nil {
							t.Fatalf("row %d: RelAttend read no caches in place", j)
						}
						want = append(want, g.Floats(one))
						full = append(full, [2]engine.Tensor{k1, v1})
					}
					kp, vp := g.RelPool(ks, vs, at+1, room)
					join := func(ts []engine.Tensor, shape ...int) engine.Tensor {
						out := ts[0]
						for _, x := range ts[1:] {
							out = g.Concat(out, x, 1)
						}
						return g.Reshape(out, shape...)
					}
					s := at + 1
					slot := g.FromInt32([]int32{int32(s)}, 1)
					cols := make([]int32, B*G*D)
					for i := range cols {
						cols[i] = int32(s + room*i)
					}
					g.RelPoolWrite(kp, vp, join(kNew, 1, B, G, D), join(vNew, 1, B, G, D), slot, g.FromInt32(cols, B*G*D))
					from, to := 0, 256
					if window > 0 {
						from = s - (window - 1)
					}
					n := to - from
					idx := make([]int32, n)
					hidden := make([]float32, B*n)
					for i := range idx {
						d := s - (from + i)
						idx[i] = R
						if d >= 0 && d < R {
							idx[i] = int32(d)
						}
						for j, l := range lens {
							if from+i < s-(l+1) || d < 0 || (window > 0 && d >= window) {
								hidden[j*n+i] = float32(math.Inf(-1))
							}
						}
					}
					var q4 []engine.Tensor
					for _, q := range qs {
						q4 = append(q4, g.Reshape(q, 1, 1, H, D))
					}
					out := g.RelAttendPool(join(q4, B, H, 1, D), kp, vp, join(rels, B, 1, H, dr), pj, join(sinks, B, 1, H),
						g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), from, to, 0.2, 1)
					got := g.Floats(out)
					for j := range lens {
						row := got[j*H*D : (j+1)*H*D]
						_, largest := maxAbs(want[j])
						diffOK(t, fmt.Sprintf("row %d", j), tol*largest, row, want[j])
					}
					for j, l := range lens {
						k, v := g.RelPoolRow(kp, vp, j, s-(l+1), s+1, 0)
						if kt, _ := as(k).cacheLayout(); kt != map[string]string{"f16": "f16", "q8_0": "q8_0"}[kv] {
							t.Errorf("row %d taken back: keys %s", j, kt)
						}
						for i, pair := range [][2]engine.Tensor{{k, full[j][0]}, {v, full[j][1]}} {
							if fmt.Sprint(g.Bytes(pair[0])) != fmt.Sprint(g.Bytes(pair[1])) {
								t.Errorf("row %d taken back: its %s are not the conversation's", j, []string{"keys", "values"}[i])
							}
						}
					}
				})
			}
		}
	}
}

// A CONVERSATION JOINS THE POOLS' ROWS IN ONE FLUSH, ITS CACHES FREED AFTER.
//
// Inside WriteRowsTogether, the keys and values of a conversation of 5
// tokens are written into row 1 of two pools (two layers, RelPoolSetRow, as
// inkling2's VisitCache.Join), each layer's mark (its keys past the first)
// copied to host memory and its caches freed, as VisitCache.keepMarks and
// Join do: one graph computes it all, the rows hold what the same writes
// made one at a time hold, and the host copies hold the marks. With f16 and
// Q8_0 keys, ending at slot 8 (one run) and at 18 of 16 (a ring gone round,
// two runs). A flush for each write, each copy to host and each Free was
// three blocking computes a layer of a conversation joining Inkling 2's
// fixed rows (finding 192).
func TestAConversationJoinsThePoolsRowsInOneFlushItsCachesFreedAfter(t *testing.T) {
	const G, D, n, room, layers = 2, 32, 5, 16, 2
	for _, kv := range []string{"f16", "q8_0"} {
		for _, end := range []int{8, room + 2} {
			t.Run(fmt.Sprintf("MEMDOORLLM_KV=%s,end=%d", kv, end), func(t *testing.T) {
				t.Setenv(kvEnv, kv)
				g := New()
				defer g.Close()
				g.ReserveCache(128)
				pools := func() [][2]engine.Tensor {
					var ps [][2]engine.Tensor
					for l := 0; l < layers; l++ {
						k := g.Cast(g.FromFloats(rnd(G*8*D, int64(1+l)), 1, G, 8, D), engine.F16)
						v := g.Cast(g.FromFloats(rnd(G*8*D, int64(11+l)), 1, G, 8, D), engine.F16)
						kp, vp := g.RelPool([]engine.Tensor{k, nil}, []engine.Tensor{v, nil}, 8, room)
						ps = append(ps, [2]engine.Tensor{kp, vp})
					}
					g.Floats(ps[0][0])
					return ps
				}
				joining := func() [][2]engine.Tensor {
					var cs [][2]engine.Tensor
					for l := 0; l < layers; l++ {
						k := g.Cast(g.FromFloats(rnd(G*n*D, int64(21+l)), 1, G, n, D), engine.F16)
						v := g.Cast(g.FromFloats(rnd(G*n*D, int64(31+l)), 1, G, n, D), engine.F16)
						g.Floats(k)
						g.Floats(v)
						cs = append(cs, [2]engine.Tensor{k, v})
					}
					return cs
				}
				read := func(ps [][2]engine.Tensor) (out [][]float32) {
					for _, p := range ps {
						k, v := g.RelPoolRow(p[0], p[1], 1, end-n, end, end-n)
						out = append(out, g.Floats(k), g.Floats(v))
					}
					return out
				}
				alone, cs := pools(), joining()
				for l, p := range alone {
					g.RelPoolSetRow(p[0], p[1], cs[l][0], cs[l][1], 1, end)
				}
				want := read(alone)
				together, cs := pools(), joining()
				var marks [][]float32
				for _, c := range cs {
					marks = append(marks, g.Floats(g.TrimFront(c[1], 1)))
				}
				hosts := make([]engine.HostCopy, layers)
				g.TakeStats()
				g.WriteRowsTogether(func() {
					for l, p := range together {
						m := g.TrimFront(cs[l][1], 1)
						if hosts[l] = g.ToHost(m); hosts[l] == nil {
							t.Fatalf("layer %d: its mark has no host copy", l)
						}
						g.Free(m)
						g.RelPoolSetRow(p[0], p[1], cs[l][0], cs[l][1], 1, end)
						g.Free(cs[l][0], cs[l][1])
					}
				})
				if s := g.TakeStats(); s.Graphs != 1 {
					t.Errorf("%d graphs computed the writes of %d layers, want 1", s.Graphs, layers)
				}
				for l, h := range hosts {
					if got := g.Floats(g.FromHost(h)); fmt.Sprint(got) != fmt.Sprint(marks[l]) {
						t.Errorf("layer %d: the mark copied to host memory holds %v, want %v", l, got[:4], marks[l][:4])
					}
				}
				got := read(together)
				for i := range want {
					if len(got[i]) != len(want[i]) {
						t.Fatalf("cache %d: %d values, want %d", i, len(got[i]), len(want[i]))
					}
					for x := range want[i] {
						if got[i][x] != want[i][x] {
							t.Fatalf("cache %d, value %d: %v written together, %v one at a time", i, x, got[i][x], want[i][x])
						}
					}
				}
			})
		}
	}
}
