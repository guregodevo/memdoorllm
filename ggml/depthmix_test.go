//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE FUSED DEPTH MIX IS THE DEPTH MIX OF THE BLOCKS AND x's NORM.
//
// 1 and 5 blocks of 256, 1 and 3 queries, a token alone and a chunk of 37:
// DepthMixRMS (llama.cpp's nodes, one kernel on CUDA) is within 1e-5 of the
// largest output of the mix computed in Go: each query's softmax over the
// blocks and RMS(x), scaled by 1/sqrt(D), weighing them. The CPU has no fused
// form: nil. With 3 queries the kernel writes the order the mix is read in
// (scripts/ggml-patches/depth-mix-rows.py), a permute and a copy without it.
func TestDepthMixRMSIsTheDepthMixOfTheBlocksAndTheNorm(t *testing.T) {
	const D, eps = 256, 1e-6
	for _, B := range []int{1, 5} {
		for _, Q := range []int{1, 3} {
			for _, L := range []int{1, 37} {
				t.Run(fmt.Sprintf("B%d-Q%d-L%d", B, Q, L), func(t *testing.T) {
					g := New()
					defer g.Close()
					bv := rnd(L*B*D, int64(7*B+Q))
					x := rnd(L*D, int64(11*L+B))
					for i := range x {
						x[i] *= 3
					}
					qv := rnd(D*Q, int64(13*Q))
					queryT := g.FromFloats(qv, D, Q)
					g.Pin(queryT) // a weight, as the model's queries are
					got := g.DepthMixRMS(g.FromFloats(bv, 1, L, B, D), g.FromFloats(x, 1, L, D), eps, queryT)
					if g.cpu {
						if got != nil {
							t.Fatal("the CPU has no fused depth mix")
						}
						return
					}
					if got == nil {
						t.Fatal("nil on a GPU")
					}
					want := depthMixInGo(bv, x, qv, L, B, D, Q, eps)
					_, largest := maxAbs(want)
					diffOK(t, "depth mix", 1e-5*largest, g.Floats(got), want)
				})
			}
		}
	}
}

// THE DEPTH MIX'S WEIGHTED NORM IS THE NORM OF THE MIX.
//
// A layer normalizes its mix of one query by a weight row (InputNorm,
// PostNorm); on CUDA the depth mix kernel takes that norm too
// (scripts/ggml-patches/depth-mix-weighted-norm.py). 1 and 5 blocks of 256, a
// token alone, 12 and 37: the mix's RMSNorm with a weight is within 1e-5 of
// the largest output of the mix, normalized and weighted, computed in Go;
// with MEMDOORLLM_GGML_DEPTH_MIX_NORM=0 (the norm a kernel of its own) too.
func TestTheDepthMixsWeightedNormIsTheNormOfTheMix(t *testing.T) {
	const D, eps, normEps = 256, 1e-6, 1e-5
	for _, off := range []bool{false, true} {
		for _, B := range []int{1, 5} {
			for _, L := range []int{1, 12, 37} {
				t.Run(fmt.Sprintf("off%v-B%d-L%d", off, B, L), func(t *testing.T) {
					if off {
						t.Setenv("MEMDOORLLM_GGML_DEPTH_MIX_NORM", "0")
					}
					g := New()
					defer g.Close()
					bv := rnd(L*B*D, int64(7*B+1))
					x := rnd(L*D, int64(11*L+B))
					qv := rnd(D, 13)
					w := rnd(D, 17)
					queryT, wt := g.FromFloats(qv, D, 1), g.FromFloats(w, D)
					g.Pin(queryT, wt)
					mix := g.DepthMixRMS(g.FromFloats(bv, 1, L, B, D), g.FromFloats(x, 1, L, D), eps, queryT)
					if mix == nil {
						t.Skip("no fused depth mix on the CPU")
					}
					got := g.Floats(g.RMSNorm(mix, wt, normEps))
					want := depthMixInGo(bv, x, qv, L, B, D, 1, eps)
					for l := 0; l < L; l++ {
						row := want[l*D : (l+1)*D]
						ss := 0.0
						for _, v := range row {
							ss += float64(v) * float64(v)
						}
						r := 1 / math.Sqrt(ss/D+normEps)
						for d := range row {
							row[d] = float32(float64(row[d]) * r * float64(w[d]))
						}
					}
					_, largest := maxAbs(want)
					diffOK(t, "the mix's norm", 1e-5*largest, got, want)
				})
			}
		}
	}
}

// depthMixInGo is the depth mix in float64 -> [L, Q, D].
func depthMixInGo(blocks, x, queryT []float32, L, B, D, Q int, eps float64) []float32 {
	out := make([]float32, L*Q*D)
	for l := 0; l < L; l++ {
		states := make([][]float64, B+1)
		for r := 0; r < B; r++ {
			states[r] = make([]float64, D)
			for d := range states[r] {
				states[r][d] = float64(blocks[(l*B+r)*D+d])
			}
		}
		ss := 0.0
		for d := 0; d < D; d++ {
			ss += float64(x[l*D+d]) * float64(x[l*D+d])
		}
		norm := 1 / math.Sqrt(ss/float64(D)+eps)
		states[B] = make([]float64, D)
		for d := range states[B] {
			states[B][d] = float64(x[l*D+d]) * norm
		}
		for q := 0; q < Q; q++ {
			p := make([]float64, B+1)
			top := math.Inf(-1)
			for r, s := range states {
				for d := 0; d < D; d++ {
					p[r] += s[d] * float64(queryT[d*Q+q])
				}
				p[r] /= math.Sqrt(float64(D))
				top = math.Max(top, p[r])
			}
			sum := 0.0
			for r := range p {
				p[r] = math.Exp(p[r] - top)
				sum += p[r]
			}
			for d := 0; d < D; d++ {
				v := 0.0
				for r, s := range states {
					v += p[r] / sum * s[d]
				}
				out[(l*Q+q)*D+d] = float32(v)
			}
		}
	}
	return out
}
