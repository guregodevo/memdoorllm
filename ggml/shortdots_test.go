//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE SHORT DOTS ADD IN THE LANES' ORDER, WITHIN ROUNDING OF THE MATMUL.
//
// MEMDOORLLM_GGML_SHORTDOTS=1: a chunk's WeightedSum and DepthMix are products
// and adds (laneDot). Their sums are a float32 reference's that adds in
// mul_mat_vec_f's lane order, to the bit, on every backend; they are the
// matmul's within float rounding of the terms.
func TestTheShortDotsAddInTheLanesOrder(t *testing.T) {
	const L, D = 5, 64
	for _, S := range []int{1, 2, 3, 8, 9, 24, 70} {
		t.Run(fmt.Sprintf("S=%d", S), func(t *testing.T) {
			g := New()
			defer g.Close()
			y := rnd(L*S*D, int64(3+S))
			for i := range y {
				y[i] *= float32(math.Pow(10, float64(i%7-3))) // magnitudes 1e-3 to 1e3
			}
			w := rnd(L*S, int64(11+S))
			sum := func(short string) []float32 {
				t.Setenv("MEMDOORLLM_GGML_SHORTDOTS", short)
				return g.Floats(g.WeightedSum(g.FromFloats(y, 1, L, S, D), g.FromFloats(w, 1, L, S)))
			}
			matmul, short := sum(""), sum("1")
			for l := 0; l < L; l++ {
				for d := 0; d < D; d++ {
					i := l*D + d
					term := func(s int) float32 { return float32(y[(l*S+s)*D+d] * w[l*S+s]) }
					if want := laneOrder(S, term); math.Float32bits(short[i]) != math.Float32bits(want) {
						t.Fatalf("token %d element %d: short dots %g, lane order %g", l, d, short[i], want)
					}
					var mag float64
					for s := 0; s < S; s++ {
						mag += math.Abs(float64(term(s)))
					}
					if diff := math.Abs(float64(short[i] - matmul[i])); diff > 1e-6*mag {
						t.Fatalf("token %d element %d: short dots %g, matmul %g", l, d, short[i], matmul[i])
					}
				}
			}
		})
	}
}

// laneOrder is the sum of S terms as laneDot adds them, each add rounded.
func laneOrder(S int, term func(int) float32) float32 {
	pairs := (S + 1) / 2
	lanes := make([]float32, min(pairs, 32))
	for t := range lanes {
		first := true
		for c := t; c < pairs; c += 32 {
			for _, s := range []int{2 * c, 2*c + 1} {
				if s >= S {
					continue
				}
				if first {
					lanes[t], first = term(s), false
				} else {
					lanes[t] = float32(lanes[t] + term(s))
				}
			}
		}
	}
	for o := 16; o >= 1; o >>= 1 {
		for i := 0; i < o && i+o < len(lanes); i++ {
			lanes[i] = float32(lanes[i] + lanes[i+o])
		}
		lanes = lanes[:min(len(lanes), o)]
	}
	return lanes[0]
}

// A chunk's DepthMix with the short dots is the matmul's within rounding,
// for one query and for several, a chunk and one token. On a GPU the
// matmul's scores are cuBLAS's in TF32 for several queries: there within
// its rounding.
func TestTheShortDotsMixTheStatesAsTheMatmul(t *testing.T) {
	const S, D = 9, 128
	for _, c := range []struct{ L, Q int }{{6, 1}, {6, 3}, {1, 3}} {
		t.Run(fmt.Sprintf("L=%d,Q=%d", c.L, c.Q), func(t *testing.T) {
			g := New()
			defer g.Close()
			stack := rnd(c.L*S*D, int64(5+c.Q))
			q := rnd(D*c.Q, int64(9+c.Q))
			mix := func(short string) []float32 {
				t.Setenv("MEMDOORLLM_GGML_SHORTDOTS", short)
				return g.Floats(g.DepthMix(g.FromFloats(stack, 1, c.L, S, D), g.FromFloats(q, D, c.Q)))
			}
			matmul, short := mix(""), mix("1")
			if len(short) != c.L*c.Q*D {
				t.Fatalf("%d values, want %d", len(short), c.L*c.Q*D)
			}
			for i := range matmul {
				l, d := i/(c.Q*D), i%D
				var mag float64 // the weights are a softmax: the states bound the terms
				for s := 0; s < S; s++ {
					mag += math.Abs(float64(stack[(l*S+s)*D+d]))
				}
				tol := 1e-6
				if !g.cpu {
					tol = 4e-3 // TF32
				}
				if diff := math.Abs(float64(short[i] - matmul[i])); diff > tol*mag {
					t.Fatalf("value %d: short dots %g, matmul %g", i, short[i], matmul[i])
				}
			}
		})
	}
}

// With the short dots a token's DepthMix and WeightedSum are the same bits
// alone and among others (a batch's rows, a prompt's tokens), on every
// backend: 1, 3 and 4 queries (the attention's, a full layer's three, the
// loop's messages), 1 to 14 states. The scores with the states as the
// matmul's columns parted a token alone from one of a chunk of 4 on the CPU,
// at 4 queries.
func TestTheShortDotsGiveATokenTheSameBitsAloneAndInABatch(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_SHORTDOTS", "1")
	const L, D = 7, 64
	g := New()
	defer g.Close()
	for _, Q := range []int{1, 3, 4} {
		for S := 1; S <= 14; S++ {
			stack := rnd(L*S*D, int64(21+S*10+Q))
			q := rnd(D*Q, int64(31+Q))
			w := rnd(L*S, int64(41+S))
			mix := g.Floats(g.DepthMix(g.FromFloats(stack, 1, L, S, D), g.FromFloats(q, D, Q)))
			sum := g.Floats(g.WeightedSum(g.FromFloats(stack, 1, L, S, D), g.FromFloats(w, 1, L, S)))
			for l := 0; l < L; l++ {
				one := stack[l*S*D : (l+1)*S*D]
				mix1 := g.Floats(g.DepthMix(g.FromFloats(one, 1, 1, S, D), g.FromFloats(q, D, Q)))
				sum1 := g.Floats(g.WeightedSum(g.FromFloats(one, 1, 1, S, D), g.FromFloats(w[l*S:(l+1)*S], 1, 1, S)))
				for i := range mix1 {
					if a, b := mix[l*Q*D+i], mix1[i]; math.Float32bits(a) != math.Float32bits(b) {
						t.Fatalf("Q=%d S=%d token %d mix value %d: among %d %g, alone %g", Q, S, l, i, L, a, b)
					}
				}
				for i := range sum1 {
					if a, b := sum[l*D+i], sum1[i]; math.Float32bits(a) != math.Float32bits(b) {
						t.Fatalf("S=%d token %d sum value %d: among %d %g, alone %g", S, l, i, L, a, b)
					}
				}
			}
		}
	}
}

// THE EXPERTS' SUM ADDS THEIR ROWS IN TURN, THE SAME ALONE AND IN A BATCH.
//
// MEMDOORLLM_GGML_MOE_REDUCE=1 with the short dots: WeightedSum is row 0's
// product plus row 1's, plus row 2's, in llama.cpp's node order for a
// mixture of experts, which ggml-cuda runs as one kernel. Each product and
// add rounded on the CPU, to the bit; within rounding of the terms where
// the fused kernel may fuse a product into its add. A token's sum is the
// same bits alone and among others. Past 15 rows, laneDot as before.
func TestTheExpertsSumAddsTheirRowsInTurn(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_SHORTDOTS", "1")
	t.Setenv("MEMDOORLLM_GGML_MOE_REDUCE", "1")
	const L, D = 6, 64
	g := New()
	defer g.Close()
	for _, K := range []int{2, 3, 8, 15, 16} {
		t.Run(fmt.Sprintf("K=%d", K), func(t *testing.T) {
			y := rnd(L*K*D, int64(5+K))
			for i := range y {
				y[i] *= float32(math.Pow(10, float64(i%7-3)))
			}
			w := rnd(L*K, int64(13+K))
			sum := g.Floats(g.WeightedSum(g.FromFloats(y, 1, L, K, D), g.FromFloats(w, 1, L, K)))
			for l := 0; l < L; l++ {
				one := g.Floats(g.WeightedSum(g.FromFloats(y[l*K*D:(l+1)*K*D], 1, 1, K, D), g.FromFloats(w[l*K:(l+1)*K], 1, 1, K)))
				for d := 0; d < D; d++ {
					i := l*D + d
					if math.Float32bits(sum[i]) != math.Float32bits(one[d]) {
						t.Fatalf("token %d element %d: among %d %g, alone %g", l, d, L, sum[i], one[d])
					}
					term := func(k int) float32 { return float32(y[(l*K+k)*D+d] * w[l*K+k]) }
					want := laneOrder(K, term)
					if K <= moeReduceMax {
						want = term(0) + term(1)
						for k := 2; k < K; k++ {
							want += term(k)
						}
					}
					var mag float64
					for k := 0; k < K; k++ {
						mag += math.Abs(float64(term(k)))
					}
					if g.cpu || K > moeReduceMax {
						if math.Float32bits(sum[i]) != math.Float32bits(want) {
							t.Fatalf("token %d element %d: %g, rows in turn %g", l, d, sum[i], want)
						}
					} else if diff := math.Abs(float64(sum[i] - want)); diff > 1e-6*mag {
						t.Fatalf("token %d element %d: %g, rows in turn %g", l, d, sum[i], want)
					}
				}
			}
		})
	}
}
