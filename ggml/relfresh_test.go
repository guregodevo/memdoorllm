//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"
)

// THE PROMPTS OF SEVERAL CONVERSATIONS IN ONE ATTENTION ARE EACH ALONE.
//
// 3 conversations of 20 tokens, 4 query heads on 2 key heads of 128, a bias
// extent of 8, a window of 6 or none: RelAttendFresh is within 1% of the
// largest output of the attention computed on the host, each conversation
// over its own keys at positions 0..19. Nil on the CPU (skipped there).
func TestRelAttendFreshIsEachConversationAlone(t *testing.T) {
	relAttendFreshCase(t, 3, 20, 4, 2, 4, 8, []int{0, 6})
}

// At Inkling 2 Mini's shapes: 8 prompts of 100 tokens, 24 query heads on
// 8 key heads, d_rel 16, an extent of 1,024, a window of 1,024 or none.
func TestRelAttendFreshAtInklingShapes(t *testing.T) {
	relAttendFreshCase(t, 8, 100, 24, 8, 16, 1024, []int{0, 1024})
}

func relAttendFreshCase(t *testing.T, B, n, H, G, dr, R int, windows []int) {
	t.Setenv("MEMDOORLLM_INKLING_PROMPT_ROWS", "1")
	const D = 128
	L := B * n
	q, k, v := rnd(L*H*D, 81), rnd(L*G*D, 82), rnd(L*G*D, 83)
	rel, proj, sinks := rnd(L*H*dr, 84), rnd(dr*(R+1), 85), rnd(L*H, 86)
	const scale, relScale = 0.09, 0.7
	for _, window := range windows {
		g := New()
		out := g.RelAttendFresh(g.FromFloats(q, 1, L, H, D), g.FromFloats(k, 1, L, G, D), g.FromFloats(v, 1, L, G, D),
			g.FromFloats(rel, 1, L, H, dr), g.FromFloats(proj, dr, R+1), g.FromFloats(sinks, 1, L, H), B, window, scale, relScale)
		if out == nil {
			g.Close()
			t.Skip("no RelAttendFresh on this backend")
		}
		got := g.Floats(out)
		g.Close()
		want := make([]float32, L*H*D)
		for c := 0; c < B; c++ {
			for i := 0; i < n; i++ {
				qi := c*n + i
				for h := 0; h < H; h++ {
					kh := h / (H / G)
					var s []float64
					var js []int
					for j := 0; j <= i; j++ {
						d := i - j
						if window > 0 && d >= window {
							continue
						}
						kj := c*n + j
						dot := 0.0
						for e := 0; e < D; e++ {
							dot += float64(q[(qi*H+h)*D+e]) * float64(k[(kj*G+kh)*D+e])
						}
						col := min(d, R)
						b := 0.0
						for e := 0; e < dr; e++ {
							b += float64(rel[(qi*H+h)*dr+e]) * float64(proj[e*(R+1)+col]) * relScale
						}
						s = append(s, scale*dot+b-float64(sinks[qi*H+h]))
						js = append(js, kj)
					}
					top := 0.0
					for _, x := range s {
						top = math.Max(top, x)
					}
					sum := math.Exp(-top)
					for _, x := range s {
						sum += math.Exp(x - top)
					}
					for x, kj := range js {
						p := math.Exp(s[x]-top) / sum
						for e := 0; e < D; e++ {
							want[(qi*H+h)*D+e] += float32(p * float64(v[(kj*G+kh)*D+e]))
						}
					}
				}
			}
		}
		_, largest := maxAbs(want)
		diffOK(t, fmt.Sprintf("window %d", window), 1e-2*largest, got, want)
	}
}
