//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// ATTENTION OVER A ROW'S LAST CELLS IS THE ATTENTION WRITTEN OUT: rows of
// different lengths whose blocks lie between one another's, over all of their
// tokens, over a window one of them has not filled, and with a sink a head,
// against the same attention worked out here in Go.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run RowsLastCells -v
func TestAttentionOverARowsLastCellsIsTheAttentionWrittenOut(t *testing.T) {
	const H, G, D, scale = 4, 2, 128, 0.0884
	g := New()
	defer g.Close()
	tb := engine.NewCellTable(16 * engine.CellBlock)
	st := g.CellStore(tb, G, D, D)
	lens := []int{21, 700, 256}
	B := len(lens)
	half := func(x []float32) []float32 { return g.Floats(g.Cast(g.FromFloats(x, len(x)), engine.F16)) }
	ids, keys, vals := make([]int, B), make([][]float32, B), make([][]float32, B)
	for j, n := range lens {
		ids[j], _ = tb.Add(1)
		keys[j], vals[j] = half(rnd(G*n*D, int64(10+j))), half(rnd(G*n*D, int64(20+j)))
	}
	for part := 0; part < 2; part++ { // turn about: their blocks interleave
		for j, n := range lens {
			lo, hi := part*(n/2), n/2+part*(n-n/2)
			cut := func(x []float32) engine.Tensor {
				return g.Cast(g.Slice(g.FromFloats(x, 1, G, n, D), 2, lo, hi), engine.F16)
			}
			st.Write(ids[j], lo, cut(keys[j]), cut(vals[j]))
		}
	}
	st.On(ids)
	q, sink := rnd(B*H*D, 40), []float32{0.5, -1, 2, 0}
	dot := func(a, b []float32) (v float64) {
		for i := range a {
			v += float64(a[i]) * float64(b[i])
		}
		return v
	}
	for _, c := range []struct {
		name  string
		w     int
		sinks bool
	}{{"every token", 0, false}, {"a window of 300", 300, false}, {"every token and sinks", 0, true}, {"a window of 300 and sinks", 300, true}} {
		if c.sinks {
			g.SetSinks(g.FromFloats(sink, H))
		}
		got := g.Floats(st.AttendLast(g.FromFloats(q, B, H, 1, D), lens, c.w, scale))
		g.SetSinks(nil)
		for j, n := range lens {
			lo := 0
			if c.w > 0 {
				lo = max(0, n-c.w)
			}
			for h := 0; h < H; h++ {
				gh, qq := h/(H/G), q[(j*H+h)*D:(j*H+h+1)*D]
				w, top := make([]float64, n-lo), math.Inf(-1)
				for i := range w {
					o := (gh*n + lo + i) * D
					w[i] = scale * dot(qq, keys[j][o:o+D])
					top = math.Max(top, w[i])
				}
				sum := 0.0
				if c.sinks {
					top = math.Max(top, float64(sink[h]))
					sum = math.Exp(float64(sink[h]) - top)
				}
				for i := range w {
					w[i] = math.Exp(w[i] - top)
					sum += w[i]
				}
				for d := 0; d < D; d++ {
					want := 0.0
					for i := range w {
						want += w[i] / sum * float64(vals[j][(gh*n+lo+i)*D+d])
					}
					if have := float64(got[(j*H+h)*D+d]); math.Abs(have-want) > 2e-3 {
						t.Fatalf("%s: row %d head %d dim %d: %g, written out %g", c.name, j, h, d, have, want)
					}
				}
			}
		}
	}
}
