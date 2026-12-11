//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A POOL READ WITH ITS HIDDEN BLOCKS SKIPPED HAS THE BITS OF THE POOL READ
// WHOLE (scripts/ggml-patches/fattn-live.py, MEMDOORLLM_GGML_FA_LIVE).
//
// Four rows over a ring of 672 slots, 300 of them written, heads of 128,
// 4 query heads on 2 key heads. The rows' masks: the first 100 slots; a
// band from 130 to 289; a band that wraps, 600 to 671 and 0 to 39; every
// slot hidden. RelAttendPool with the flag gives, bit for bit, what it
// gives without. Skipped where ggml has no patch (the CPU among them).
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run HiddenBlocksSkipped -v
func TestAPoolReadWithItsHiddenBlocksSkippedHasTheBitsOfThePoolReadWhole(t *testing.T) {
	const B, H, G, D, dr, R, n, room = 4, 4, 2, 128, 4, 8, 300, 672
	visible := []func(i int) bool{
		func(i int) bool { return i < 100 },
		func(i int) bool { return i >= 130 && i < 290 },
		func(i int) bool { return i >= 600 || i < 40 },
		func(i int) bool { return false },
	}
	var outs [][]byte
	for _, live := range []string{"0", "1"} {
		t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
		t.Setenv("MEMDOORLLM_GGML_FA_LIVE", live)
		g := New()
		if !g.fattnLivePatched() {
			g.Close()
			t.Skip("no fattn-live patch in this ggml")
		}
		g.ReserveCache(128)
		pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
		var ks, vs, qs, rels, sinks []engine.Tensor
		for j := 0; j < B; j++ {
			ks = append(ks, g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16))
			vs = append(vs, g.AppendValuesT(g.Cast(g.FromFloats(rnd(G*(n-1)*D, int64(81+j)), 1, G, n-1, D), engine.F16),
				g.Cast(g.FromFloats(rnd(G*D, int64(91+j)), 1, G, 1, D), engine.F16)))
			qs = append(qs, g.FromFloats(rnd(H*D, int64(131+j)), 1, 1, H, D))
			rels = append(rels, g.FromFloats(rnd(H*dr, int64(141+j)), 1, 1, H, dr))
			sinks = append(sinks, g.FromFloats(rnd(H, int64(151+j)), 1, 1, H))
		}
		kp, vp := g.RelPool(ks, vs, n, room)
		join := func(ts []engine.Tensor, shape ...int) engine.Tensor {
			out := ts[0]
			for _, x := range ts[1:] {
				out = g.Concat(out, x, 1)
			}
			return g.Reshape(out, shape...)
		}
		idx := make([]int32, room)
		hidden := make([]float32, B*room)
		for i := range idx {
			idx[i] = int32(i % (R + 2)) // R+1 among them: a slot with no bias
			for j, see := range visible {
				if !see(i) {
					hidden[j*room+i] = float32(math.Inf(-1))
				}
			}
		}
		out := g.RelAttendPool(join(qs, B, H, 1, D), kp, vp, join(rels, B, 1, H, dr), pj, join(sinks, B, 1, H),
			g.FromInt32(idx, room), g.FromFloats(hidden, B, 1, 1, room), 0, room, 0.2, 1)
		if out == nil {
			g.Close()
			t.Fatal("RelAttendPool read no pool by flash attention")
		}
		outs = append(outs, g.Bytes(out))
		f := g.Floats(out)
		for j := 0; j < B; j++ {
			_, largest := maxAbs(f[j*H*D : (j+1)*H*D])
			t.Logf("MEMDOORLLM_GGML_FA_LIVE=%s row %d: largest %g", live, j, largest)
		}
		g.Close()
	}
	if fmt.Sprint(outs[0]) != fmt.Sprint(outs[1]) {
		t.Error("the pool read with its hidden blocks skipped is not, bit for bit, the pool read whole")
	}
}
