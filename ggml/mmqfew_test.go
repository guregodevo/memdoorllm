//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// A FEW-ROW MATMUL OF Q4_1 WEIGHTS IS THE CPU'S, on CUDA with
// scripts/ggml-patches/mmq-few.py.
//
// The decode shapes of Qwen3.8-27B (K 5,120 into 2,048 rows, K 17,408 into
// 1,024) against 4 to 24 rows of input, the range the kernel takes, and 2
// and 25, which stay on MMVQ and MMQ: each against the pure-Go CPU backend
// (the oracle), with the few-row kernel on and off.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run FewRow -v
func TestAFewRowMatmulOfQ41WeightsIsTheCPUs(t *testing.T) {
	g := New()
	defer g.Close()
	if g.cpu || !MMQFewPatched() {
		t.Skip("the few-row kernel is ggml-cuda's (scripts/ggml-patches/mmq-few.py)")
	}
	defer SetMMQFew(SetMMQFew(true))
	c := cpu.New()
	const gs, bits = 64, 4
	for _, sh := range []struct{ out, in int }{{2048, 5120}, {1024, 17408}} {
		P, G := sh.in*bits/32, sh.in/gs
		raw := rndPackedU32(sh.out*P, 11)
		sc, bi := rnd(sh.out*G, 12), rnd(sh.out*G, 13)
		gW, cW := g.FromRaw(engine.U32, raw, sh.out, P), c.FromRaw(engine.U32, raw, sh.out, P)
		gS, gB := g.Cast(g.FromFloats(sc, sh.out, G), engine.F16), g.Cast(g.FromFloats(bi, sh.out, G), engine.F16)
		cS, cB := c.FromFloats(sc, sh.out, G), c.FromFloats(bi, sh.out, G)
		for _, rows := range []int{2, 4, 8, 9, 16, 20, 24, 25} {
			x := rnd(rows*sh.in, int64(100+rows))
			want := c.Floats(c.QuantMatmul(c.FromFloats(x, 1, rows, sh.in), cW, cS, cB, true, gs, bits))
			for _, on := range []bool{true, false} {
				SetMMQFew(on)
				got := g.Floats(g.QuantMatmul(g.FromFloats(x, 1, rows, sh.in), gW, gS, gB, true, gs, bits))
				relOK(t, fmt.Sprintf("QuantMatmul %dx%d, %d rows, few-row %v", sh.out, sh.in, rows, on), 1.5e-2, got, want)
			}
		}
		if typ := int(gW.(*tensor).q4.t._type); typ != 3 {
			t.Errorf("the weight is type %d, want 3 (Q4_1)", typ)
		}
	}
}
