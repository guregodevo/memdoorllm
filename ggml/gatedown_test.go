//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// The gates' norms and down projections as one kernel (gate-down.py) are as
// close to the CPU's gates, in f32, as the five kernels they replace: norms,
// two products and an add. Past one token both are 0.016 to 0.021 off on an
// RTX 5090: the gates' product of several columns goes to cuBLAS, which
// rounds f32 as TF32; at one token both are within 1e-5.
func TestTheGatesDownAsOneKernelIsTheFives(t *testing.T) {
	const D, rank = 256, 64
	g := New()
	defer g.Close()
	if g.cpu || !g.gateDownPatched() {
		t.Skip("needs ggml-cuda with gate-down.py")
	}
	t.Setenv("MEMDOORLLM_GGML_DEVICE", "cpu")
	c := New()
	defer c.Close()
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
	t.Setenv("MEMDOORLLM_GGML_GATE_TAIL", "1")
	type gates struct{ downs, forgets, admits []engine.Tensor }
	made := func(b *Backend) gates {
		weight := func(seed int64, shape ...int) engine.Tensor {
			n := 1
			for _, d := range shape {
				n *= d
			}
			w := b.FromFloats(rnd(n, seed), shape...)
			b.Pin(w)
			return w
		}
		var w gates
		for i := 0; i < 3; i++ {
			w.downs = append(w.downs, weight(int64(10+i), 2*D, rank))
			w.forgets = append(w.forgets, weight(int64(20+i), rank, D))
			w.admits = append(w.admits, weight(int64(30+i), rank, D))
		}
		return w
	}
	gw, cw := made(g), made(c)
	for _, L := range []int{1, 5, 8, 16} {
		for _, n := range []int{1, 3} {
			for _, shared := range []bool{false, true} {
				t.Run(fmt.Sprintf("L=%d n=%d shared=%v", L, n, shared), func(t *testing.T) {
					mix := func(b *Backend, w gates, on string) []float32 {
						t.Setenv("MEMDOORLLM_GGML_GATE_DOWN", on)
						hShape, hn := []int{1, L, n, D}, L*n*D
						if shared {
							hShape, hn = []int{1, L, D}, L*D
						}
						h := b.FromFloats(rnd(hn, 41), hShape...)
						msgs := b.Slice(b.FromFloats(rnd(L*4*D, 43), 1, L, 4, D), 2, 0, n)
						out := b.GateMixRows(h, msgs, w.downs[:n], w.forgets[:n], w.admits[:n], 1e-6)
						if out == nil {
							t.Fatal("no gate mix")
						}
						return b.Floats(out)
					}
					cpu := mix(c, cw, "0")
					off := func(got []float32) float64 {
						worst := 0.0
						for i := range cpu {
							worst = max(worst, math.Abs(float64(got[i]-cpu[i]))/(1+math.Abs(float64(cpu[i]))))
						}
						return worst
					}
					fives, one := off(mix(g, gw, "0")), off(mix(g, gw, "1"))
					t.Logf("off the CPU: five kernels %.2g, one %.2g", fives, one)
					if one > fives*1.1+1e-5 {
						t.Errorf("one kernel %.2g off the CPU, five kernels %.2g", one, fives)
					}
				})
			}
		}
	}
}
