//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A NORM AND THE GATE MIX READ A CUT AS A VIEW AS THEY READ IT COPIED.
//
// Inkling 2 cuts its joint key and value convolution's output into keys
// and values, and its four messages into the three the gates take. With
// MEMDOORLLM_GGML_SLICE_VIEWS=1 the cuts are strided views (SliceView):
// the keys' clip, the values' norm and the gate mix read them through
// their strides. The values are those of the copies, bit for bit.
func TestANormAndTheGateMixReadACutViewAsTheCopy(t *testing.T) {
	const L, G, D, rank = 21, 2, 64, 8
	g := New()
	defer g.Close()
	t.Setenv("MEMDOORLLM_GGML_SLICE_VIEWS", "1")
	same := func(t *testing.T, what string, view, copied engine.Tensor) {
		t.Helper()
		got, want := g.Floats(view), g.Floats(copied)
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: value %d: view %g, copy %g", what, i, got[i], want[i])
			}
		}
	}
	// The ops make a computed result, as the convolution makes kv: a view of
	// a leaf is copied (SliceView), which would test nothing.
	kv := g.ScalarMul(g.FromFloats(rnd(L*2*G*D, 91), 1, L, 2*G*D), 1)
	for i, part := range [][2]int{{0, G * D}, {G * D, 2 * G * D}} {
		t.Run(fmt.Sprintf("part %d", i), func(t *testing.T) {
			view := g.SliceView(kv, 2, part[0], part[1])
			if view == nil {
				t.Fatal("no view")
			}
			copied := g.Slice(kv, 2, part[0], part[1])
			same(t, "clip", g.L2Clip(g.Reshape(view, 1, L, G, D), 0.7), g.L2Clip(g.Reshape(copied, 1, L, G, D), 0.7))
			same(t, "norm", g.RMS(g.Reshape(view, 1, L, G, D), 1e-6), g.RMS(g.Reshape(copied, 1, L, G, D), 1e-6))
		})
	}
	weight := func(seed int64, shape ...int) engine.Tensor {
		w := g.FromFloats(rnd(shape[0]*shape[1], seed), shape...)
		g.Pin(w)
		return w
	}
	var downs, forgets, admits []engine.Tensor
	for i := 0; i < 3; i++ {
		downs = append(downs, weight(int64(10+i), 2*D, rank))
		forgets = append(forgets, weight(int64(20+i), rank, D))
		admits = append(admits, weight(int64(30+i), rank, D))
	}
	t.Setenv("MEMDOORLLM_GGML_GATES_IN_PLACE", "1")
	msgs := g.ScalarMul(g.FromFloats(rnd(L*4*D, 43), 1, L, 4, D), 1)
	h := g.FromFloats(rnd(L*D, 41), 1, L, D)
	view := g.SliceView(msgs, 2, 0, 3)
	if view == nil {
		t.Fatal("no view of the messages")
	}
	mixView := g.GateMixRows(h, view, downs, forgets, admits, 1e-6)
	mixCopy := g.GateMixRows(h, g.Slice(msgs, 2, 0, 3), downs, forgets, admits, 1e-6)
	if mixView == nil || mixCopy == nil {
		t.Fatal("no gate mix")
	}
	same(t, "gate mix", mixView, mixCopy)
}
