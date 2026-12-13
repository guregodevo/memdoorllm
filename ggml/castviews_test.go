//go:build ggml

package ggml

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A TRANSPOSE CAST IN ONE COPY IS THE CAST OF THE TRANSPOSE.
//
// MEMDOORLLM_GGML_CAST_VIEWS=1 casts a permuted view in one copy: the same
// f16 values bit for bit as the f32 transpose cast after it, one rounding
// either way. A prompt's keys [1, L, G, D] go to the cache's [1, G, L, D],
// also from a slice of a larger tensor (a conversation's row of a batch).
// Off, or where the order does not change, it is nil.
func TestATransposeCastInOneCopyIsTheCastOfTheTranspose(t *testing.T) {
	const L, G, D = 37, 8, 128
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(3*L*G*D, 81), 1, 3*L, G, D)
	for _, from := range []int{0, L} {
		t.Run(fmt.Sprintf("row at %d", from), func(t *testing.T) {
			row := g.Slice(x, 1, from, from+L)
			t.Setenv("MEMDOORLLM_GGML_CAST_VIEWS", "1")
			once := g.TransposeCast(row, engine.F16, 0, 2, 1, 3)
			if once == nil {
				t.Fatal("no transpose cast")
			}
			if s := once.Shape(); len(s) != 4 || s[1] != G || s[2] != L || s[3] != D {
				t.Fatalf("shape %v", s)
			}
			want := g.Floats(g.Cast(g.Transpose(row, 0, 2, 1, 3), engine.F16))
			got := g.Floats(once)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("value %d: one copy %g, transpose then cast %g", i, got[i], want[i])
				}
			}
		})
	}
	t.Setenv("MEMDOORLLM_GGML_CAST_VIEWS", "0")
	if g.TransposeCast(x, engine.F16, 0, 2, 1, 3) != nil {
		t.Fatal("off, yet a transpose cast")
	}
	t.Setenv("MEMDOORLLM_GGML_CAST_VIEWS", "1")
	if g.TransposeCast(g.FromFloats(rnd(G*D, 82), 1, 1, G, D), engine.F16, 0, 2, 1, 3) != nil {
		t.Fatal("a transpose that moves no value, yet a transpose cast")
	}
}
