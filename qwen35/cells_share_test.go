//go:build ggml

package qwen35

import (
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// TWO CONVERSATIONS ON THE SAME BLOCKS EACH READ THEIR OWN TOKENS.
//
// A conversation of 400 tokens in three layers' stores (one of keys alone)
// is shared at 300: two blocks held by both, 44 tokens copied. Both go on,
// then the first is cut back to 200, inside a block both hold, and goes on
// again. Neither reads a token of the other's, in any store.
func TestAConversationCutInsideASharedBlockLeavesTheOtherItsTokens(t *testing.T) {
	old := ShareBlocks
	ShareBlocks = true
	t.Cleanup(func() { ShareBlocks = old })
	const c, d = engine.CellBlock, 8
	b := ggml.New()
	defer b.Close()
	cs := &cells{table: engine.NewCellTable(12 * c), lent: map[int]int{}}
	type layer struct{ hk, dv int }
	layers := []layer{{2, d}, {1, 0}, {1, d}}
	for _, l := range layers {
		cs.pools = append(cs.pools, &cellPool{b.CellStore(cs.table, l.hk, d, l.dv), cs, 0})
	}
	// A token's keys and values are its number, in every head and store.
	want := map[int][]float32{}
	next := float32(0)
	add := func(id, n int) {
		at := len(want[id])
		toks := make([]float32, n)
		for i := range toks {
			next++
			toks[i] = next
		}
		want[id] = append(slices.Clone(want[id]), toks...)
		for i, l := range layers {
			fill := func(sign float32) engine.Tensor {
				x := make([]float32, 0, l.hk*n*d)
				for h := 0; h < l.hk; h++ {
					for _, v := range toks {
						for j := 0; j < d; j++ {
							x = append(x, sign*v)
						}
					}
				}
				return b.Cast(b.FromFloats(x, 1, l.hk, n, d), engine.F16)
			}
			var v engine.Tensor
			if l.dv > 0 {
				v = fill(-1)
			}
			cs.pools[i].Extend(id, at, fill(1), v, 0)
		}
	}
	check := func(when string) {
		t.Helper()
		for id, w := range want {
			for i, l := range layers {
				k, v := cs.pools[i].Row(id, len(w))
				for name, x := range map[string]engine.Tensor{"keys": k, "values": v} {
					if x == nil {
						continue
					}
					got := b.Floats(b.Cast(x, engine.F32))
					for j, g := range got {
						tok := w[j/d%len(w)]
						if name == "values" {
							tok = -tok
						}
						if g != tok {
							t.Fatalf("%s: layer %d (%d heads), conversation %d, %s of token %d: %v, want %v", when, i, l.hk, id, name, j/d%len(w), g, tok)
						}
					}
				}
			}
		}
	}
	free := func(when string, n int) {
		t.Helper()
		if got := cs.table.Free(); got != n {
			t.Fatalf("%s: %d blocks free, want %d", when, got, n)
		}
	}
	a, _ := cs.table.Add(0)
	add(a, 400)
	free("read", 8)
	z, ok := cs.pools[0].Share(a, 300)
	if !ok {
		t.Fatal("not shared")
	}
	want[z] = slices.Clone(want[a][:300])
	free("shared", 7)
	check("shared")
	add(z, 90)
	add(a, 10)
	check("both went on")
	for _, p := range cs.pools {
		p.Cut(a, 200)
	}
	want[a] = want[a][:200]
	check("cut")
	add(a, 150)
	check("written again")
	cs.table.Drop(a)
	delete(want, a)
	check("the first dropped")
	cs.table.Drop(z)
	free("both dropped", 12)
}
