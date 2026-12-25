package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// The store takes what is left beside a prompt's chunk at the store's end, in
// whole blocks, and nothing when that is all the room.
func TestTheStoreOfCellsFitsBesideAPromptsChunk(t *testing.T) {
	m := &Model{}
	for range 10 {
		m.Blocks = append(m.Blocks, &Block{Attn: &Attention{NKVHeads: 2, HeadDim: 256}, indexed: &IndexedAttention{Idx: &Indexer{Dim: 128}}})
	}
	const token = 10 * 2 * (2*2*256 + 128)
	room := int64(2100) << 20
	for _, r := range []chunkRoom{{base: 400 << 20}, {base: 400 << 20, slope: 4000}} {
		n := m.cellsFor(room, r)
		if n == 0 || n%engine.CellBlock != 0 {
			t.Fatalf("%d tokens", n)
		}
		fits := func(n int) bool {
			return float64(n)*token+(r.base+r.slope*float64(n))*4/3 <= float64(room)
		}
		if !fits(n) || fits(n+engine.CellBlock) {
			t.Errorf("%d tokens beside a chunk of %+v", n, r)
		}
	}
	if n := m.cellsFor(500<<20, chunkRoom{base: 400 << 20}); n != 0 {
		t.Errorf("%d tokens in the room of a chunk", n)
	}
}
