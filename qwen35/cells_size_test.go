package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// The store takes what is left beside a prompt's chunk at the store's end, in
// whole blocks, and nothing when that is all the room.
func TestTheStoreOfCellsFitsBesideAPromptsChunk(t *testing.T) {
	const token = 10 * 2 * (2*2*256 + 128)
	room := int64(2100) << 20
	for _, r := range []chunkRoom{{base: 400 << 20}, {base: 400 << 20, slope: 4000}} {
		p := &CellsPlan{free: room + 100<<20, per: token, big: r, small: chunkRoom{r.base / 2, r.slope / 2}}
		n := p.Fit(100<<20, false)
		if n == 0 || n%engine.CellBlock != 0 {
			t.Fatalf("%d tokens", n)
		}
		fits := func(n int) bool {
			return float64(n)*token+(r.base+r.slope*float64(n))*4/3 <= float64(room)
		}
		if !fits(n) || fits(n+engine.CellBlock) {
			t.Errorf("%d tokens beside a chunk of %+v", n, r)
		}
		if small := p.Fit(100<<20, true); small <= n || p.Room(small, true)+int64(small)*token > room {
			t.Errorf("%d tokens beside the small chunk, %d beside the big one", small, n)
		}
	}
	if n := (&CellsPlan{free: 500 << 20, per: token, big: chunkRoom{base: 400 << 20}}).Fit(0, false); n != 0 {
		t.Errorf("%d tokens in the room of a chunk", n)
	}
}
