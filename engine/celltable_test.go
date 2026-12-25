package engine

import (
	"math/rand"
	"testing"
)

// NO CELL IS TWO CONVERSATIONS', AND EVERY BLOCK COMES BACK: conversations
// begin, grow a token at a time, are cut back and dropped in a random
// order, and after each change every token has a cell of its own and the
// blocks held and free are all of them.
func TestACellTableGivesEachTokenACellOfItsOwn(t *testing.T) {
	const blocks = 20
	tb := NewCellTable(blocks*CellBlock + 5)
	if tb.Cells() != blocks*CellBlock {
		t.Fatalf("%d cells, want whole blocks: %d", tb.Cells(), blocks*CellBlock)
	}
	rg := rand.New(rand.NewSource(1))
	want := map[int]int{}
	var ids []int
	refused := 0
	for step := 0; step < 4000; step++ {
		switch k := rg.Intn(10); {
		case k < 2 || len(ids) == 0:
			n := rg.Intn(5 * CellBlock)
			if id, ok := tb.Add(n); ok {
				ids, want[id] = append(ids, id), n
			} else {
				refused++
			}
		case k < 7:
			id := ids[rg.Intn(len(ids))]
			short := tb.Short([]int{id})
			ok := tb.Extend(id, want[id]+1)
			if ok != (short == 0) {
				t.Fatalf("Short says %d blocks missing, Extend %v", short, ok)
			}
			if ok {
				want[id]++
			} else {
				refused++
			}
		case k < 9:
			id := ids[rg.Intn(len(ids))]
			n := rg.Intn(want[id] + 1)
			tb.Truncate(id, n)
			want[id] = n
		default:
			i := rg.Intn(len(ids))
			tb.Drop(ids[i])
			delete(want, ids[i])
			ids = append(ids[:i], ids[i+1:]...)
		}
		seen, held := map[int32]bool{}, 0
		for id, n := range want {
			if tb.Len(id) != n {
				t.Fatalf("conversation %d: %d tokens, want %d", id, tb.Len(id), n)
			}
			held += CellBlocks(n)
			at := 0
			for _, r := range tb.Runs(id, n) {
				for c := r[0]; c < r[0]+r[1]; c++ {
					if tb.Cell(id, at) != int32(c) {
						t.Fatalf("token %d at cell %d, its run says %d", at, tb.Cell(id, at), c)
					}
					if seen[int32(c)] {
						t.Fatalf("cell %d is two tokens'", c)
					}
					seen[int32(c)] = true
					at++
				}
			}
			if at != n {
				t.Fatalf("runs of %d tokens, want %d", at, n)
			}
		}
		if used, total := tb.Blocks(); used != held || total != blocks {
			t.Fatalf("%d of %d blocks held, want %d of %d", used, total, held, blocks)
		}
	}
	if refused == 0 {
		t.Error("the table never ran out: the test does not reach that case")
	}
	if n := tb.Keep(map[int]bool{ids[0]: true}); n != len(ids)-1 {
		t.Errorf("Keep dropped %d, want %d", n, len(ids)-1)
	}
	if !tb.Has(ids[0]) {
		t.Error("Keep dropped the conversation it was told to keep")
	}
}

// THE GROUPS AN INDEXER MAY PICK are the whole ones of the conversation, in
// the order of its tokens, at their cells in the store.
func TestACellTablesGroupsAreTheConversationsWholeOnes(t *testing.T) {
	const r = 4
	tb := NewCellTable(8 * CellBlock)
	a, _ := tb.Add(CellBlock)
	b, _ := tb.Add(1)
	tb.Extend(a, 2*CellBlock+7) // its blocks do not follow one another
	out := make([]int32, tb.Cells()/r)
	if n := tb.Groups(a, tb.Len(a), r, out); n != tb.Len(a)/r {
		t.Errorf("%d groups of %d tokens", n, tb.Len(a))
	}
	for i := 0; i < tb.Len(a)/r; i++ {
		if want := tb.Cell(a, i*r) / r; out[i] != want {
			t.Errorf("group %d of the conversation: %d of the store, want %d", i, out[i], want)
		}
	}
	if tb.Cell(b, 0) == tb.Cell(a, CellBlock) {
		t.Error("two conversations share a cell")
	}
}
