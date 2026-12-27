package engine

import (
	"math/rand"
	"slices"
	"testing"
)

// A CONVERSATION THAT SHARES ANOTHER'S BLOCKS NEVER CHANGES ITS TOKENS.
//
// The store is a slice with a token's value a cell. Conversations begin,
// start from the first tokens of another, grow, are cut back anywhere (inside
// a shared block too) and written again, and are dropped, and the store is
// made longer and shorter, in a random order. After each change every
// conversation reads its own tokens, the blocks free are those none holds,
// and Need said what the change would take.
func TestConversationsThatShareBlocksKeepTheirTokens(t *testing.T) {
	const c = CellBlock
	tb := NewCellTable(24 * c)
	store := make([]int, tb.Cells())
	rg := rand.New(rand.NewSource(7))
	want, next := map[int][]int{}, 0
	var ids []int
	write := func(id, from int) {
		for i := from; i < tb.Len(id); i++ {
			next++
			store[tb.Cell(id, i)] = next
			want[id] = append(want[id][:i], next)
		}
	}
	cut := func(id, n int) { // qwen35's cellPool.Cut
		tb.Truncate(id, n)
		want[id] = want[id][:n]
		if !tb.TailShared(id) {
			return
		}
		tail := slices.Clone(want[id][n/c*c:])
		if !tb.OwnTail(id) {
			t.Fatal("no block for a cut Need counted")
		}
		for i, x := range tail {
			store[tb.Cell(id, n/c*c+i)] = x
		}
	}
	shared, own, refused, moved := 0, 0, 0, 0
	for step := 0; step < 4000; step++ {
		k := rg.Intn(12)
		switch {
		case k < 1 || len(ids) == 0:
			if id, ok := tb.Add(rg.Intn(4 * c)); ok {
				ids = append(ids, id)
				write(id, 0)
			}
		case k < 4:
			from := ids[rg.Intn(len(ids))]
			n := rg.Intn(tb.Len(from) + 1)
			free := tb.Free()
			id, ok := tb.Share(from, n)
			if ok != (CellBlocks(n%c) <= free) || (!ok && tb.Free() != free) {
				t.Fatalf("%d tokens shared with %d blocks free: %v", n, free, ok)
			}
			if !ok {
				refused++
				break
			}
			if took := free - tb.Free(); took != CellBlocks(n%c) {
				t.Fatalf("%d tokens shared took %d blocks", n, took)
			}
			for i := n / c * c; i < n; i++ {
				store[tb.Cell(id, i)] = want[from][i]
			}
			ids, want[id] = append(ids, id), slices.Clone(want[from][:n])
			shared++
		case k < 9:
			id := ids[rg.Intn(len(ids))]
			keep := rg.Intn(tb.Len(id) + 1)
			n := keep + rg.Intn(2*c)
			free, need := tb.Free(), tb.Need(id, keep, n)
			if need > free {
				refused++
				break
			}
			before := tb.Free()
			cut(id, keep)
			if before != tb.Free() {
				own++
			}
			if !tb.Extend(id, n) {
				t.Fatalf("Need said %d blocks of %d free, Extend found too few", need, free)
			}
			if free-tb.Free() != need {
				t.Fatalf("Need said %d blocks, %d taken", need, free-tb.Free())
			}
			write(id, keep)
		case k < 11:
			i := rg.Intn(len(ids))
			tb.Drop(ids[i])
			delete(want, ids[i])
			ids = append(ids[:i], ids[i+1:]...)
		default:
			used, _ := tb.Blocks()
			blocks := max(1, used+rg.Intn(max(1, 33-used))) // 32 at most
			if !tb.Resize(blocks*c, func(from []int32) {
				now := make([]int, blocks*c)
				for i, f := range from {
					if f >= 0 {
						copy(now[i*c:(i+1)*c], store[int(f)*c:])
						if int(f) != i {
							moved++
						}
					}
				}
				store = now
			}) {
				t.Fatalf("%d blocks held do not fit in %d", used, blocks)
			}
		}
		held := map[int32]bool{}
		for id, w := range want {
			if tb.Len(id) != len(w) {
				t.Fatalf("step %d: conversation %d of %d tokens, want %d", step, id, tb.Len(id), len(w))
			}
			for i, x := range w {
				if got := store[tb.Cell(id, i)]; got != x {
					t.Fatalf("step %d: token %d of conversation %d is %d, want %d", step, i, id, got, x)
				}
				held[tb.Cell(id, i)/c] = true
			}
		}
		if used, total := tb.Blocks(); used != len(held) || total != tb.Cells()/c {
			t.Fatalf("step %d: %d of %d blocks held, want %d", step, used, total, len(held))
		}
	}
	if shared == 0 || own == 0 || refused == 0 || moved == 0 {
		t.Errorf("%d shared, %d cut, %d refused, %d blocks moved: a case was not reached", shared, own, refused, moved)
	}
	for _, id := range ids {
		tb.Drop(id)
	}
	if tb.Free() != tb.Cells()/c || len(tb.more) != 0 {
		t.Errorf("%d of %d blocks free, %d still counted as shared", tb.Free(), tb.Cells()/c, len(tb.more))
	}
}
