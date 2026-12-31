package engine

import "fmt"

// CellBlock is the cells a conversation takes at a time from a CellTable. It
// is a multiple of every indexer's block of tokens, so such a block lies in
// cells that follow one another.
const CellBlock = 128

// CellTable says where the tokens of every conversation lie in the stores
// of keys and values, as vLLM's block pool does: a store is one row of
// Cells cells that the conversations share, a token is at the same cell in
// the store of every layer, and a conversation holds the blocks its tokens
// need and no more. A reply that ends keeps its blocks where they are, a
// conversation cut back or dropped gives them back, and nothing is copied
// for either. It is the engine thread's alone.
//
// Conversations that begin with the same tokens may hold the same blocks
// (Share). A block of several is whole in each of them, so none writes in
// it: only a conversation cut back inside one would, and it takes a block of
// its own first (OwnTail).
type CellTable struct {
	cells int
	free  []int32 // the first cell of each free block, the next to take last
	rows  map[int]*cellRow
	next  int
	more  map[int32]int // the conversations past the first that hold a block
}

type cellRow struct {
	blocks []int32
	n      int
}

// NewCellTable is a table of the whole blocks in cells cells, all free.
func NewCellTable(cells int) *CellTable {
	t := &CellTable{cells: cells / CellBlock * CellBlock, rows: map[int]*cellRow{}, more: map[int32]int{}}
	for c := t.cells - CellBlock; c >= 0; c -= CellBlock {
		t.free = append(t.free, int32(c))
	}
	return t
}

// Cells is the cells of a store.
func (t *CellTable) Cells() int { return t.cells }

// Blocks is the blocks conversations hold, and all of them.
func (t *CellTable) Blocks() (used, total int) {
	total = t.cells / CellBlock
	return total - len(t.free), total
}

func CellBlocks(n int) int { return (n + CellBlock - 1) / CellBlock }

// Free is the blocks no conversation holds.
func (t *CellTable) Free() int { return len(t.free) }

// Resize makes the stores cells long, a whole number of blocks: move is
// given, for each block of the new store, the block of the old one it holds,
// -1 for none, and copies them; then the conversations' blocks are the new
// ones. Growing moves nothing. False, and nothing done, when the
// conversations hold more blocks than that.
func (t *CellTable) Resize(cells int, move func(from []int32)) bool {
	was, now := t.cells/CellBlock, cells/CellBlock
	if was-len(t.free) > now {
		return false
	}
	from := make([]int32, now)
	for i := range from {
		from[i] = -1
	}
	var out []int32 // the blocks past the new end, each once
	to := map[int32]int32{}
	for _, r := range t.rows {
		for _, c := range r.blocks {
			if b := int(c) / CellBlock; b < now {
				from[b] = int32(b)
			} else if _, seen := to[c]; !seen {
				to[c] = -1
				out = append(out, c)
			}
		}
	}
	at := 0
	for _, c := range out {
		for from[at] >= 0 {
			at++
		}
		from[at], to[c] = c/CellBlock, int32(at)*CellBlock
	}
	move(from)
	for _, r := range t.rows {
		for i, c := range r.blocks {
			if n, moved := to[c]; moved {
				r.blocks[i] = n
			}
		}
	}
	for _, c := range out {
		if n := t.more[c]; n > 0 {
			delete(t.more, c)
			t.more[to[c]] = n
		}
	}
	t.cells, t.free = now*CellBlock, t.free[:0]
	// By the conversations and not by from: a new buffer that found no room
	// may have given up one of them (RoomMaker) after from was made.
	held := make([]bool, now)
	for _, r := range t.rows {
		for _, c := range r.blocks {
			held[int(c)/CellBlock] = true
		}
	}
	for i := now - 1; i >= 0; i-- {
		if !held[i] {
			t.free = append(t.free, int32(i*CellBlock))
		}
	}
	return true
}

// Add makes a conversation of n tokens and returns its id, false when too
// few blocks are free.
func (t *CellTable) Add(n int) (id int, ok bool) {
	t.rows[t.next] = &cellRow{}
	if !t.Extend(t.next, n) {
		delete(t.rows, t.next)
		return 0, false
	}
	t.next++
	return t.next - 1, true
}

// Share makes a conversation of the first n tokens of conversation id and
// returns its id: the whole blocks of them are the same blocks, held by
// both, and the tokens left, fewer than a block, have a block of its own the
// caller copies them to. False, and nothing changed, when none is free.
func (t *CellTable) Share(id, n int) (to int, ok bool) {
	r := t.row(id)
	if n > r.n {
		panic(fmt.Sprintf("engine: %d tokens shared of a conversation of %d", n, r.n))
	}
	whole := n / CellBlock
	if CellBlocks(n)-whole > len(t.free) {
		return 0, false
	}
	to = t.next
	t.next++
	t.rows[to] = &cellRow{blocks: append([]int32(nil), r.blocks[:whole]...), n: whole * CellBlock}
	for _, c := range r.blocks[:whole] {
		t.more[c]++
	}
	t.Extend(to, n)
	return to, true
}

// TailShared reports whether conversation id ends inside a block another one
// holds too: its next token would be written over the other's.
func (t *CellTable) TailShared(id int) bool {
	r := t.row(id)
	return r.n%CellBlock != 0 && t.more[r.blocks[len(r.blocks)-1]] > 0
}

// OwnTail gives conversation id a block of its own in the place of its last
// one, whose tokens the caller copies. False, and nothing changed, when none
// is free.
func (t *CellTable) OwnTail(id int) bool {
	last := len(t.free) - 1
	if last < 0 {
		return false
	}
	r := t.row(id)
	was := r.blocks[len(r.blocks)-1]
	r.blocks[len(r.blocks)-1] = t.free[last]
	t.free = t.free[:last]
	t.giveBack(was)
	return true
}

// giveBack is a conversation letting go of the block at cell c, free once no
// other holds it.
func (t *CellTable) giveBack(c int32) {
	switch n := t.more[c]; {
	case n > 1:
		t.more[c] = n - 1
	case n == 1:
		delete(t.more, c)
	default:
		t.free = append(t.free, c)
	}
}

// Need is the free blocks conversation id takes to be cut to its first keep
// tokens and then grow to n: fewer than none when it gives some back. The
// blocks it shares are not given back to anyone by the cut.
func (t *CellTable) Need(id, keep, n int) int {
	r := t.row(id)
	keep = min(keep, r.n)
	k := CellBlocks(keep)
	need := CellBlocks(n) - k
	for _, c := range r.blocks[k:] {
		if t.more[c] == 0 {
			need--
		}
	}
	if keep%CellBlock != 0 && t.more[r.blocks[k-1]] > 0 {
		need++ // OwnTail
	}
	return need
}

func (t *CellTable) row(id int) *cellRow {
	r := t.rows[id]
	if r == nil {
		panic(fmt.Sprintf("engine: conversation %d holds no cells", id))
	}
	return r
}

// Has reports whether conversation id is in the table.
func (t *CellTable) Has(id int) bool { return t.rows[id] != nil }

// Len is conversation id's tokens.
func (t *CellTable) Len(id int) int { return t.row(id).n }

// Extend makes conversation id at least n tokens long. False, and nothing
// changed, when too few blocks are free.
func (t *CellTable) Extend(id, n int) bool {
	r := t.row(id)
	more := CellBlocks(n) - len(r.blocks)
	if more > len(t.free) {
		return false
	}
	for ; more > 0; more-- {
		last := len(t.free) - 1
		r.blocks = append(r.blocks, t.free[last])
		t.free = t.free[:last]
	}
	r.n = max(r.n, n)
	return true
}

// Short is the blocks missing for each conversation of ids to take one
// token more, 0 when they all can.
func (t *CellTable) Short(ids []int) int {
	need := 0
	for _, id := range ids {
		r := t.row(id)
		need += CellBlocks(r.n+1) - len(r.blocks)
	}
	return max(0, need-len(t.free))
}

// Truncate cuts conversation id to its first n tokens and frees the blocks
// past them that no other holds. Cut inside a block another holds
// (TailShared), it needs one of its own before its next token (OwnTail).
func (t *CellTable) Truncate(id, n int) {
	r := t.row(id)
	if n >= r.n {
		return
	}
	keep := CellBlocks(n)
	for i := len(r.blocks) - 1; i >= keep; i-- {
		t.giveBack(r.blocks[i])
	}
	r.blocks, r.n = r.blocks[:keep], n
}

// Drop frees conversation id's blocks and forgets it; nothing when it is
// not in the table.
func (t *CellTable) Drop(id int) {
	if t.rows[id] == nil {
		return
	}
	t.Truncate(id, 0)
	delete(t.rows, id)
}

// Keep drops every conversation not in ids and returns how many it
// dropped: a session let go by any path gives its blocks back here.
func (t *CellTable) Keep(ids map[int]bool) int {
	n := 0
	for id := range t.rows {
		if !ids[id] {
			t.Drop(id)
			n++
		}
	}
	return n
}

// Cell is the cell of token i of conversation id.
func (t *CellTable) Cell(id, i int) int32 {
	r := t.row(id)
	if i < 0 || i >= r.n {
		panic(fmt.Sprintf("engine: token %d of a conversation of %d", i, r.n))
	}
	return r.blocks[i/CellBlock] + int32(i%CellBlock)
}

// Runs is conversation id's first n tokens as runs of cells that follow one
// another: each its first cell and its length.
func (t *CellTable) Runs(id, n int) [][2]int {
	r := t.row(id)
	if n > r.n {
		panic(fmt.Sprintf("engine: %d tokens of a conversation of %d", n, r.n))
	}
	var runs [][2]int
	for i := 0; i < n; i += CellBlock {
		c, l := int(r.blocks[i/CellBlock]), min(CellBlock, n-i)
		if k := len(runs) - 1; k >= 0 && runs[k][0]+runs[k][1] == c {
			runs[k][1] += l
			continue
		}
		runs = append(runs, [2]int{c, l})
	}
	return runs
}

// Groups writes into out the whole groups of r cells of conversation id's
// first n tokens, in the order of its tokens, each its place among the
// store's: the blocks an indexer may pick for its next token. It returns how
// many they are.
func (t *CellTable) Groups(id, n, r int, out []int32) int {
	row, m := t.row(id), n/r
	for i := range out[:m] {
		out[i] = (row.blocks[i*r/CellBlock] + int32(i*r%CellBlock)) / int32(r)
	}
	return m
}

// CellPooler is a backend whose attention reads the conversations of a
// batch through a CellTable, from one store of keys and values a layer that
// they share.
type CellPooler interface {
	// CellStore is an empty store of t's cells: hk heads of keys d wide and
	// values dv wide, dv 0 for keys alone.
	CellStore(t *CellTable, hk, d, dv int) CellStore
	// ReadsCells is whether the device attends over a store of hk heads of
	// keys and values d wide with h heads of queries.
	ReadsCells(h, hk, d int) bool
}

// CellStore is one layer's keys and values in the cells of a CellTable. A
// step is over the conversations On names, the j-th of them the step's row
// j; what a recorded step reads of them (their cells) is an input of it.
type CellStore interface {
	// On sets the conversations of the steps from now on.
	On(ids []int)
	// Tensors hold the store (for Pin/Unpin).
	Tensors() []Tensor
	// Resize makes the store cells long, block i of it a copy of block
	// from[i] of what it was, or of none when that is -1 (CellTable.Resize).
	Resize(cells int, from []int32)
	// Append writes k, v [B, hk, 1, d|dv] at row j's token at[j].
	Append(k, v Tensor, at []int)
	// KeyGroups puts, in the last cell of the group of r cells row j's token
	// at[j] ends, the group's key: BlockKeyer's, over a store of one head.
	KeyGroups(at []int, r int, w Tensor, eps float32, ropeDims int, base float32)
	// Write copies k, v [1, hk, n, d|dv] into conversation id's tokens from
	// token from on.
	Write(id, from int, k, v Tensor)
	// Tokens is conversation id's tokens from up to to side by side, for an
	// op of the graph they are read in. Nil for none.
	Tokens(id, from, to int) (k, v Tensor)
	// Read is conversation id's first n tokens as caches of their own.
	Read(id, n int) (k, v Tensor)
	// GroupScores is q [B, H, d] against the key in the last cell of every
	// group of r cells of the store: [B, H, cells/r].
	GroupScores(q Tensor, r int) Tensor
	// PickGroups are the k best groups of r cells by s [B, cells/r] among
	// those row j has whole at lens[j] tokens.
	PickGroups(s Tensor, lens []int, r, k int) GroupPicks
	// Attend is attention for q [B, H, 1, d], row j over the cells of its
	// picks and of its own unfinished group: [B, H, 1, dv].
	Attend(q Tensor, lens []int, scale float32, p GroupPicks) Tensor
	// AttendAll is attention over all of row j's lens[j] tokens, at most n:
	// one step for every length up to it.
	AttendAll(q Tensor, lens []int, scale float32, n int) Tensor
	// AttendLast is attention over the last w of row j's lens[j] tokens, 0
	// for all of them, with the backend's sinks and cap on the scores. A step
	// recorded with it holds until a row fills the bucket of tokens it reads,
	// and for good once that is the window.
	AttendLast(q Tensor, lens []int, w int, scale float32) Tensor
}

// GroupPicks are a step's picks of groups of R cells, for Attend of a store
// of the same table: Groups [B, K] and the scores [B, cells/R] they were made
// by, -Inf for a group that is not the row's. The attention reads them in the
// order of the row's tokens, and that order tells tied scores apart, so a
// reply is the same wherever its blocks lie.
type GroupPicks struct {
	Groups, Scores Tensor
	R, K           int
}
