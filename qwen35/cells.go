package qwen35

import (
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// CellsAuto is CellsWanted's size worked out from the device (CellsFor).
const CellsAuto = -1

// CellsWanted is MEMDOORLLM_CELLS=N or auto: the conversations a batch decodes keep
// their indexed layers' keys and values in one store a layer of N tokens
// for all of them, made when the model opens, in blocks that lie anywhere
// in it (engine.CellTable). 0, the default, pools them in rows
// (engine.KVPooler), made again when a reply outgrows them.
func CellsWanted() int {
	v := envvar.Getenv("MEMDOORLLM_CELLS")
	if v == "auto" {
		return CellsAuto
	}
	n, _ := strconv.Atoi(v)
	return max(0, n)
}

// cellsChunk is the prompt chunk a store of cells leaves room for. One of
// 1,024 takes twice the room for a first token 0.4 s sooner at 12,028 tokens
// (Qwen4-35B-A3B, RTX 3090, 2026-12-25), and the store a third fewer tokens.
const cellsChunk = 512

// chunkRoom is what a prompt's chunk of cellsChunk tokens takes on the
// device: base bytes, and slope more for each token of its context.
type chunkRoom struct{ base, slope float64 }

// measureChunk reads a prompt through a small store of cells at two lengths
// past the indexers' budget and takes the graphs' sizes as the backend laid
// them out: what a chunk takes is the model's, its weights' types and the
// kernels', not a constant. The store is let go. False where the model takes
// no store or the backend does not tell its graphs' sizes.
func (m *Model) measureChunk(b engine.Backend) (r chunkRoom, ok bool) {
	lm, isMeter := b.(engine.LayoutMeter)
	sw, isSweeper := b.(engine.Sweeper)
	near := (m.KeysBudget()/cellsChunk + 2) * cellsChunk
	far := near + 8*cellsChunk
	if !isMeter || !isSweeper || !m.SetCells(b, far+2*engine.CellBlock) {
		return r, false
	}
	ids := make([]int32, far)
	for i := range ids {
		ids[i] = int32((100 + i*7) % min(m.Cfg.Vocab, 5000))
	}
	s := m.NewSession()
	s.PrefillChunk = cellsChunk
	at := func(n int) float64 { // the chunk that ends at n tokens
		s.Prefill(b, ids[:n-cellsChunk], nil)
		lm.LaidOut(true)
		s.Prefill(b, ids[:n], nil)
		return float64(lm.LaidOut(false))
	}
	x, y := at(near), at(far)
	s.Reset(b)
	m.dropCells(sw)
	r.slope = max(0, (y-x)/float64(far-near))
	r.base = x - r.slope*float64(near)
	return r, x > 0
}

// dropCells lets the store go, no conversation in it.
func (m *Model) dropCells(sw engine.Sweeper) {
	for _, l := range m.Blocks {
		if l.indexed != nil {
			sw.Unpin(l.Attn.cells.Stack()...)
			sw.Unpin(l.indexed.Idx.cells.Stack()...)
			l.Attn.cells, l.indexed.Idx.cells = nil, nil
		}
	}
	m.cells = nil
	sw.Sweep()
}

// CellsFit is the tokens of the store of cells that fits on b beside states
// bytes of the conversations' recurrent states and a prompt's chunk at the
// store's end, as measured (measureChunk); and that chunk's bytes. 0 when
// none fit.
func (m *Model) CellsFit(b engine.Backend, states int64) (tokens int, chunk int64) {
	r, ok := m.measureChunk(b)
	if !ok {
		return 0, 0
	}
	n := m.cellsFor(b.(engine.DeviceMemory).DeviceFree()-states, r)
	return n, int64(r.base + r.slope*float64(n))
}

// cellsFor is the most tokens n, in whole blocks, whose store and a chunk
// with n tokens of context fit in room bytes. The chunk is planned into three
// quarters of the room it has (ggml's prefillChunkFor).
func (m *Model) cellsFor(room int64, r chunkRoom) int {
	per := 0.0
	for _, l := range m.Blocks {
		if l.indexed != nil {
			per += float64(2 * (2*l.Attn.NKVHeads*l.Attn.HeadDim + l.indexed.Idx.Dim)) // f16
		}
	}
	left := float64(room) - r.base*4/3
	if per == 0 || left <= 0 {
		return 0
	}
	return int(left/(per+r.slope*4/3)) / engine.CellBlock * engine.CellBlock
}

// cellPool is a layer's engine.CellStore as the pool its caches are lent
// to: a cache's row is its conversation's id in the table, whatever its
// place in the batch. Its blocks go back when its last cache leaves.
type cellPool struct {
	engine.CellStore
	of     *cells
	budget int // the tokens a row reads all of
}

// cells is the table the model's stores share, and how many caches of each
// conversation are lent to them.
type cells struct {
	table *engine.CellTable
	lent  map[int]int
}

// SetCells gives every indexed layer a store of n tokens (CellsWanted),
// before any conversation is read. False, nothing changed, where it cannot:
// a backend with no such store, a model whose blocks' keys are not kept
// (Indexer.Pooled) or that lies on several devices, an attention that reads
// all of its keys.
func (m *Model) SetCells(b engine.Backend, n int) bool {
	cp, ok := b.(engine.CellPooler)
	if !ok || m.hc == nil || m.place != nil || !engine.MoveRows {
		return false
	}
	any := false
	for _, l := range m.Blocks {
		switch {
		case l.indexed != nil:
			if x := l.indexed.Idx; !x.Pooled || x.KNorm.Layer || l.Attn.Window > 0 || l.Attn.Sinks != nil {
				return false
			}
			any = true
		case l.Attn != nil:
			return false
		}
	}
	if !any {
		return false
	}
	c := &cells{table: engine.NewCellTable(n), lent: map[int]int{}}
	for _, l := range m.Blocks {
		if l.indexed != nil {
			l.Attn.cells = &cellPool{cp.CellStore(c.table, l.Attn.NKVHeads, l.Attn.HeadDim, l.Attn.HeadDim), c, l.indexed.Idx.Budget}
			l.indexed.Idx.cells = &cellPool{cp.CellStore(c.table, 1, l.indexed.Idx.Dim, 0), c, l.indexed.Idx.Budget}
		}
	}
	m.cells = c
	return true
}

// Rows is 0: no row of the pool is a place in the batch.
func (p *cellPool) Rows() int { return 0 }
func (p *cellPool) Room() int { return p.of.table.Cells() }

// Tensors are none: the store is pinned for the model's life, not by the
// conversations in it (Stack).
func (p *cellPool) Tensors() []engine.Tensor { return nil }

// Stack is what a recorded step reads (qwen.PlacelessPool).
func (p *cellPool) Stack() []engine.Tensor { return p.CellStore.Tensors() }

func (p *cellPool) Row(id, n int) (k, v engine.Tensor) { return p.CellStore.Tokens(id, 0, n) }

// Extend, Keys and Cut are a conversation's prompt read in the store
// (qwen.PlacelessPool). The other layers' caches of the conversation, cut
// or not yet, are as long or longer: the first one cut frees the blocks.
func (p *cellPool) Extend(id, n int, k, v engine.Tensor) (ks, vs engine.Tensor) {
	p.Write(id, n, k, v)
	return p.CellStore.Tokens(id, 0, n+k.Shape()[2])
}

func (p *cellPool) Keys(id, from, to int) engine.Tensor {
	k, _ := p.CellStore.Tokens(id, from, to)
	return k
}

func (p *cellPool) Cut(id, n int) { p.of.table.Truncate(id, n) }

// newCaches is a session's qwen.Session.NewCache: each time its first
// indexed layer's cache is asked for, a conversation is added to the table,
// and that layer's caches and the next ones' are lent to it, empty.
func (c *cells) newCaches(m *Model) func(int) qwen.LayerCache {
	pools := map[int]*cellPool{}
	first := -1
	for i, l := range m.JoinLayers() {
		if l.Attn != nil && l.Attn.cells != nil {
			pools[i] = l.Attn.cells
			if first < 0 {
				first = i
			}
		}
	}
	id := -1
	return func(i int) qwen.LayerCache {
		lc := m.newCache(i)
		if p := pools[i]; p != nil {
			if i == first {
				id, _ = c.table.Add(0) // no block: there is always room
			}
			lc.(*qwen.KVCache).Lend(p, id, 0)
		}
		return lc
	}
}

// Attend is for rows under the indexer's budget, each reading all of its
// keys.
func (p *cellPool) Attend(q engine.Tensor, lens []int, scale float32) engine.Tensor {
	return p.AttendAll(q, lens, scale, p.budget)
}

// Hold and Leave count a conversation's caches in the stores
// (qwen.PlacelessPool).
func (p *cellPool) Hold(id int) { p.of.lent[id]++ }

func (p *cellPool) Leave(id int) {
	if p.of.lent[id]--; p.of.lent[id] == 0 {
		delete(p.of.lent, id)
		p.of.table.Drop(id)
	}
}

var _ qwen.PlacelessPool = (*cellPool)(nil)

// join lends the conversations' indexed layers to the model's stores:
// those not in them yet are written there, a layer at a time, and every
// store is told whose rows the step's are.
func (c *cells) join(sw engine.Sweeper, b engine.Backend, layers []JoinLayer, caches [][]qwen.LayerCache) {
	ids := make([]int, len(caches))
	joins := false
	for j, cs := range caches {
		ids[j] = -1
		n := 0
		for i, l := range layers {
			if l.Attn == nil || l.Attn.cells == nil {
				continue
			}
			kv := cs[i].(*qwen.KVCache)
			n = kv.Len()
			if p, id := kv.Lent(); p == engine.Pool(l.Attn.cells) {
				ids[j] = id
				break
			}
		}
		if ids[j] < 0 {
			id, ok := c.table.Add(n)
			if !ok {
				panic("qwen35: no blocks free on the device for a conversation")
			}
			ids[j], joins = id, true
		}
	}
	var m *qwen.Mover
	if joins {
		m = qwen.NewMover(sw)
	}
	lend := func() {
		for i, l := range layers {
			if l.Attn == nil || l.Attn.cells == nil {
				continue
			}
			p := l.Attn.cells
			p.On(ids)
			var old []engine.Tensor
			for j, cs := range caches {
				kv := cs[i].(*qwen.KVCache)
				if q, _ := kv.Lent(); q == engine.Pool(p) {
					continue
				}
				kv.Own() // a row of another pool
				old = append(old, kv.Tensors()...)
				n := kv.Len()
				if n > 0 {
					p.Write(ids[j], 0, kv.K, kv.V)
				}
				kv.Lend(p, ids[j], n)
			}
			if len(old) > 0 {
				m.Moved(old, nil)
			}
		}
	}
	if !joins {
		lend()
		return
	}
	engine.RowsTogether(b, lend)
	m.Done()
}

// forwardCells is ForwardBatch over the model's stores: each row's blocks
// scored, picked and read where they lie. Under the budget a row reads all
// of its keys and nothing is scored: one step up to it and one past it.
func (a *IndexedAttention) forwardCells(b engine.Backend, x, qk, raw engine.Tensor, kvs, idxs []*qwen.KVCache, offsets []int) engine.Tensor {
	ix, st, B := a.Idx, a.Idx.cells, len(offsets)
	st.Append(b.Reshape(raw, B, 1, 1, ix.Dim), nil, offsets)
	st.KeyGroups(offsets, ix.Ratio, ix.KNorm.Weight, ix.KNorm.Eps, ix.RopeDims, ix.RopeBase)
	lens := make([]int, B)
	for j, o := range offsets {
		lens[j] = o + 1
		idxs[j].Grow(o + 1)
	}
	if !pastBudget(offsets, ix.Budget) {
		if sl, ok := b.(engine.StepLimiter); ok {
			sl.StepLimit(ix.Budget)
		}
		return a.Base.ForwardBatch(b, x, kvs, offsets)
	}
	s := relu(b, b.(engine.LoopOps), st.GroupScores(ix.rowQueries(b, qk, offsets), ix.Ratio))
	s = b.ScalarMul(b.Mean(s, 1), float32(float64(ix.Heads)/math.Sqrt(float64(ix.Dim))))
	p := st.PickGroups(s, lens, ix.Ratio, ix.Budget/ix.Ratio)
	return a.Base.forwardBatchMask(b, x, kvs, offsets, poolMask{picks: p.Groups, scores: p.Scores, r: p.R})
}

// AttendPicked is the store's attention over a step's picks
// (engine.PickedPool).
func (p *cellPool) AttendPicked(q engine.Tensor, lens []int, scale float32, picks, scores engine.Tensor, r, _ int) engine.Tensor {
	return p.CellStore.Attend(q, lens, scale, engine.GroupPicks{Groups: picks, Scores: scores, R: r, K: picks.Shape()[1]})
}

// CellsShort is how many blocks more than are free the model's store needs
// for conversation s, nil for none, to be of tokens, and each of others to
// take one token more; 0 without a store.
func (m *Model) CellsShort(s *qwen.Session, tokens int, others []*qwen.Session) int {
	if m.cells == nil {
		return 0
	}
	held := func(s *qwen.Session) int {
		if s == nil {
			return 0
		}
		for _, c := range s.Caches {
			if kv, ok := c.(*qwen.KVCache); ok {
				if p, _ := kv.Lent(); p != nil {
					return kv.Len()
				}
			}
		}
		return 0
	}
	need := engine.CellBlocks(tokens) - engine.CellBlocks(held(s))
	for _, o := range others {
		n := held(o)
		need += engine.CellBlocks(n+1) - engine.CellBlocks(n)
	}
	return max(0, need-m.cells.table.Free())
}
