package qwen35

import (
	"math"
	"strconv"
	"strings"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// CellsAuto is CellsWanted's size worked out from the device (PlanCells).
const CellsAuto = -1

// CellsWanted is MEMDOORLLM_CELLS=N or auto: the conversations a batch decodes keep
// their attention layers' keys and values in one store a layer of N tokens
// for all of them, made when the model opens, in blocks that lie anywhere
// in it (engine.CellTable); auto's grows and shrinks between two steps
// (ResizeCells). auto is the default for a described model on CUDA from two
// streams. 0 pools them in rows (engine.KVPooler), made again when a reply
// outgrows them.
func CellsWanted() int {
	v := envvar.Getenv("MEMDOORLLM_CELLS")
	if v == "auto" {
		return CellsAuto
	}
	n, _ := strconv.Atoi(v)
	return max(0, n)
}

// ShareBlocks is MEMDOORLLM_SHARE_BLOCKS=1, on by default for every
// model in the store on CUDA from two streams, 0 to turn it off (findings
// 472 and 473): a
// conversation that starts from another's prefix holds the same whole blocks
// of the store, not a copy of them.
var ShareBlocks = envvar.Getenv("MEMDOORLLM_SHARE_BLOCKS") == "1"

// cellsChunk is the prompt chunk a store of cells leaves room for. One of
// 1,024 takes twice the room for a first token 0.4 s sooner at 12,028 tokens
// (Qwen4-35B-A3B, RTX 3090, 2026-12-25), and the store a third fewer tokens.
const cellsChunk = 512

// smallChunk is the chunk read where the store has taken the room of a
// larger one: half the room, for more of one conversation.
const smallChunk = 256

// chunkRoom is what a chunk of a prompt takes on the device: base bytes, and
// slope more for each token of its context.
type chunkRoom struct{ base, slope float64 }

func (r chunkRoom) at(n int) float64 { return r.base + r.slope*float64(n) }

// CellsPlan is what the stores of cells are sized by: the bytes free on the
// device before there is one, and what a prompt's chunks take beside it.
type CellsPlan struct {
	free       int64
	per        float64 // a token's bytes in the stores
	big, small chunkRoom
}

// chunk is what a chunk takes, and how many times that it is left. The big
// one is planned into three quarters of the room it has (ggml's
// prefillChunkFor); no chunk is smaller than the small one, which needs a
// result or two beside it.
func (p *CellsPlan) chunk(small bool) (r chunkRoom, over float64) {
	if small {
		return p.small, 7. / 6
	}
	return p.big, 4. / 3
}

// Fit is the most tokens, in whole blocks, whose store fits beside states
// bytes of recurrent states and a prompt's chunk, the small one or the big;
// 0 for none.
func (p *CellsPlan) Fit(states int64, small bool) int {
	r, over := p.chunk(small)
	left := float64(p.free-states) - r.base*over
	if p.per == 0 || left <= 0 {
		return 0
	}
	return int(left/(p.per+r.slope*over)) / engine.CellBlock * engine.CellBlock
}

// Room is the bytes a prompt's chunk is left at a context of n tokens.
func (p *CellsPlan) Room(n int, small bool) int64 {
	r, over := p.chunk(small)
	return int64(r.at(n) * over)
}

// PlanCells measures a prompt's chunks and returns what the store is sized
// by: what a chunk takes is the model's, its weights' types and the
// kernels', not a constant, so its graphs' sizes are taken as the backend
// laid them out, at a quarter and a half of the context the device has room
// for. No prompt that long is read: the conversation is made that long over
// cells nothing wrote. At 2,560 and 6,656 tokens the chunk of Qwen4-35B-A3B
// takes the same 424 MiB, and 2 MiB more for every 512 tokens past ~12,000
// (RTX 3090, 2026-12-25): measured there, long prompts found no room. The
// measure's store is let go. Nil where the model takes no store or the
// backend does not tell its graphs' sizes.
func (m *Model) PlanCells(b engine.Backend) *CellsPlan {
	lm, isMeter := b.(engine.LayoutMeter)
	sw, isSweeper := b.(engine.Sweeper)
	dm, isMemory := b.(engine.DeviceMemory)
	near := (m.KeysBudget()/cellsChunk + 2) * cellsChunk
	if !isMeter || !isSweeper || !isMemory {
		return nil
	}
	// took is the bytes the chunk of n tokens took at a context of at.
	var s *qwen.Session
	var ids []int32
	took := func(at, n int) float64 {
		if at > len(s.IDs) {
			for _, c := range s.Caches {
				switch c := c.(type) {
				case *qwen.KVCache:
					if p, _ := c.Lent(); p != nil {
						c.Grow(at)
					}
				case *LinearCache:
					c.steps = at
				case *histCache:
					c.toks = append(c.toks, ids[len(c.toks):at]...)
				}
			}
			s.IDs = append([]int32(nil), ids[:at]...)
		}
		s.PrefillChunk = n
		lm.LaidOut(true)
		s.Prefill(b, ids[:len(s.IDs)+n], nil)
		return float64(lm.LaidOut(false))
	}
	start := func(tokens int) bool {
		if !m.SetCells(b, tokens+4*cellsChunk) {
			return false
		}
		ids = make([]int32, tokens+4*cellsChunk)
		for i := range ids {
			ids[i] = int32((100 + i*7) % min(m.Cfg.Vocab, 5000))
		}
		s = m.NewSession()
		s.PrefillChunk = cellsChunk
		s.Prefill(b, ids[:near], nil)
		return true
	}
	end := func() {
		s.Reset(b)
		m.dropCells(sw)
	}
	if !start(near) {
		return nil
	}
	x := took(near, cellsChunk)
	end()
	p := &CellsPlan{free: dm.DeviceFree(), per: float64(m.CellBytes()), big: chunkRoom{base: x}}
	n := p.Fit(0, false)
	lo, hi := max(near, n/4/cellsChunk*cellsChunk), max(near+4*cellsChunk, n/2/cellsChunk*cellsChunk)
	if x <= 0 || n < hi+4*cellsChunk || !start(hi) {
		p.small = p.big
		return p
	}
	line := func(a, z float64) chunkRoom {
		slope := max(0, (z-a)/float64(hi-lo))
		return chunkRoom{max(a, z) - slope*float64(hi), slope}
	}
	bigLo, smallLo := took(lo, cellsChunk), took(lo, smallChunk)
	bigHi, smallHi := took(hi, cellsChunk), took(hi, smallChunk)
	end()
	p.big, p.small = line(bigLo, bigHi), line(smallLo, smallHi)
	p.free = dm.DeviceFree()
	return p
}

// dropCells lets the store go, no conversation in it.
func (m *Model) dropCells(sw engine.Sweeper) {
	for _, l := range m.cellLayers() {
		sw.Unpin((*l.pool).Stack()...)
		*l.pool = nil
	}
	m.cells = nil
	sw.Sweep()
}

// CellBytes is what a token takes in the stores of cells, as the device's
// free memory is counted. On several devices that is the free memory of
// the fullest times the devices (engine.DeviceMemory), so a token is what
// it takes on the device whose layers hold the most of it, times the
// devices: the store fits where every device has room for its own part.
func (m *Model) CellBytes() int64 {
	on := map[int]int{}
	for _, l := range m.cellLayers() {
		d := 0
		if m.place != nil {
			d = m.place[l.layer]
		}
		on[d] += 2 * l.hk * (l.d + l.dv) // f16
	}
	most := 0
	for _, n := range on {
		most = max(most, n)
	}
	return int64(most * max(len(on), 1))
}

// Cells is the tokens of the model's store and the blocks of it no
// conversation holds.
func (m *Model) Cells() (tokens, free int) {
	if m.cells == nil {
		return 0, 0
	}
	return m.cells.table.Cells(), m.cells.table.Free()
}

// ResizeCells makes the store n tokens long between two steps, none recorded
// over it: the conversations stay in it, a layer copied at a time. False,
// the store as it was, when they hold more than n tokens or, growing, the
// device has no room for a layer's.
func (m *Model) ResizeCells(b engine.Backend, n int) (ok bool) {
	n = n / engine.CellBlock * engine.CellBlock
	grows := n > m.cells.table.Cells()
	defer func() {
		if r := recover(); r != nil {
			// The layers grown keep their larger buffers, which hold what
			// the others' do.
			if s, isRoom := r.(string); !grows || !isRoom || !strings.HasPrefix(s, "ggml: no room on the device") {
				panic(r)
			}
			ok = false
		}
	}()
	return m.cells.table.Resize(n, func(from []int32) {
		for _, l := range m.cellLayers() {
			placeOn(b, m.place, l.layer) // its buffer on its layer's device
			(*l.pool).Resize(n, from)
		}
	})
}

// cellPool is a layer's engine.CellStore as the pool its caches are lent
// to: a cache's row is its conversation's id in the table, whatever its
// place in the batch. Its blocks go back when its last cache leaves.
type cellPool struct {
	engine.CellStore
	of     *cells
	budget int // the tokens a row reads all of, 0 for no indexer
}

// cells is the table the model's stores share, and how many caches of each
// conversation are lent to them.
type cells struct {
	table *engine.CellTable
	lent  map[int]int
	pools []*cellPool // every layer's
	// on makes the device of pool i's layer the current one, on a model
	// that lies on several: a store is read and written on its own.
	on func(i int)
}

// place makes the device of pool i's layer the current one.
func (c *cells) place(i int) {
	if c.on != nil {
		c.on(i)
	}
}

// copyTail copies tokens lo to hi of conversation from to conversation to's,
// in every store. own, if set, runs between the reads and the writes: the
// tokens of a conversation moved to another block of its own.
func (c *cells) copyTail(from, to, lo, hi int, own func()) {
	if lo == hi {
		return
	}
	ks, vs := make([]engine.Tensor, len(c.pools)), make([]engine.Tensor, len(c.pools))
	for i, p := range c.pools {
		c.place(i)
		ks[i], vs[i] = p.CellStore.Tokens(from, lo, hi)
	}
	if own != nil {
		own()
	}
	for i, p := range c.pools {
		c.place(i)
		p.Write(to, lo, ks[i], vs[i])
	}
}

// cellLayer is a layer's part of the stores: the pool its caches are lent to,
// and what a token of it is.
type cellLayer struct {
	pool      **cellPool
	attn      *Attention // nil for an indexer's raw keys
	hk, d, dv int
	budget    int // the tokens a row reads all of, 0 for no indexer
	layer     int // whose device the store lies on (placeOn)
}

// cellLayers are the model's layers whose keys and values a store holds:
// every attention its description gives, and an indexer's raw keys.
func (m *Model) cellLayers() []cellLayer {
	var out []cellLayer
	for i, l := range m.Blocks {
		if l.Attn == nil {
			continue
		}
		c := cellLayer{pool: &l.Attn.cells, attn: l.Attn, hk: l.Attn.NKVHeads, d: l.Attn.HeadDim, dv: l.Attn.HeadDim, layer: i}
		if x := l.indexed; x != nil {
			c.budget = x.Idx.Budget
			out = append(out, c, cellLayer{pool: &x.Idx.cells, hk: 1, d: x.Idx.Dim, budget: x.Idx.Budget, layer: i})
			continue
		}
		out = append(out, c)
	}
	return out
}

// SetCells gives every attention layer a store of n tokens (CellsWanted),
// before any conversation is read. False, nothing changed, where it cannot:
// a backend with no such store or no kernel that reads one of the layers'
// heads from it, a model whose blocks' keys are not kept (Indexer.Pooled).
// On a model that lies on several devices each layer's store is on the
// layer's device, and the table is the one they share.
func (m *Model) SetCells(b engine.Backend, n int) bool {
	cp, ok := b.(engine.CellPooler)
	if !ok || !engine.MoveRows {
		return false
	}
	for _, l := range m.Blocks {
		if l.indexed == nil {
			continue
		}
		if x := l.indexed.Idx; !x.Pooled || x.KNorm.Layer || l.Attn.Window > 0 || l.Attn.Sinks != nil {
			return false
		}
	}
	layers := m.cellLayers()
	for _, l := range layers {
		if l.attn != nil && !cp.ReadsCells(l.attn.NHeads, l.hk, l.d) {
			return false
		}
	}
	if len(layers) == 0 {
		return false
	}
	c := &cells{table: engine.NewCellTable(n), lent: map[int]int{}}
	c.on = func(i int) { placeOn(b, m.place, layers[i].layer) }
	for _, l := range layers {
		placeOn(b, m.place, l.layer) // a layer's store on the layer's device
		*l.pool = &cellPool{cp.CellStore(c.table, l.hk, l.d, l.dv), c, l.budget}
		c.pools = append(c.pools, *l.pool)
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
func (p *cellPool) Extend(id, n int, k, v engine.Tensor, from int) (ks, vs engine.Tensor) {
	p.Write(id, n, k, v)
	return p.CellStore.Tokens(id, from, n+k.Shape()[2])
}

func (p *cellPool) Keys(id, from, to int) engine.Tensor {
	k, _ := p.CellStore.Tokens(id, from, to)
	return k
}

// Cut inside a block another conversation holds, the tokens it keeps of it
// are copied to a block of its own, in every store: its next token is
// written after them.
func (p *cellPool) Cut(id, n int) {
	t := p.of.table
	t.Truncate(id, n)
	if !t.TailShared(id) {
		return
	}
	n = t.Len(id)
	p.of.copyTail(id, id, n/engine.CellBlock*engine.CellBlock, n, func() {
		if !t.OwnTail(id) {
			panic("ggml: no room on the device for the block of a conversation cut back in the store of cells")
		}
	})
}

// Share is a conversation of the first n tokens of id, on the same blocks
// but the last one if it is not whole, whose tokens are copied.
func (p *cellPool) Share(id, n int) (to int, ok bool) {
	if !ShareBlocks {
		return -1, false
	}
	if to, ok = p.of.table.Share(id, n); !ok {
		return -1, false
	}
	p.of.copyTail(id, to, n/engine.CellBlock*engine.CellBlock, n, nil)
	return to, true
}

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

// Attend is each row's attention over all of its keys: on an indexed layer,
// for rows under the budget, one step for every length up to it.
func (p *cellPool) Attend(q engine.Tensor, lens []int, scale float32) engine.Tensor {
	if p.budget > 0 {
		return p.AttendAll(q, lens, scale, p.budget)
	}
	return p.AttendLast(q, lens, 0, scale)
}

// AttendWindow is a layer with a window's (engine.WindowPool).
func (p *cellPool) AttendWindow(q engine.Tensor, lens []int, w int, scale float32) engine.Tensor {
	return p.AttendLast(q, lens, w, scale)
}

var _ engine.WindowPool = (*cellPool)(nil)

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
// those not in them yet are written there, a layer at a time, and for a
// step every store is told whose rows the step's are.
func (c *cells) join(sw engine.Sweeper, b engine.Backend, layers []JoinLayer, caches [][]qwen.LayerCache, step bool) {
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
			if step {
				p.On(ids)
			}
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

// IntoCells puts a conversation that has keys and values of its own in the
// model's stores, so that its next tokens are read there. False, nothing
// done, without a store, or when too few blocks are free.
func (m *Model) IntoCells(b engine.Backend, caches []qwen.LayerCache) bool {
	sw, ok := b.(engine.Sweeper)
	if !ok || m.cells == nil {
		return false
	}
	layers := m.JoinLayers()
	for i, l := range layers {
		if l.Attn != nil && l.Attn.cells != nil {
			if m.cells.table.Free() < engine.CellBlocks(caches[i].(*qwen.KVCache).Len()) {
				return false
			}
			m.cells.join(sw, b, layers, [][]qwen.LayerCache{caches}, false)
			return true
		}
	}
	return false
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
// take one token more; 0 without a store. s is cut to its first keep tokens
// before it grows, or, with share, starts again from share tokens of another
// conversation, whose whole blocks it holds too (ShareBlocks).
func (m *Model) CellsShort(s *qwen.Session, keep, share, tokens int, others []*qwen.Session) int {
	if m.cells == nil {
		return 0
	}
	t := m.cells.table
	// held is a conversation's row of the store and its length, -1 for none.
	held := func(s *qwen.Session) (id, n int) {
		if s == nil {
			return -1, 0
		}
		for _, c := range s.Caches {
			if kv, ok := c.(*qwen.KVCache); ok {
				if p, id := kv.Lent(); p != nil {
					return id, kv.Len()
				}
			}
		}
		return -1, 0
	}
	if share > 0 {
		keep = 0
	}
	need := engine.CellBlocks(tokens)
	if id, _ := held(s); id >= 0 {
		need = t.Need(id, keep, tokens)
	}
	need -= share / engine.CellBlock
	for _, o := range others {
		_, n := held(o)
		need += engine.CellBlocks(n+1) - engine.CellBlocks(n)
	}
	// What is not whole of the shared tokens is copied before s lets go of
	// what it held.
	first := engine.CellBlocks(share % engine.CellBlock)
	return max(0, need-t.Free(), first-t.Free())
}
