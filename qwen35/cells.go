package qwen35

import (
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// CellsWanted is MEMDOORLLM_CELLS=N: the conversations a batch decodes keep
// their indexed layers' keys and values in one store a layer of N tokens
// for all of them, made when the model opens, in blocks that lie anywhere
// in it (engine.CellTable). 0, the default, pools them in rows
// (engine.KVPooler), made again when a reply outgrows them.
func CellsWanted() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_CELLS"))
	return n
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

func (p *cellPool) Row(id, n int) (k, v engine.Tensor) { return p.Read(id, n) }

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
