package inkling2

import (
	"fmt"
	"log"
	"math"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// readOn is a forward of prompts read where their conversations are: each
// conversation is a row parked in a batch's cells, and each of its new
// tokens writes its keys and values to a cell of the row and reads the
// row's cells from its own back (BatchDecoder.ReadOn). vLLM reads a
// prompt's tokens the same way: flat, each with its request's blocks.
type readOn struct {
	rb    *rowBatch
	rows  []int // the batch's row of each conversation
	n     int   // tokens a conversation in the forward, padded
	most  int   // the most cells a token of the forward reads
	lens  []int // each conversation's own tokens
	kinds map[*rowCells]*onCells
}

// onCells is, for the visits of one kind, the cell of each token of the
// forward (0 for padding), the cells each reads, newest first, and the
// mask of those it does not.
type onCells struct {
	at     []int32
	table  []int32
	hidden []float32
	cols   int
	// The lists as tensors, made once for the visits of the kind: made at
	// each visit they were 24 uploads of the forward's whole table and
	// mask, 125 ms of a read of 6 conversations (finding 261).
	atT, tableT, hiddenT, idxT engine.Tensor
	// With byConv (readGrouped) the queries of a conversation read its
	// cells together (RelReadCells): conv the cells of conversation j's
	// span slots, oldest first, seen the mask of each query over them, and
	// dist the column of the bias each query takes for each slot.
	byConv              bool
	span                int
	conv, dist          []int32
	seen                []float32
	convT, distT, seenT engine.Tensor
}

// readGrouped reports whether a conversation's tokens of a forward read
// its cells in one pass (on by default; MEMDOORLLM_INKLING_READ_GROUPED=0
// reads them a token at a time, each over all the cells it sees).
func readGrouped() bool { return envvar.Getenv("MEMDOORLLM_INKLING_READ_GROUPED") != "0" }

// cellsFor gives the forward's tokens their cells in the visits of rc's
// kind, once, and returns the lists a read of cols slots takes.
func (on *readOn) cellsFor(rc *rowCells, cols, extent int) *onCells {
	if oc := on.kinds[rc]; oc != nil {
		return oc
	}
	B, n := len(on.rows), on.n
	oc := &onCells{at: make([]int32, B*n), table: make([]int32, B*n*cols), hidden: make([]float32, B*n*cols), cols: cols}
	spans, helds := make([][]int32, B), make([]int, B)
	ninf := float32(math.Inf(-1))
	for i := range oc.hidden {
		oc.hidden[i] = ninf
	}
	for j, row := range on.rows {
		rc.unpark(row)
		held := len(rc.rows[row])
		for i := 0; i < on.lens[j]; i++ {
			rc.rows[row] = append(rc.rows[row], rc.take(row))
		}
		r := rc.rows[row]
		first := 0
		if rc.window > 0 {
			first = max(0, held-(rc.window-1))
		}
		spans[j], helds[j] = r[first:], held-first
		for i := 0; i < on.lens[j]; i++ {
			t := j*n + i
			own := held + i // the token's place among the row's cells
			oc.at[t] = r[own]
			see := own + 1
			if rc.window > 0 {
				see = min(see, rc.window)
			}
			for s := 0; s < see; s++ {
				oc.table[t*cols+s] = r[own-s]
				oc.hidden[t*cols+s] = 0
			}
		}
		if rc.window > 0 && len(r) > rc.window {
			// The cells before the window are no token's any more: the
			// row's next tokens take them before a new block.
			rc.spare[row] = spared(rc.spare[row], r[:len(r)-rc.window])
			rc.rows[row] = append([]int32(nil), r[len(r)-rc.window:]...)
		}
		rc.park(row)
	}
	if n > 1 && readGrouped() {
		oc.listConv(spans, helds, on.lens, n, rc.window, extent)
	}
	on.kinds[rc] = oc
	return oc
}

// listConv lists, for the queries of each conversation read together, the
// cells of conversation j's span (spans[j], the token of helds[j] slots
// past its first the forward's first) and each query's mask and bias
// column over them: slot s is visible from query i when 0 <= d < window
// for d = helds[j] + i - s, and takes column min(d, extent).
func (oc *onCells) listConv(spans [][]int32, helds, lens []int, n, window, extent int) {
	m := 0
	for _, s := range spans {
		m = max(m, len(s))
	}
	m = (m + cellCols - 1) / cellCols * cellCols
	B := len(spans)
	ReadsTogether++
	oc.byConv, oc.span = true, m
	oc.conv, oc.dist, oc.seen = make([]int32, B*m), make([]int32, B*n*m), make([]float32, B*n*m)
	ninf := float32(math.Inf(-1))
	for i := range oc.seen {
		oc.seen[i] = ninf
	}
	for j, sp := range spans {
		copy(oc.conv[j*m:], sp)
		for i := 0; i < lens[j]; i++ {
			row := (j*n + i) * m
			for s := range sp {
				d := helds[j] + i - s
				if d < 0 || (window > 0 && d >= window) {
					continue
				}
				oc.seen[row+s], oc.dist[row+s] = 0, int32(min(d, extent))
			}
		}
	}
}

// attendOn is the attention of a forward read on cells: every token's keys
// and values written to its cell, then every token's read of its row's
// cells, in one operation for all the conversations.
func (a *Attention) attendOn(c *ctx, cfg Config, caches []*VisitCache, k, v, qUnit, relUnit, sinks engine.Tensor) engine.Tensor {
	on := c.on
	vr := on.rb.visits[caches[0].parked.visit]
	oc := on.cellsFor(vr.cells, min(vr.cols, (on.most+cellCols-1)/cellCols*cellCols), a.RelExtent)
	L, H, D, cols := len(oc.at), a.Heads, a.HeadDim, oc.cols
	rc := c.rows.(engine.RelCells)
	if oc.atT == nil {
		idx := make([]int32, cols)
		for i := range idx {
			idx[i] = int32(min(i, a.RelExtent))
		}
		oc.atT, oc.tableT = c.FromInt32(oc.at, L), c.FromInt32(oc.table, L, cols)
		oc.hiddenT, oc.idxT = c.FromFloats(oc.hidden, L, 1, 1, cols), c.FromInt32(idx, cols)
		if oc.byConv {
			B := len(on.rows)
			oc.convT, oc.distT = c.FromInt32(oc.conv, B, oc.span), c.FromInt32(oc.dist, L, oc.span)
			oc.seenT = c.FromFloats(oc.seen, B, on.n, 1, oc.span)
		}
	}
	rc.RelCellsWrite(vr.kp, vr.vp, k, v, oc.atT)
	q, rel := qUnit, relUnit
	if a.Window == 0 {
		tau := make([]float32, L)
		for j, x := range caches {
			for i := 0; i < on.n; i++ {
				tau[j*on.n+i] = cfg.queryScale(x.steps + i)
			}
		}
		t := c.FromFloats(tau, 1, L, 1, 1)
		q, rel = c.Mul(q, t), c.Mul(rel, t)
	}
	q = c.Transpose(c.Reshape(q, L, 1, H, D), 0, 2, 1, 3)
	rel = c.Reshape(rel, L, 1, H, cfg.DRel)
	var out engine.Tensor
	if oc.byConv {
		out = rc.RelReadCells(q, vr.kp, vr.vp, rel, a.RelProjFar, c.Reshape(c.f32(sinks), L, 1, H), oc.distT,
			oc.seenT, oc.convT, on.n, a.scale()*cfg.QKClip, cfg.RelClip)
	} else {
		out = rc.RelAttendCells(q, vr.kp, vr.vp, rel, a.RelProjFar, c.Reshape(c.f32(sinks), L, 1, H), oc.idxT,
			oc.hiddenT, oc.tableT, a.scale()*cfg.QKClip, cfg.RelClip)
	}
	return c.Reshape(c.Transpose(out, 0, 2, 1, 3), 1, L, H*D)
}

// readOn reads prompts[j] after the tokens conversation j holds, each
// conversation a row parked in the cells of the batch rb, in one forward
// and where the rows are: nothing is copied out of the cells or back. The
// rows stay parked, their caches as many tokens longer. False, nothing
// read, when a conversation is not parked in the batch, a store has no
// block left for its tokens, or a read does not list that many.
func (m *Model) readOn(b engine.Backend, rb *rowBatch, caches [][]qwen.LayerCache, prompts [][]int32) bool {
	if rb == nil || rb.gone || len(rb.cells) == 0 || len(caches) == 0 || len(caches) != len(prompts) {
		return false
	}
	c := m.c
	if _, ok := c.rows.(engine.RelCells); !ok || c.rel == nil {
		return false
	}
	for _, row := range rb.parked {
		row.cut = -1
	}
	B, n := len(caches), 0
	on := &readOn{rb: rb, rows: make([]int, B), lens: make([]int, B), kinds: map[*rowCells]*onCells{}}
	pos := make([]int, B)
	for j, cs := range caches {
		if len(cs) != m.Cfg.Visits() || len(prompts[j]) == 0 {
			return false
		}
		x, ok := cs[0].(*VisitCache)
		if !ok || x.parked == nil || x.parked.batch != rb {
			return false
		}
		on.rows[j], on.lens[j], pos[j] = x.parked.row, len(prompts[j]), x.steps
		n = max(n, len(prompts[j]))
	}
	on.n = n
	// Room first: blocks for the new tokens in every store, and slots in
	// every read.
	for _, vr := range rb.visits {
		rc := vr.cells
		if rc == nil {
			return false
		}
		need := 0
		for j, row := range on.rows {
			p, ok := rc.parked[row]
			if !ok {
				return false
			}
			after := len(p.rows) + on.lens[j]
			if rc.window > 0 {
				after = min(after, rc.window)
			}
			if after > vr.cols {
				return false
			}
			on.most = max(on.most, after)
			if more := on.lens[j] - p.left - len(p.spare); more > 0 {
				need += (more + cellBlock - 1) / cellBlock
			}
		}
		if need > len(rc.free) {
			return false
		}
	}
	ids := make([]int32, 0, B*n)
	for _, p := range prompts {
		ids = append(ids, p...)
		for range n - len(p) {
			ids = append(ids, p[len(p)-1])
		}
	}
	c.on, c.lens = on, on.lens
	defer func() { c.on, c.lens = nil, nil }()
	if zz, ok := b.(interface{ ZZSitesDump(string) }); ok {
		zz.ZZSitesDump("before")
	}
	t0 := time.Now()
	h := m.hiddenRows(c.FromInt32(ids, B*n), B*n, pos, caches, nil)
	if zz, ok := b.(interface{ ZZSitesDump(string) }); ok {
		zz.ZZSitesDump(fmt.Sprintf("read on %d", B))
	}
	t1 := time.Now()
	ts := []engine.Tensor{h}
	for _, cs := range caches {
		for _, x := range cs {
			v := x.(*VisitCache)
			v.last = nil
			for _, w := range v.Conv {
				if w != nil {
					ts = append(ts, w)
				}
			}
		}
	}
	b.Eval(ts...)
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Pin(ts[1:]...)
	}
	ReadsOn++
	if envvar.Getenv("MEMDOORLLM_PREFILL_TRACE") == "1" {
		log.Printf("prefill trace in place: %d conversations of up to %d tokens: graph %.1f ms, eval %.1f ms", B, n, float64(t1.Sub(t0).Microseconds())/1000, float64(time.Since(t1).Microseconds())/1000)
	}
	return true
}

// ReadsOn counts the forwards read on a batch's cells, for the tests.
var ReadsOn int

// ReadsTogether counts the kinds of visits whose tokens a forward read on
// the cells reads a conversation at a time (listConv), for the tests.
var ReadsTogether int

// ReadsInPlace reports whether a prompt that goes on with the conversation
// of caches is read where its keys and values are: the conversation is a
// row parked in a batch's cells (qwen.InPlaceReader).
func (m *Model) ReadsInPlace(caches []qwen.LayerCache) bool {
	return readOnCells() && len(caches) > 0 && parkedIn([][]qwen.LayerCache{caches}) != nil
}

// parkedIn is the batch every one of the caches is parked in, nil when
// they are not all parked in one.
func parkedIn(caches [][]qwen.LayerCache) *rowBatch {
	var rb *rowBatch
	for _, cs := range caches {
		for _, x := range cs {
			v, ok := x.(*VisitCache)
			if !ok || v.parked == nil || (rb != nil && v.parked.batch != rb) {
				return nil
			}
			rb = v.parked.batch
		}
	}
	return rb
}

// cutParked cuts row j, parked, back to n tokens where it is: its last
// cells are spare, and each cache returns to its mark's convolution tails
// (VisitCache.Truncate asks once a visit; the first cuts the cells). False,
// nothing changed, when a cache has no mark at n or a sliding store no
// longer holds the window before n.
func (rb *rowBatch) cutParked(j, n int) bool {
	p := rb.parked[j]
	if p == nil {
		return false
	}
	if p.cut == n {
		return true
	}
	steps := p.caches[0].(*VisitCache).steps
	d := steps - n
	for _, x := range p.caches {
		v := x.(*VisitCache)
		if _, ok := v.marks[n]; !ok || v.steps != steps {
			return false
		}
	}
	for _, rc := range rb.cells {
		held := len(rc.parked[j].rows)
		if held < d || (rc.window > 0 && held-d < min(n, rc.window-1)) {
			return false
		}
	}
	for _, rc := range rb.cells {
		pc := rc.parked[j]
		keep := len(pc.rows) - d
		pc.spare = spared(pc.spare, pc.rows[keep:])
		pc.rows = pc.rows[:keep:keep]
		rc.parked[j] = pc
	}
	p.cut = n
	return true
}

// swapParked exchanges what rows a and b hold parked: a conversation the
// engine moved to another slot goes on at that slot's row, and its cells
// stay where they are (a cell is no row's until a row lists it). False,
// nothing changed, when either row holds a conversation that decodes.
func (rb *rowBatch) swapParked(a, b int) bool {
	if a == b {
		return true
	}
	if a < 0 || b < 0 || a >= len(rb.rows) || b >= len(rb.rows) || rb.rows[a] != nil || rb.rows[b] != nil {
		return false
	}
	pa, pb := rb.parked[a], rb.parked[b]
	set := func(j int, p *parkedRow) {
		if p == nil {
			delete(rb.parked, j)
			return
		}
		rb.parked[j] = p
		for v, x := range p.caches {
			x.(*VisitCache).parked = &rowLent{batch: rb, row: j, visit: v}
		}
	}
	set(a, pb)
	set(b, pa)
	for _, rc := range rb.cells {
		ca, oka := rc.parked[a]
		cb, okb := rc.parked[b]
		delete(rc.parked, a)
		delete(rc.parked, b)
		if oka {
			rc.parked[b] = ca
		}
		if okb {
			rc.parked[a] = cb
		}
	}
	return true
}

// resume makes row j, parked, a row of the batch's steps again, where its
// cells are: the cache's convolution tails are written at the row, and it
// is lent there (VisitCache.join for a parked cache).
func (rb *rowBatch) resume(b engine.Backend, c *VisitCache, visit, j int) {
	if p := rb.parked[j]; p != nil {
		delete(rb.parked, j)
		for _, rc := range rb.cells {
			rc.unpark(j)
		}
		rb.rows[j] = p.caches
	}
	vr := rb.visits[visit]
	vr.starts[j] = vr.at + rb.t - (c.steps - c.first)
	w := b.(engine.RowWriter)
	for slot, win := range vr.conv {
		if win != nil {
			w.WriteRow(win, j, c.Conv[slot])
		}
	}
	c.Conv, c.last, c.parked = [convSlots]engine.Tensor{}, nil, nil
	c.lent = &rowLent{batch: rb, row: j, visit: visit}
	rb.base[j] = c.steps - rb.t
}

// spared is spare with cells no token holds any more, the first of them
// the next taken: a row cut back and read on takes its cells again in
// their order, and stays the few runs it was (a row of one cell a run is
// a node a cell in the graph that copies it out).
func spared(spare, cells []int32) []int32 {
	for i := len(cells) - 1; i >= 0; i-- {
		spare = append(spare, cells[i])
	}
	return spare
}
