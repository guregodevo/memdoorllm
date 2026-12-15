package inkling2

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// BatchDecoder runs decode steps of several conversations, one token each,
// in one forward (qwen.BatchStepper): every weight, the routed experts
// above all, is read once a step for all of them.
//
// On a backend that pools a batch's rows (engine.RelRows, ggml) the
// conversations are lent to a rowBatch: the attention, the cache writes
// and the convolutions are then a few operations for all the rows, and
// the step is recorded once (engine.BatchStepReplayer) and run again,
// with each run's tokens, positions and masks as its inputs, while the
// same conversations decode in the same order and their next token stays
// inside the slots the recording reads. A change of rows takes every row
// back and pools the new ones; a row's next token past the slots read
// records the step again; a pool with no slot left is made again. On any
// other backend every step is computed as usual, the attention and the
// convolutions per conversation.
type BatchDecoder struct {
	// flying is the step launched ahead and not yet collected (StepLaunch).
	flying engine.PipeStep
	m      *Model
	rows   *rowBatch
	rp     engine.BatchStepReplayer
	step   engine.BatchStep
	// limit is the batch's step (rowBatch.t) the recorded step runs to.
	limit int
	off   bool // the backend does not record, or recordings keep failing
	// noRecord: the backend does not record, whatever the rows.
	noRecord bool
	failed   int
	// first are the recorded steps over the batch's first rows, by how
	// many (StepFirst): they read and write the pools and the windows the
	// batch's own step does. firstUsed are their row counts, least
	// recently used first; noFirst, the backend does not keep one.
	first     map[int]engine.BatchStep
	firstUsed []int
	noFirst   bool
	// Last is how the last Step ran: "replay" (the recorded step run
	// again), "record" (recorded, then run) or "plain" (computed as
	// usual), as qwen35.BatchDecoder names its steps.
	Last string
}

// PoolsRows reports whether a batch's rows are pooled
// (MEMDOORLLM_INKLING_ROWS=1 on a backend that pools them): its decoder then
// keeps a batch's rows while replies come and go (StepOn, fixed rows).
func (m *Model) PoolsRows() bool { return m.c.rows != nil }

// NewBatchDecoder is a batch decoder for the model. The conversations it
// decodes are sessions of NewBatchSession: their caches hold no draft
// head's.
func (m *Model) NewBatchDecoder() *BatchDecoder { return &BatchDecoder{m: m} }

// Step computes one decode step: conversation j reads toks[j] at
// offsets[j] on caches[j]. It returns B rows of UnpaddedVocab logits, row
// j conversation j's.
func (d *BatchDecoder) Step(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	return d.StepOn(b, toks, offsets, caches, nil)
}

// StepOn is Step on fixed rows (qwen.RowStepper): on[j] false holds
// conversation j, whose caches stay as they were; its row's logits are
// not to be read. On a backend that pools rows, the batch keeps a row for
// every conversation, held or not: a held row's conversation takes its
// row back alone (rowBatch.takeRow), a conversation joins a row with
// VisitCache.Join, and the pools and the recorded step stay while replies
// come and go. Elsewhere the rows on are stepped as a batch of their own.
// on nil holds none: the batch is the conversations, as before.
func (d *BatchDecoder) StepOn(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool) []float32 {
	floats, _ := d.stepOn(b, toks, offsets, caches, on, false)
	return floats
}

// firstRows is MEMDOORLLM_INKLING_FIRST_ROWS=0 to turn off: on fixed rows a
// step computes the rows up to the last one with a reply, by fours, when
// they are fewer than the batch's (StepFirst).
var firstRows = envvar.Getenv("MEMDOORLLM_INKLING_FIRST_ROWS") != "0"

// firstPow2 is MEMDOORLLM_INKLING_FIRST_POW2=1: on fixed rows, fewer than
// four rows up to the last with a reply are stepped as 1 or 2, not 4: one
// reply in the first row of a batch of 4 computed all 4, 12.3 ms a step
// where alone it is 7.5 (Inkling 2 Mini, RTX 5090, 2026-12-11).
func firstPow2() bool { return envvar.Getenv("MEMDOORLLM_INKLING_FIRST_POW2") == "1" }

// FirstRowSteps counts the steps recorded over a batch's first rows: for tests.
var FirstRowSteps int

// firstStepsKept is the most recorded steps over first rows kept beside
// the batch's own: each holds its graph's buffer on the device.
var firstStepsKept = func() int {
	if envvar.Getenv("MEMDOORLLM_INKLING_PERM_ROWS") == "1" {
		return 12
	}
	return 3
}()

// StepsFirstRows: StepFirst is to be called whatever engine.RowPrefix
// (qwen.FirstRowsStepper).
func (d *BatchDecoder) StepsFirstRows() bool { return firstRows }

// StepFirst is StepOn over the batch's first rows when the last ones hold
// no reply (qwen.FirstRowsStepper): the Qwen3.5 family's block. Every
// slot is a row of the pools once more than a few replies decode
// (Engine.rowsOfReplies), and 12 replies among 40 slots were a step of
// 40.9 ms where 12 rows take 28.0 (RTX 5090, 2026-12-08); pooling the
// rows again as they grow fails on a full device (finding 159). The rows
// up to the last one on, rounded up to four, run a recorded step of their
// own over the same pools and windows, recorded the first time that many
// rows run. It returns the logits of the rows computed and how many they
// are: every row, as StepOn, when none can be left out.
func (d *BatchDecoder) StepFirst(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool) ([]float32, int) {
	return d.stepOn(b, toks, offsets, caches, on, true)
}

// stepOver is the recorded step to run for the rows on and how many rows
// it computes: the batch's own over all n, or the one over the first
// rows, nil when that one is still to be recorded.
func (d *BatchDecoder) stepOver(on []bool, n int) (engine.BatchStep, int) {
	if !firstRows || d.noFirst || on == nil || d.rows == nil || !d.rows.fixed {
		return d.step, n
	}
	last := 0
	for j, o := range on {
		if o {
			last = j + 1
		}
	}
	p := max(4, (last+3)/4*4)
	if last < 4 && firstPow2() {
		p = 1
		for p < last {
			p *= 2
		}
	}
	if p >= n {
		return d.step, n
	}
	if st := d.first[p]; st != nil {
		d.usedFirst(p)
		return st, p
	}
	return nil, p
}

// firstOf is on's first p rows; nil for nil.
func firstOf(on []bool, p int) []bool {
	if on == nil {
		return nil
	}
	return on[:p]
}

// usedFirst notes the step over the first p rows as the last one used.
func (d *BatchDecoder) usedFirst(p int) {
	for i, q := range d.firstUsed {
		if q == p {
			d.firstUsed = append(d.firstUsed[:i], d.firstUsed[i+1:]...)
			break
		}
	}
	d.firstUsed = append(d.firstUsed, p)
}

// recordFirst records the step over the first p rows and computes it:
// those rows' logits, or nil with nothing computed when the backend does
// not keep one. The windows are the batch's step's inputs, written in
// place (engine.PrefixWriter).
func (d *BatchDecoder) recordFirst(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, p int) []float32 {
	if _, writes := b.(engine.PrefixWriter); !writes || d.rp == nil {
		d.noFirst = true
		return nil
	}
	for len(d.firstUsed) >= firstStepsKept {
		old := d.firstUsed[0]
		d.firstUsed = d.firstUsed[1:]
		if st := d.first[old]; st != nil {
			st.Close()
			delete(d.first, old)
		}
	}
	if d.rp.BeginBatchStep(offsets[:p], nil) == nil {
		d.noFirst = true
		return nil
	}
	m := d.m
	d.rows.beginFirst(offsets[:p], p)
	idsT := b.FromInt32(toks[:p], p)
	logits := m.logits(m.hiddenRows(idsT, p, offsets[:p], caches[:p], nil))
	written := d.rows.endFirst()
	step, floats := d.rp.EndBatchStep(idsT, logits, nil)
	d.rows.t++
	if !written {
		panic("inkling2: a step over a batch's first rows could not write their windows in place")
	}
	if step == nil {
		d.noFirst = true // computed as usual: the pools and the windows hold the step
		return floats
	}
	if d.first == nil {
		d.first = map[int]engine.BatchStep{}
	}
	d.first[p] = step
	d.usedFirst(p)
	FirstRowSteps++
	return floats
}

func (d *BatchDecoder) stepOn(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool, firstOnly bool) ([]float32, int) {
	m := d.m
	visits := m.Cfg.Visits()
	for j, cs := range caches {
		if len(cs) != visits {
			panic(fmt.Sprintf("inkling2: conversation %d of a batch has %d caches, want %d: a batch decodes sessions of NewBatchSession", j, len(cs), visits))
		}
	}
	if on != nil && m.c.rows == nil {
		return d.stepSome(b, toks, offsets, caches, on), len(caches)
	}
	if rb := d.rows; on != nil && rb != nil && rb.fixed {
		for j, cs := range caches {
			if !on[j] && rb.lends(j, cs) {
				if !rb.parkRow(j) {
					rb.takeRow(j, true) // its reply ended: the caches as they are now
				}
			}
		}
	}
	if d.step != nil {
		if d.rows.holds(caches, offsets, on) && d.rows.t < d.limit && !d.rows.full() {
			if st, p := d.stepOver(on, len(caches)); firstOnly && p < len(caches) {
				if st != nil {
					floats := st.RunRows(toks[:p], offsets[:p])
					d.rows.advance()
					d.Last = "replay"
					return floats, p
				}
				if floats := d.recordFirst(b, toks, offsets, caches, p); floats != nil {
					d.Last = "record"
					return floats, p
				}
			}
			floats := d.step.RunRows(toks, offsets)
			d.rows.advance()
			d.Last = "replay"
			return floats, len(caches)
		}
		d.Settle()
	}
	if d.rows != nil && (!d.rows.holds(caches, offsets, on) || d.rows.full()) {
		d.rows.release() // a row left, or one joined, or the pools are full
		d.rows = nil
	}
	if d.rows == nil {
		// New rows, a new count of failed recordings: three in a burst of
		// 40 as its replies ended turned recording off for good, and a
		// reply alone afterwards ran plain, 45 ms a step (RTX 5090,
		// 2026-12-07). A backend that does not record stays off (noRecord).
		d.failed, d.off = 0, d.noRecord
		d.rows = m.poolRows(caches, on)
		if d.rows == nil && on != nil {
			return d.stepSome(b, toks, offsets, caches, on), len(caches)
		}
	}
	if d.rows != nil {
		if floats := d.record(b, toks, offsets, caches); floats != nil {
			d.Last = "record"
			return floats, len(caches)
		}
		d.rows.beginStep(offsets, false)
	}
	c := m.c
	B := len(toks)
	h := m.hiddenRows(c.FromInt32(toks, B), B, offsets, caches, nil)
	floats := c.Floats(m.logits(h))
	if d.rows != nil {
		d.rows.t++
	}
	d.Last = "plain"
	return floats, len(caches)
}

// StepRowsCandidates is StepOn reading each row's candidates, not every
// logit (qwen.RowCandidateStepper), when the recorded step would be run
// again as it is and was recorded with at least k a row
// (MEMDOORLLM_GGML_TOPK): the block the Qwen3.5 family's decoder has. ok
// false, nothing run, otherwise: the caller steps as usual.
func (d *BatchDecoder) StepRowsCandidates(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool, k int) (ids []int32, vals []float32, n, rows int, ok bool) {
	if !d.replaysCandidates(caches, offsets, on) {
		return nil, nil, 0, 0, false
	}
	st, p := d.stepOver(on, len(caches))
	cs, can := st.(engine.HeldCandidateStep)
	if !can || cs.Candidates() < k {
		return nil, nil, 0, 0, false // the step over the first rows is still to be recorded: StepFirst
	}
	if ids, vals, n, ok = cs.RunRowsCandidatesOn(toks[:p], offsets[:p], firstOf(on, p)); !ok {
		return nil, nil, 0, 0, false
	}
	d.rows.advance()
	d.Last = "replay"
	return ids, vals, n, p, true
}

// replaysCandidates reports that StepOn of these rows would run the
// recorded step again as it is: the rows are the pool's, it has room, and
// no reply that ended still holds its row (StepOn takes it back first).
func (d *BatchDecoder) replaysCandidates(caches [][]qwen.LayerCache, offsets []int, on []bool) bool {
	rb := d.rows
	if d.step == nil || rb == nil || !rb.holds(caches, offsets, on) || rb.t >= d.limit || rb.full() {
		return false
	}
	if rb.fixed && on != nil {
		for j, cs := range caches {
			if !on[j] && rb.lends(j, cs) {
				return false
			}
		}
	}
	return true
}

// KeepsCaches reports that a candidate step changes no cache tensor
// (qwen.CacheKeeper): it runs only as a recorded step over rows the batch
// holds (replaysCandidates), which writes the batch's pools and windows in
// place, and every row lists those.
func (d *BatchDecoder) KeepsCaches() bool { return true }

// StepRowsProbs is StepRowsCandidates reading the candidates'
// probabilities among every token as well (qwen.RowProbStepper), when the
// step was recorded with them (MEMDOORLLM_GGML_TOPK_PROBS).
func (d *BatchDecoder) StepRowsProbs(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool, k int, invT []float32, need bool) (ids []int32, vals, probs []float32, n int, row func(j int) []float32, ok bool) {
	if !d.replaysCandidates(caches, offsets, on) {
		return nil, nil, nil, 0, nil, false
	}
	st, p := d.stepOver(on, len(caches))
	ps, can := st.(engine.ProbCandidateStep)
	if !can || !ps.HasProbs() || ps.Candidates() < k {
		return nil, nil, nil, 0, nil, false // the step over the first rows is still to be recorded: StepFirst
	}
	if ids, vals, probs, n, ok = ps.RunRowsCandidateProbsOn(toks[:p], offsets[:p], firstOf(on, p), invT[:p], need); !ok {
		return nil, nil, nil, 0, nil, false
	}
	d.rows.advance()
	d.Last = "replay"
	return ids, vals, probs, n, ps.RowLogits, true
}

// stepSome steps the rows on as a batch of their own and returns B rows
// of logits, a held row's zeros.
func (d *BatchDecoder) stepSome(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool) []float32 {
	var ts []int32
	var offs []int
	var cs [][]qwen.LayerCache
	var at []int
	for j := range caches {
		if on[j] {
			ts, offs, cs, at = append(ts, toks[j]), append(offs, offsets[j]), append(cs, caches[j]), append(at, j)
		}
	}
	vocab := d.m.Cfg.UnpaddedVocab
	out := make([]float32, len(caches)*vocab)
	if len(at) == 0 {
		return out
	}
	floats := d.Step(b, ts, offs, cs)
	for i, j := range at {
		copy(out[j*vocab:(j+1)*vocab], floats[i*vocab:(i+1)*vocab])
	}
	return out
}

// record records the step and computes it, or returns nil when the
// backend does not record.
func (d *BatchDecoder) record(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	if d.off {
		return nil
	}
	rp, ok := b.(engine.BatchStepReplayer)
	if !ok {
		d.off, d.noRecord = true, true
		return nil
	}
	moved := rp.BeginBatchStep(offsets, d.rows.convs())
	if moved == nil {
		d.off, d.noRecord = true, true
		return nil
	}
	d.rows.setConvs(moved)
	d.rows.beginStep(offsets, true)
	m := d.m
	idsT := b.FromInt32(toks, len(toks))
	logits := m.logits(m.hiddenRows(idsT, len(toks), offsets, caches, nil))
	step, floats := rp.EndBatchStep(idsT, logits, d.rows.convs())
	d.rows.t++
	if step == nil {
		// Computed as usual: the windows are the step's results.
		d.failed++
		d.off = d.failed >= 3
		return floats
	}
	d.rows.setConvs(moved) // the step writes the new windows into its inputs
	d.rp, d.step, d.failed = rp, step, 0
	d.limit = d.rows.limit()
	d.rows.onRelease = d.Settle
	return floats
}

// ReplaysRows reports whether a step over caches with the rows on is the
// recorded step run again: nothing is pooled, recorded or allocated for it
// (qwen.RowsWouldReplay). The engine steps the replies between a prompt's
// slices only then.
func (d *BatchDecoder) ReplaysRows(offsets []int, caches [][]qwen.LayerCache, on []bool) bool {
	return d.step != nil && d.rows != nil && d.rows.holds(caches, offsets, on) && d.rows.t < d.limit && !d.rows.full()
}

// Ran is how the last Step ran (Last).
func (d *BatchDecoder) Ran() string { return d.Last }

// Settle ends the recorded step. The rows stay lent to the batch, which a
// next step of the same conversations reads on; anything else that uses
// a cache takes them back (qwen.Release, or the cache itself).
func (d *BatchDecoder) Settle() {
	if d.step != nil {
		d.step.Close()
		d.step = nil
	}
	for _, st := range d.first {
		st.Close()
	}
	d.first, d.firstUsed = nil, nil
	if rb := d.rows; rb != nil {
		rb.onRelease = nil
		if !rb.gone && rb.fixed && rb.empty() {
			// Kept for its step (keepEmpty): with the step ended, its pools go.
			d.rows = nil
			rb.release()
		}
	}
}

// KeepIfEmptied runs take, which takes rows back: when it takes the
// batch's last one, the batch stays with its pools and its recorded step
// (keepEmpty), pinned here, for the conversation that JoinEmpty takes in.
// The rows' pins went with the row: no session lists the pools now.
func (d *BatchDecoder) KeepIfEmptied(take func()) {
	rb := d.rows
	if rb == nil || rb.gone || !rb.fixed || d.step == nil {
		take()
		return
	}
	rb.keeping = true
	take()
	rb.keeping = false
	if sw, ok := rb.c.Backend.(engine.Sweeper); ok && !rb.gone && rb.empty() {
		sw.Pin(rb.tensors()...)
	}
}

// DropEmpty lets go of a batch kept with no row (KeepIfEmptied), its
// pools and its recorded step: before prompts that will not join it.
func (d *BatchDecoder) DropEmpty() {
	if rb := d.rows; rb != nil && !rb.gone && rb.fixed && rb.empty() {
		d.Settle()
	}
}

// JoinEmpty writes a conversation's caches into row j of the batch whose
// last row was taken back, its pools and its recorded step kept
// (keepEmpty), and lends them there (qwen.EmptyRowJoiner): the
// conversation's next step is the recorded one. False when there is no
// such batch of rows rows or the caches do not fit it: the batch is then
// released, and the next step pools the rows again.
func (d *BatchDecoder) JoinEmpty(b engine.Backend, caches []qwen.LayerCache, j, rows int) bool {
	rb := d.rows
	if rb == nil || rb.gone || !rb.fixed || !rb.empty() {
		return false
	}
	fits := d.step != nil && len(caches) == len(rb.visits) && j < len(rb.rows)
	for v := 0; fits && v < len(caches); v++ {
		x, ok := caches[v].(*VisitCache)
		fits = ok && x.canJoin(b, rb, v, j, rows)
	}
	if !fits {
		d.Settle()
		return false
	}
	for v, c := range caches {
		c.(*VisitCache).join(b, rb, v, j)
	}
	return true
}

// Drop ends the recorded step, as Settle, for caches about to be dropped
// (Engine.ResetSessions).
func (d *BatchDecoder) Drop() {
	d.Settle()
	d.rows = nil
}

// StepLaunch launches the next step of the batch's first rows, the
// conversations of caches, without waiting for it (qwen.PipeStepper): toks,
// set and ring as engine.PipeStep's LaunchRows. The rows are advanced as
// the step will leave them. ok false, nothing launched: the rows are not
// the batch's first, or no step recorded over exactly them can be launched.
func (d *BatchDecoder) StepLaunch(b engine.Backend, offsets []int, caches [][]qwen.LayerCache, k int, toks, set, ring []int32) bool {
	rb := d.rows
	if rb == nil || rb.gone || !rb.fixed || d.step == nil || len(caches) == 0 || len(caches) > len(rb.rows) {
		return false
	}
	for j := range rb.rows {
		if j < len(caches) {
			if rb.rows[j] == nil || !rb.lends(j, caches[j]) || offsets[j] != caches[j][0].Len() {
				return false
			}
		} else if rb.rows[j] != nil {
			return false
		}
	}
	if rb.t >= d.limit || rb.full() {
		return false
	}
	st := d.step
	if p := len(caches); p < len(rb.rows) {
		if st = d.first[p]; st == nil {
			return false
		}
		d.usedFirst(p)
	}
	ps, can := st.(engine.PipeStep)
	if !can || ps.Sampled() < k || !ps.Piped() || !ps.LaunchRows(offsets, toks, set, ring) {
		return false
	}
	d.flying = ps
	rb.advance()
	d.Last = "replay"
	return true
}

// StepCollect waits for the oldest step launched and returns its tokens,
// nil when none waits (qwen.PipeStepper).
func (d *BatchDecoder) StepCollect() []int32 {
	if d.flying != nil && d.flying.Launched() > 0 {
		return d.flying.Collect()
	}
	return nil
}

// Park keeps the row of the conversation of caches where it is, its reply
// ended: its keys and values stay in the batch's cells, and it takes them
// back only when it is used elsewhere. false, nothing done, when the batch
// does not hold the conversation or keeps no cells.
func (d *BatchDecoder) Park(caches []qwen.LayerCache) bool {
	rb := d.rows
	if rb == nil {
		return false
	}
	for j := range rb.rows {
		if rb.lends(j, caches) {
			return rb.parkRow(j)
		}
	}
	return false
}

// DropParked frees the blocks of the conversation of caches, parked in the
// batch, and leaves its caches empty: a prompt that shares nothing with it
// is about to be read in its place. false when it is not parked here.
func (d *BatchDecoder) DropParked(caches []qwen.LayerCache) bool {
	rb := d.rows
	if rb == nil || rb.gone || len(caches) == 0 {
		return false
	}
	for j, p := range rb.parked {
		if len(p.caches) > 0 && p.caches[0] == caches[0] {
			rb.dropParked(j)
			return true
		}
	}
	return false
}

// Cells is the batch's store of keys and values in blocks of cellBlock
// cells (a token of one visit each): those rows hold, parked ones included,
// and all of them. 0, 0 with no batch on cells.
func (d *BatchDecoder) Cells() (used, total int) {
	rb := d.rows
	if rb == nil || rb.gone {
		return 0, 0
	}
	for _, rc := range rb.cells {
		for _, bs := range rc.blocks {
			used += len(bs)
		}
		total += len(rc.free)
	}
	return used, total + used
}
