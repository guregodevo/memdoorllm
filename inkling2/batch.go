package inkling2

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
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
	m    *Model
	rows *rowBatch
	rp   engine.BatchStepReplayer
	step engine.BatchStep
	// limit is the batch's step (rowBatch.t) the recorded step runs to.
	limit int
	off   bool // the backend does not record, or recordings keep failing
	// noRecord: the backend does not record, whatever the rows.
	noRecord bool
	failed   int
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
	m := d.m
	visits := m.Cfg.Visits()
	for j, cs := range caches {
		if len(cs) != visits {
			panic(fmt.Sprintf("inkling2: conversation %d of a batch has %d caches, want %d: a batch decodes sessions of NewBatchSession", j, len(cs), visits))
		}
	}
	if on != nil && m.c.rows == nil {
		return d.stepSome(b, toks, offsets, caches, on)
	}
	if rb := d.rows; on != nil && rb != nil && rb.fixed {
		for j, cs := range caches {
			if !on[j] && rb.lends(j, cs) {
				rb.takeRow(j) // its reply ended: the caches as they are now
			}
		}
	}
	if d.step != nil {
		if d.rows.holds(caches, offsets, on) && d.rows.t < d.limit && !d.rows.full() {
			floats := d.step.RunRows(toks, offsets)
			d.rows.advance()
			d.Last = "replay"
			return floats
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
			return d.stepSome(b, toks, offsets, caches, on)
		}
	}
	if d.rows != nil {
		if floats := d.record(b, toks, offsets, caches); floats != nil {
			d.Last = "record"
			return floats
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
	return floats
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
	if d.rows != nil {
		d.rows.onRelease = nil
	}
}

// Drop ends the recorded step, as Settle, for caches about to be dropped
// (Engine.ResetSessions).
func (d *BatchDecoder) Drop() {
	d.Settle()
	d.rows = nil
}
