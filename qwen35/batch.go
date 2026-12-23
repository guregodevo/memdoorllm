package qwen35

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// BatchDecoder runs decode steps of several conversations, one token each,
// on a recorded step when the backend records one
// (engine.BatchStepReplayer): the step is recorded once for a set of
// conversations in an order and run again while the same ones decode in
// the same order and their caches have room, then recorded again.
type BatchDecoder struct {
	m       BatchForward
	rp      engine.BatchStepReplayer
	step    engine.BatchStep
	members []qwen.LayerCache // each conversation's first cache, in the step's order
	lens    []int             // each conversation's length after the step's runs
	all     [][]qwen.LayerCache
	off     bool
	failed  int
	plain   []qwen.LayerCache // each conversation's first cache, in the last plain step's order
	// first are the recorded steps over the batch's first rows, by how
	// many (engine.RowPrefix): they read and write the stacks and pools
	// of step, and end with it. noFirst: one could not be recorded.
	first map[int]engine.BatchStep
	// firstUsed are the row counts of first, least recently used first.
	firstUsed []int
	// flying is the step over the first rows the last launch ran on
	// (StepLaunch), nil when it ran on step.
	flying    engine.PipeStep
	everyRows int // steps over every row since the last over fewer
	noFirst   bool
	// kept are the recorded steps of the batches that were, by how many
	// rows (engine.RoomyRows): each runs on the stacks and pools in on,
	// and is the recorded step again when that many conversations decode
	// in them. stacks are step's. keptUsed: least recently kept first.
	kept     map[int]keptStep
	keptUsed []int
	stacks   []engine.Tensor
	// Rows is the most conversations a batch holds (the engine's slots),
	// 0 when not known: a stack with rows to spare (engine.RoomyRows) is
	// made of no more.
	Rows int
	// Last is how the last Step ran: "replay" (the recorded step run
	// again), "record" (recorded, then run) or "plain" (computed as usual).
	Last string
}

// recordAtJoin records the first step of rows that joined ahead
// (joinAhead), where it ran plain and the step after it was recorded:
// MEMDOORLLM_RECORD_AT_JOIN=0 turns it off. The plain step was to spare rows
// that change after one step a recording, but a join's cost is its copies
// (36 ms at 6 rows, 89-99 ms at 18-20 of the 27B, RTX 5090), the recording
// 26-42 ms either way, and a batch with no recorded step reads the next
// prompt in one piece (Engine.keepsStepFor): with arrivals 1.5 s apart,
// give or take 0.6 s, a stream's stops of 0.3 s 1.1, 0.35 -> 0, 0
// (2026-12-05, finding 130).
var recordAtJoin = envvar.Getenv("MEMDOORLLM_RECORD_AT_JOIN") != "0"

// SetRecordAtJoin sets MEMDOORLLM_RECORD_AT_JOIN for the steps from now on and
// returns the value it replaces.
func SetRecordAtJoin(on bool) bool {
	old := recordAtJoin
	recordAtJoin = on
	return old
}

// NewBatchDecoder is a batch decoder for the model.
func (m *Model) NewBatchDecoder() *BatchDecoder { return &BatchDecoder{m: m} }

// BatchForward is a model a BatchDecoder decodes: ForwardBatchT is the
// logits [1, B, vocab] of B conversations' next tokens idsT [B], row j at
// offsets[j] on caches[j], a list of LinearCache and KVCache (and caches
// of the model's own, which the decoder leaves alone); held, when not nil,
// are the rows on and off. A model whose step is not always the step
// before it also says so: RecordsAt(b, offsets) false has the step
// computed as usual, not recorded (Qwen4 past its indexer's budget, its
// picks made on the host).
type BatchForward interface {
	ForwardBatchT(b engine.Backend, idsT engine.Tensor, offsets []int, caches [][]qwen.LayerCache, held *RowsOn) engine.Tensor
	// JoinLayers is, for each cache of a conversation's list, the layer
	// whose sizes its rows are stacked or pooled by before a step
	// (joinAhead); neither for a cache that is left as it is.
	JoinLayers() []JoinLayer
}

// JoinLayer is the layer a cache belongs to: a delta net layer for a
// LinearCache, an attention layer for a KVCache.
type JoinLayer struct {
	Linear *GatedDeltaNet
	Attn   *Attention
}

// JoinLayers is the model's blocks, a cache each (BatchForward).
func (m *Model) JoinLayers() []JoinLayer {
	if m.hc != nil {
		return m.hyperJoinLayers()
	}
	out := make([]JoinLayer, len(m.Blocks))
	for i, blk := range m.Blocks {
		out[i] = JoinLayer{Linear: blk.Linear, Attn: blk.Attn}
		if c := blk.Conv; c != nil {
			out[i].Linear = TailLayer(c.K-1, c.C)
		}
		if mb := blk.Mamba; mb != nil {
			out[i].Linear = mb.joinLayer()
		}
	}
	return out
}

// ForwardBatchT is the model's batched forward (BatchForward).
func (m *Model) ForwardBatchT(b engine.Backend, idsT engine.Tensor, offsets []int, caches [][]qwen.LayerCache, held *RowsOn) engine.Tensor {
	return m.forwardBatchT(b, idsT, offsets, caches, held)
}

// Step computes one decode step: conversation j reads toks[j] at
// offsets[j] on caches[j]. It returns B rows of vocab logits.
func (d *BatchDecoder) Step(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	return d.StepOn(b, toks, offsets, caches, nil)
}

// StepOn is Step with rows held: on[j] false holds conversation j, whose
// caches stay as they were (its row is computed, and its logits are not
// to be read). on nil holds none. A batch whose rows stay while some are
// held keeps its stacks and its recorded step (qwen.StepRows).
func (d *BatchDecoder) StepOn(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool) []float32 {
	if d.step != nil {
		hs, holds := d.step.(engine.HeldStep)
		if d.same(caches) && d.step.FitsRows(offsets) && (on == nil || holds) {
			var floats []float32
			if on != nil {
				floats = hs.RunRowsOn(toks, offsets, on)
			} else {
				floats = d.step.RunRows(toks, offsets)
			}
			d.replayed(caches, offsets, on)
			return floats
		}
		d.Settle()
	}
	recordNow := true
	if engine.MoveRows && on == nil {
		d.joinAhead(b, caches, offsets)
		if d.adopt(caches, offsets) {
			floats := d.step.RunRows(toks, offsets)
			d.replayed(caches, offsets, nil)
			return floats
		}
		// The rows are stacked and pooled: their first step is recorded
		// (recordAtJoin). Off, it runs plain on the stacks, in place, and
		// the next one is recorded.
		recordNow = recordAtJoin || d.ranPlain(caches)
	}
	if recordNow {
		if floats := d.record(b, toks, offsets, caches, on, false); floats != nil {
			d.Last = "record"
			return floats
		}
	}
	d.Last = "plain"
	if engine.MoveRows {
		d.plain = d.plain[:0]
		for _, cs := range caches {
			d.plain = append(d.plain, cs[0])
		}
	}
	var held *rowsOn
	if on != nil {
		held = rowsOnFor(b, on)
	}
	var prev []engine.Tensor
	if _, appends := b.(engine.KVAppender); appends {
		prev = qwen.CacheTensors(caches)
	}
	floats := qwen.ReadFreed(b, d.m.ForwardBatchT(b, b.FromInt32(toks, len(toks)), offsets, caches, held), prev, caches)
	holdRows(b, caches, offsets, on)
	return floats
}

// StepFirst is StepOn over the batch's first rows when the last rows are
// held (qwen.FirstRowsStepper, engine.RowPrefix): the rows up to the last
// one on, rounded up to a multiple of engine.RowPrefix, run a recorded
// step of their own over the same stacks and pools, recorded the first
// time that many rows run. It returns the logits of the rows it computed
// and how many they are: every row, by StepOn, when no row can be left
// out or the batch has no recorded step yet.
func (d *BatchDecoder) StepFirst(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool) ([]float32, int) {
	n := len(caches)
	p := firstRows(on, n)
	_, writes := b.(engine.PrefixWriter)
	if p >= n || !writes || d.noFirst || d.step == nil || !d.same(caches) {
		d.everyRow()
		return d.StepOn(b, toks, offsets, caches, on), n
	}
	d.usedFirst(p)
	if st := d.first[p]; st != nil {
		if hs, holds := st.(engine.HeldStep); holds && st.FitsRows(offsets[:p]) {
			floats := hs.RunRowsOn(toks[:p], offsets[:p], on[:p])
			d.replayed(caches[:p], offsets[:p], on[:p])
			return floats, p
		}
		st.Close()
		delete(d.first, p)
	}
	if floats := d.record(b, toks[:p], offsets[:p], caches[:p], on[:p], true); floats != nil {
		d.Last = "record"
		return floats, p
	}
	d.noFirst = true
	return d.StepOn(b, toks, offsets, caches, on), n
}

// firstRows is how many of n rows a step computes with engine.RowPrefix:
// up to the last row on, rounded up to a multiple of it, at least 1 (one
// reply alone is a step over its row, launched ahead as any); n with it unset.
func firstRows(on []bool, n int) int {
	m := engine.RowPrefix
	if m <= 0 || on == nil {
		return n
	}
	last := 0
	for j, o := range on {
		if o {
			last = j + 1
		}
	}
	return min(n, max(1, (last+m-1)/m*m))
}

// SwapRows exchanges rows i and j of the batch the recorded steps run on
// (qwen.SwapRows moved the conversations): the steps stay.
func (d *BatchDecoder) SwapRows(i, j int) {
	if d.step == nil || i >= len(d.members) || j >= len(d.members) {
		return
	}
	d.members[i], d.members[j] = d.members[j], d.members[i]
	d.all[i], d.all[j] = d.all[j], d.all[i]
	d.lens[i], d.lens[j] = d.lens[j], d.lens[i]
}

// firstStepsKept is the most recorded steps over first rows kept beside
// the batch's own: each holds its graph's buffer on the device, and a
// burst that fills the slots six at a time left one for 6, 12 and 18 rows
// behind (~3 GB of a 32 GB card with the 27B, r65).
const firstStepsKept = 3

// usedFirst notes that the step over the first p rows is the one in use
// and ends the least recently used ones past firstStepsKept.
// everyRow notes a step over every row: after 64 in a row the steps kept
// for fewer rows are ended, their buffers freed (a burst's steady state).
func (d *BatchDecoder) everyRow() {
	if d.everyRows++; d.everyRows == 64 && len(d.first) > 0 {
		d.closeFirst()
	}
}

func (d *BatchDecoder) usedFirst(p int) {
	d.everyRows = 0
	for i, q := range d.firstUsed {
		if q == p {
			d.firstUsed = append(d.firstUsed[:i], d.firstUsed[i+1:]...)
			break
		}
	}
	d.firstUsed = append(d.firstUsed, p)
	for len(d.firstUsed) > firstStepsKept {
		old := d.firstUsed[0]
		d.firstUsed = d.firstUsed[1:]
		if st := d.first[old]; st != nil {
			st.Close()
			delete(d.first, old)
		}
	}
}

// closeFirst ends the recorded steps over the batch's first rows.
func (d *BatchDecoder) closeFirst() {
	d.flying = nil
	for _, st := range d.first {
		st.Close()
	}
	d.first, d.firstUsed = nil, nil
}

// replayed advances the caches over a replayed step: a held row (on[j]
// false) stays at its length.
func (d *BatchDecoder) replayed(caches [][]qwen.LayerCache, offsets []int, on []bool) {
	for j, cs := range caches {
		if on != nil && !on[j] {
			d.lens[j] = offsets[j]
			continue
		}
		for _, c := range cs {
			if rc, ok := c.(qwen.RowCache); ok {
				rc.RowReplayed(offsets[j])
			}
		}
		d.lens[j] = offsets[j] + 1
	}
	d.Last = "replay"
}

// StepCandidates is Step reading each row's candidates, its n most likely
// tokens and their logits, instead of every logit (qwen.CandidateStepper):
// when the step replays one recorded with at least k a row
// (MEMDOORLLM_GGML_TOPK). ok false, nothing run, otherwise.
func (d *BatchDecoder) StepCandidates(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, k int) (ids []int32, vals []float32, n int, ok bool) {
	if d.step == nil || !d.same(caches) || !d.step.FitsRows(offsets) {
		return nil, nil, 0, false
	}
	cs, can := d.step.(engine.CandidateStep)
	if !can || cs.Candidates() < k {
		return nil, nil, 0, false
	}
	if ids, vals, n, ok = cs.RunRowsCandidates(toks, offsets); !ok {
		return nil, nil, 0, false
	}
	d.replayed(caches, offsets, nil)
	return ids, vals, n, true
}

// StepLaunch launches the next step of the rows at offsets without
// waiting for it (qwen.PipeStepper): toks, set and ring as
// engine.PipeStep's LaunchRows (nil: what the step before left on the
// device). The caches are advanced as the step will leave them. ok false,
// nothing launched: no step recorded for these rows that can be.
func (d *BatchDecoder) StepLaunch(b engine.Backend, offsets []int, caches [][]qwen.LayerCache, k int, toks, set, ring []int32) bool {
	st := d.stepOver(caches)
	if st == nil || !st.FitsRows(offsets) {
		qwen.LogPipe(fmt.Sprintf("StepLaunch: no step over these rows (%v) or no room", st != nil))
		return false
	}
	ps, can := st.(engine.PipeStep)
	if !can || ps.Sampled() < k || !ps.Piped() || !ps.LaunchRows(offsets, toks, set, ring) {
		if can {
			qwen.LogPipe(fmt.Sprintf("StepLaunch: sampled %d of %d, piped %v", ps.Sampled(), k, ps.Piped()))
		}
		return false
	}
	if d.flying = nil; st != d.step {
		d.flying = ps
		d.usedFirst(len(caches))
	}
	d.replayed(caches, offsets, nil)
	return true
}

// StepNeedsTokens reports that the step over caches launched ahead must be
// given the host's tokens (qwen.TokenStepper).
func (d *BatchDecoder) StepNeedsTokens(caches [][]qwen.LayerCache) bool {
	nt, ok := d.stepOver(caches).(interface{ NeedsTokens() bool })
	return ok && nt.NeedsTokens()
}

// stepOver is the recorded step whose rows are caches' conversations: the
// batch's, or the one kept for its first rows when they are those
// (engine.RowPrefix on rows that stay in place); nil for none.
func (d *BatchDecoder) stepOver(caches [][]qwen.LayerCache) engine.BatchStep {
	if d.step == nil {
		return nil
	}
	if d.same(caches) {
		return d.step
	}
	p := len(caches)
	if p == 0 || p >= len(d.members) || d.first[p] == nil {
		return nil
	}
	for j, cs := range caches {
		if cs[0] != d.members[j] {
			return nil
		}
	}
	return d.first[p]
}

// StepCollect waits for the oldest step launched and returns its tokens,
// nil when none waits (qwen.PipeStepper).
func (d *BatchDecoder) StepCollect() []int32 {
	if d.flying != nil && d.flying.Launched() > 0 {
		return d.flying.Collect()
	}
	if ps, ok := d.step.(engine.PipeStep); ok && ps.Launched() > 0 {
		return ps.Collect()
	}
	return nil
}

// StepSampled is StepCandidates with each row's token drawn on the device
// (qwen.SampleStepper): when the step replays one recorded with the draw
// over at least k candidates a row. ok false, nothing run, otherwise.
func (d *BatchDecoder) StepSampled(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, k int, set, ring []int32) ([]int32, bool) {
	if d.step == nil || !d.same(caches) || !d.step.FitsRows(offsets) {
		return nil, false
	}
	ss, can := d.step.(engine.SampleStep)
	if !can || ss.Sampled() < k {
		return nil, false
	}
	out, ok := ss.RunRowsSampled(toks, offsets, set, ring)
	if !ok {
		return nil, false
	}
	d.replayed(caches, offsets, nil)
	return out, true
}

// StepRowsCandidates is StepCandidates with rows held
// (qwen.RowCandidateStepper): the step over every row, or with
// engine.RowPrefix the one kept for the first rows up to the last one on,
// when it is recorded, fits the rows and reads at least k candidates a
// row. It returns the candidates of the rows it computed, the first rows,
// and how many they are. ok false, nothing run, otherwise: the caller
// steps as usual, which records what is missing.
func (d *BatchDecoder) StepRowsCandidates(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool, k int) (ids []int32, vals []float32, n, rows int, ok bool) {
	if d.step == nil || !d.same(caches) {
		return nil, nil, 0, 0, false
	}
	st, p := d.step, len(caches)
	if _, writes := b.(engine.PrefixWriter); writes && !d.noFirst {
		if f := firstRows(on, p); f < p {
			if st = d.first[f]; st == nil {
				return nil, nil, 0, 0, false
			}
			p = f
		}
	}
	if p == len(caches) {
		d.everyRow()
	} else {
		d.usedFirst(p)
	}
	cs, can := st.(engine.HeldCandidateStep)
	if !can || cs.Candidates() < k || !st.FitsRows(offsets[:p]) {
		return nil, nil, 0, 0, false
	}
	if ids, vals, n, ok = cs.RunRowsCandidatesOn(toks[:p], offsets[:p], on[:p]); !ok {
		return nil, nil, 0, 0, false
	}
	d.replayed(caches[:p], offsets[:p], on[:p])
	return ids, vals, n, p, true
}

// rowsOnFor is the rows on and off: the backend's (a recorded step's
// inputs) when it holds rows, else tensors of their own.
func rowsOnFor(b engine.Backend, on []bool) *rowsOn {
	if rh, ok := b.(engine.RowHolder); ok {
		o, f := rh.RowsOn(on)
		return &rowsOn{on: o, off: f}
	}
	ov, fv := make([]float32, len(on)), make([]float32, len(on))
	for j, r := range on {
		if r {
			ov[j] = 1
		} else {
			fv[j] = 1
		}
	}
	return &rowsOn{on: b.FromFloats(ov, len(on), 1, 1, 1), off: b.FromFloats(fv, len(on), 1, 1, 1)}
}

// holdRows sets a held conversation's caches back to its length after a
// step that wrote every row: the recurrent state kept itself (rowsOn), the
// keys and values the step wrote past the length are not read.
func holdRows(b engine.Backend, caches [][]qwen.LayerCache, offsets []int, on []bool) {
	for j, cs := range caches {
		if on == nil || on[j] {
			continue
		}
		for _, c := range cs {
			if rc, ok := c.(qwen.RowCache); ok {
				rc.RowHeld(b, offsets[j])
			}
		}
	}
}

// StepBytes is the device memory the recorded step's results take, 0 with
// no step recorded or one that does not say (engine.SizedStep).
func (d *BatchDecoder) StepBytes() int64 {
	if st, ok := d.step.(engine.SizedStep); ok {
		return st.Bytes()
	}
	return 0
}

// Replays reports whether a step of these conversations at these offsets is
// the recorded step run again: nothing is stacked, recorded or allocated
// for it (qwen.WouldReplay).
func (d *BatchDecoder) Replays(offsets []int, caches [][]qwen.LayerCache) bool {
	return d.step != nil && d.same(caches) && fitsNow(d.step, offsets)
}

// ReplaysRows reports whether a step over caches with the rows on (StepFirst
// on rows that stay in place) is a recorded step run again, the batch's or
// the one kept for its first rows: nothing is stacked, recorded or
// allocated for it (qwen.RowsWouldReplay).
func (d *BatchDecoder) ReplaysRows(offsets []int, caches [][]qwen.LayerCache, on []bool) bool {
	if d.step == nil || !d.same(caches) {
		return false
	}
	n := len(caches)
	p := firstRows(on, n)
	if p >= n || d.noFirst {
		_, holds := d.step.(engine.HeldStep)
		return holds && fitsNow(d.step, offsets)
	}
	st := d.first[p]
	if st == nil {
		return false
	}
	_, holds := st.(engine.HeldStep)
	return holds && fitsNow(st, offsets[:p])
}

// fitsNow: the step has room for these rows now (ggml's FitsRowsNow), the
// check of a step between a prompt's slices; FitsRows elsewhere.
func fitsNow(st engine.BatchStep, offsets []int) bool {
	if n, ok := st.(interface{ FitsRowsNow([]int) bool }); ok {
		return n.FitsRowsNow(offsets)
	}
	return st.FitsRows(offsets)
}

// Ran is how the last Step ran (Last).
func (d *BatchDecoder) Ran() string { return d.Last }

// Settle ends the recorded step: each conversation's caches are viewed at
// their real lengths. The scheduler calls it before anything else touches
// the caches (a prefill, a conversation joining or leaving).
func (d *BatchDecoder) Settle() {
	if d.step == nil {
		return
	}
	for j, cs := range d.all {
		for _, c := range cs {
			if rc, ok := c.(qwen.RowCache); ok {
				rc.RowSettled(d.rp, d.lens[j])
			}
		}
	}
	if d.stacks != nil {
		d.keep(len(d.members), keptStep{d.step, d.stacks})
	} else {
		d.step.Close()
	}
	d.closeFirst()
	d.step, d.members, d.all, d.lens, d.stacks = nil, nil, nil, nil, nil
}

// Drop ends the recorded step without setting the caches at their
// lengths: for caches about to be dropped (Engine.ResetSessions).
func (d *BatchDecoder) Drop() {
	if d.step != nil {
		d.step.Close()
	}
	d.closeFirst()
	d.Forget()
	d.step, d.members, d.all, d.lens, d.stacks = nil, nil, nil, nil, nil
}

// ranPlain reports whether the last plain step was of these conversations
// in this order.
func (d *BatchDecoder) ranPlain(caches [][]qwen.LayerCache) bool {
	if len(caches) != len(d.plain) {
		return false
	}
	for j, cs := range caches {
		if cs[0] != d.plain[j] {
			return false
		}
	}
	return true
}

func (d *BatchDecoder) same(caches [][]qwen.LayerCache) bool {
	if len(caches) != len(d.members) {
		return false
	}
	for j, cs := range caches {
		if cs[0] != d.members[j] {
			return false
		}
	}
	return true
}

// record records the step and computes it, or returns nil when it cannot
// be recorded now: the conversations' recurrent states are not stacked in
// this order yet (the plain step that comes first stacks them), or the
// backend does not record. first records a step over the first rows of
// the batch's recorded step (StepFirst): kept beside it, on its stacks,
// nil with nothing computed when the stacks cannot be the step's as they
// are.
func (d *BatchDecoder) record(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache, on []bool, first bool) []float32 {
	if d.off {
		engine.NotRecorded("the backend records no batched step")
		return nil
	}
	rp, ok := b.(engine.BatchStepReplayer)
	if !ok {
		d.off = true
		engine.NotRecorded("the backend records no batched step")
		return nil
	}
	if _, holds := b.(engine.RowHolder); on != nil && !holds {
		engine.NotRecorded("rows held on a backend that holds none")
		return nil // computed as usual
	}
	if ra, ok := d.m.(interface {
		RecordsAt(b engine.Backend, offsets []int) bool
	}); ok && !ra.RecordsAt(b, offsets) {
		engine.NotRecorded("a row past the indexers' budget")
		return nil // computed as usual
	}
	var stacks []*lentRow // per recurrent layer, the batch's stack
	var layers []int
	for i, c := range caches[0] {
		lc, ok := c.(*LinearCache)
		if !ok {
			continue
		}
		col := make([]*LinearCache, len(caches))
		for j := range caches {
			col[j] = caches[j][i].(*LinearCache)
		}
		st := lc.lentStack(col)
		if st == nil {
			engine.NotRecorded("the rows are not stacked in this order yet")
			return nil
		}
		stacks = append(stacks, st)
		layers = append(layers, i)
	}
	var carry []engine.Tensor
	for _, st := range stacks {
		carry = append(carry, st.conv, st.state)
	}
	moved := rp.BeginBatchStep(offsets, carry)
	if moved == nil {
		d.off = d.off || !first
		engine.NotRecorded("the backend records no batched step")
		return nil
	}
	if first {
		for i := range carry {
			if moved[i] != carry[i] {
				// A copy of the stacks: the step would part from the others.
				if ab, ok := rp.(interface{ AbortStep() }); ok {
					ab.AbortStep()
				}
				return nil
			}
		}
	}
	hand := func(ts []engine.Tensor) {
		for k, i := range layers {
			for j := range caches {
				caches[j][i].(*LinearCache).lent = &lentRow{b: b, conv: ts[2*k], state: ts[2*k+1], row: j}
			}
		}
	}
	hand(moved)
	var held *rowsOn
	if on != nil {
		held = rowsOnFor(b, on)
	}
	idsT := b.FromInt32(toks, len(toks))
	logits := d.m.ForwardBatchT(b, idsT, offsets, caches, held)
	var next []engine.Tensor
	for _, i := range layers {
		l := caches[0][i].(*LinearCache).lent
		next = append(next, l.conv, l.state)
	}
	step, floats := rp.EndBatchStep(idsT, logits, next)
	lens := make([]int, len(offsets))
	for j, o := range offsets {
		lens[j] = o + 1
		if on != nil && !on[j] {
			lens[j] = o
		}
	}
	holdRows(b, caches, offsets, on)
	if first {
		// The stacks hold the step whether it can be replayed or not.
		copy(d.lens, lens)
		if step == nil {
			d.noFirst = true
			return floats
		}
		if d.first == nil {
			d.first = map[int]engine.BatchStep{}
		}
		d.first[len(caches)] = step
		return floats
	}
	if step == nil {
		// Computed as usual: the caches hold the step; view the key and
		// value caches at their lengths.
		d.failed++
		d.off = d.failed >= 3
		for j, cs := range caches {
			for _, c := range cs {
				if rc, ok := c.(qwen.RowCache); ok {
					rc.RowSettled(rp, lens[j])
				}
			}
		}
		return floats
	}
	hand(moved)
	d.rp, d.step, d.failed, d.lens = rp, step, 0, lens
	d.stacks = nil
	if roomyOn(b) && on == nil {
		d.stacks = stacksOf(caches)
	}
	d.members = make([]qwen.LayerCache, len(caches))
	d.all = make([][]qwen.LayerCache, len(caches))
	for j, cs := range caches {
		d.members[j], d.all[j] = cs[0], cs
	}
	return floats
}
