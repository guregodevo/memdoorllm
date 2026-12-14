package inkling2

import (
	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// convSlots is the number of short convolutions in a layer: the keys', the
// values', the one after attention and the one after the MLP.
const convSlots = 4

// VisitCache is the cross-step state of one layer visit: the keys and values
// its attention reads (the last window-1 on a sliding layer, all of them on
// a full one) and the tail of each short convolution's input.
//
// A convolution tail holds no history and a sliding layer drops its old
// keys, so the cache returns only to a mark, as a recurrent layer's does.
type VisitCache struct {
	K, V engine.Tensor // [1, kv heads, T, head dim], model dtype
	// Conv is each convolution's tail, float32 [1, kernel-1, channels].
	// When rel is set it is the last window instead, [1, channels, kernel]
	// with the newest input last: a token's input is shifted into it in
	// one node (tail and kept turn the one into the other).
	Conv  [convSlots]engine.Tensor
	steps int

	// rel is set on a backend that runs a decode step's attention itself
	// (engine.RelAttention): the keys and values are kept f16, in buffers
	// the backend appends to in place, and a sliding layer's window is the
	// attention's mask. A cut is a shorter view.
	rel engine.RelAttention
	// first is the position of the first token K and V hold: a sliding
	// layer on such a backend drops the tokens its window no longer
	// reaches (trim), and a cut can then go back only as far as the
	// window before it is held (reach).
	first int
	// window is the sliding layer's window, set when it first drops keys.
	window int
	// slides is the window of the visit's layer, 0 for full attention, from
	// the session's first cache on: MarkKeepsNothing asks before any key
	// is dropped.
	slides int

	marks map[int]visitMark

	// upTo is the most tokens the conversation holds by the end of the
	// reply being decoded, 0 when not told (qwen.LengthHinter): a full
	// visit's ring on fixed rows is made long enough for it.
	upTo int

	// last is what the last forward of more than one token read, kept so
	// the cache can be cut back inside it: a run of drafted tokens is
	// verified in one pass, and the ones the model would not have written
	// are taken back.
	last *visitSpan

	// lent is set while the conversation decodes in a batch that pools its
	// rows (rowBatch): its keys, values and convolution windows are then
	// its row of the batch's, and K, V and Conv are nil. Anything else that
	// reads or changes the cache takes every row of the batch back first
	// (own).
	lent *rowLent
	// noSpan: of a forward of several tokens only the length is kept (KeepSpans).
	noSpan bool
	// parked: the reply ended and its keys and values are still the cells
	// of its row of this batch (parkOn); K and V are nil until own.
	parked *rowLent
}

// visitSpan is one forward of n tokens: the keys and values before any
// trimming, and each convolution's whole input (its tail before the pass,
// then the n new rows).
type visitSpan struct {
	n       int
	k, v    engine.Tensor
	windows [convSlots]engine.Tensor
	keep    int // the bound on the keys kept, 0 for none
	tail    int // rows of a convolution tail (kernel-1)
	// light: only n is kept (KeepSpans(false)): the pass is not cut back
	// into, and CanTruncate answers as with the whole span.
	light bool
}

// visitMark is the state at one earlier length. A forward pass makes new
// tensors and never writes into these. On a backend that keeps the keys
// whole (rel) k and v are nil, the mark a cut of K and V, or a copy of the
// window before the mark once K and V no longer hold it (keepMarks).
type visitMark struct {
	k, v engine.Tensor
	conv [convSlots]engine.Tensor
	// hk, hv are k and v in host memory instead (hostMarks): what a
	// sliding layer keeps of its window at a mark, read only when a turn
	// returns there.
	hk, hv engine.HostCopy
}

// kept reports whether the mark holds the window its keys were dropped
// from, on the device or in host memory.
func (m visitMark) kept() bool { return m.k != nil || m.hk != nil }

// hostMarks (MEMDOORLLM_INKLING_HOST_MARKS=1) keeps a sliding layer's window at
// a mark in host memory: 160 MiB a conversation on the device for Inkling
// 2 Mini, read back only when a turn returns to the mark.
var hostMarks = envvar.Getenv("MEMDOORLLM_INKLING_HOST_MARKS") == "1"

// SetHostMarks sets MEMDOORLLM_INKLING_HOST_MARKS for the marks made from now
// on: the default memdoorllm resolves at start (memdoorllm.Open).
func SetHostMarks(on bool) { hostMarks = on }

// HostMarks reports whether marks are kept in host memory.
func HostMarks() bool { return hostMarks }

// window is the mark's window on the device, made again from host memory
// when it was kept there.
func (m visitMark) window(b engine.Backend) (engine.Tensor, engine.Tensor) {
	if m.hk != nil {
		hk := b.(engine.HostKeeper)
		return hk.FromHost(m.hk), hk.FromHost(m.hv)
	}
	return m.k, m.v
}

func (c *VisitCache) Len() int { return c.steps }

func (c *VisitCache) CanTruncate(n int) bool {
	if n == 0 || n >= c.steps {
		return true
	}
	if c.rel != nil && n < c.reach() {
		m, ok := c.marks[n]
		return ok && m.kept() // the keys it reads were dropped, unless it kept them
	}
	if c.last != nil && n > c.steps-c.last.n {
		return true
	}
	_, ok := c.marks[n]
	return ok
}

// reach is the first length the cache can be cut back to from K and V: a
// token at n reads the window-1 keys before it, which must be held. A
// cut to a length between first and reach read fewer keys than the
// model's: a mark the trim kept there gave the next turn other logits
// than a fresh session's (TestGGMLATrimKeepsTheNextTurnsMark).
func (c *VisitCache) reach() int {
	first := c.first
	if (c.lent != nil || c.parked != nil) && c.window > 0 {
		// A row of a pool comes back with the ring's last window-1 keys
		// (giveBack): what it will hold, not what it held when lent.
		first = max(first, c.steps-(c.window-1))
	}
	if first == 0 {
		return 0
	}
	return first + max(c.window-1, 0)
}

// Truncate returns to the mark at n, or resets. The marks past n go.
func (c *VisitCache) Truncate(b engine.Backend, n int) {
	if c.parked != nil {
		if n >= c.steps {
			return // the blocks stay where they are
		}
		if n == 0 {
			c.parked.batch.dropParked(c.parked.row) // nothing of it is read again
		} else if readOnCells() && c.parked.batch.cutParked(c.parked.row, n) {
			// Cut back where the row is: its next tokens are read there.
			c.Conv, c.steps, c.last = c.marks[n].conv, n, nil
			for at := range c.marks {
				if at > n {
					delete(c.marks, at)
				}
			}
			return
		}
	}
	c.own()
	if n >= c.steps {
		return
	}
	if s := c.last; s != nil && !s.light && n > c.steps-s.n && (c.rel == nil || n >= c.reach()) {
		// Inside the last pass: its first kept tokens stay.
		kept := n - (c.steps - s.n)
		total := s.k.Shape()[2] - (s.n - kept)
		if c.rel != nil {
			c.K, c.V = c.cut(b, n)
		} else {
			c.K, c.V = b.Slice(s.k, 2, 0, total), b.Slice(s.v, 2, 0, total)
			if s.keep > 0 && total > s.keep {
				c.K, c.V = b.Slice(c.K, 2, total-s.keep, total), b.Slice(c.V, 2, total-s.keep, total)
			}
		}
		for i, w := range s.windows {
			if w != nil {
				c.Conv[i] = c.kept(b, b.Slice(w, 1, kept, kept+s.tail))
			}
		}
		c.steps, c.last = n, nil
		for at := range c.marks {
			if at > n {
				delete(c.marks, at)
			}
		}
		return
	}
	c.last = nil
	if m, ok := c.marks[n]; ok && c.rel != nil && n >= c.reach() {
		k, v := c.cut(b, n)
		c.K, c.V, c.Conv, c.steps = k, v, m.conv, n
	} else if ok && c.rel != nil && m.kept() {
		// The window the mark kept: the keys from its start.
		k, v := m.window(b)
		c.K, c.V, c.Conv, c.steps = k, v, m.conv, n
		c.first = n - k.Shape()[2]
	} else if ok && c.rel == nil {
		c.K, c.V, c.Conv, c.steps = m.k, m.v, m.conv, n
	} else {
		c.K, c.V, c.Conv, c.steps, c.first = nil, nil, [convSlots]engine.Tensor{}, 0, 0
	}
	for at := range c.marks {
		if at > n {
			delete(c.marks, at)
		}
	}
}

func (c *VisitCache) Mark() {
	if c.parked != nil && c.steps > 0 && readOnCells() {
		if c.marks == nil {
			c.marks = map[int]visitMark{}
		}
		c.marks[c.steps] = visitMark{conv: c.Conv} // the keys stay cells
		return
	}
	c.own()
	if c.steps == 0 {
		return
	}
	if c.marks == nil {
		c.marks = map[int]visitMark{}
	}
	if c.rel != nil {
		c.marks[c.steps] = visitMark{conv: c.Conv}
		return
	}
	c.marks[c.steps] = visitMark{k: c.K, v: c.V, conv: c.Conv}
}

func (c *VisitCache) Forget(n int) { delete(c.marks, n) }

func (c *VisitCache) Tensors() []engine.Tensor {
	var ts []engine.Tensor
	if l := c.lent; l != nil {
		// The batch's pool and windows: every row lists them.
		vr := l.batch.visits[l.visit]
		ts = append(ts, vr.kp, vr.vp)
		for _, w := range vr.conv {
			if w != nil {
				ts = append(ts, w)
			}
		}
	}
	add := func(k, v engine.Tensor, conv [convSlots]engine.Tensor) {
		for _, t := range [2]engine.Tensor{k, v} {
			if t != nil {
				ts = append(ts, t)
			}
		}
		for _, t := range conv {
			if t != nil {
				ts = append(ts, t)
			}
		}
	}
	add(c.K, c.V, c.Conv)
	if c.last != nil {
		add(c.last.k, c.last.v, c.last.windows)
	}
	for _, m := range c.marks {
		add(m.k, m.v, m.conv)
	}
	return ts
}

// updateFresh is update for a prompt's first chunk whose attention reads
// the forward's own keys and values (attendFresh): the cache keeps them
// as they are, the next append moves them into a buffer with room. Made
// into one at once (StartCache), their copies beside the batched
// attention wrote out of bounds (a SIGSEGV in cudaMemcpy2DAsync, 8 prompts
// of 100 tokens, Inkling 2 Mini, RTX 5090, 2026-12-09).
func (c *VisitCache) updateFresh(b engine.Backend, k, v engine.Tensor) {
	c.K, c.V = b.Cast(k, engine.F16), b.Cast(v, engine.F16)
}

// update appends this step's keys and values and returns all the attention
// may read. keep bounds what stays for the next step (0: everything).
func (c *VisitCache) update(b engine.Backend, k, v engine.Tensor, keep int) (engine.Tensor, engine.Tensor) {
	if c.rel != nil {
		k, v = b.Cast(k, engine.F16), b.Cast(v, engine.F16)
		if c.K != nil {
			k, v = b.Concat(c.K, k, 2), c.rel.AppendValuesT(c.V, v)
		} else if sc, ok := c.rel.(cacheStarter); ok && firstChunkCache && k.Shape()[2] > 1 {
			k, v = sc.StartCache(k, v)
		}
		c.K, c.V = k, v
		return k, v
	}
	if c.K != nil {
		k, v = b.Concat(c.K, k, 2), b.Concat(c.V, v, 2)
	}
	c.K, c.V = k, v
	if c.last != nil && !c.last.light {
		c.last.k, c.last.v, c.last.keep = k, v, keep
	}
	if n := k.Shape()[2]; keep > 0 && n > keep {
		c.K, c.V = b.Slice(k, 2, n-keep, n), b.Slice(v, 2, n-keep, n)
	}
	return k, v
}

// atLength views K and V at the cache's length when they hold more slots:
// a step computed as usual pads the keys to a bucket (160 slots at 139
// tokens), and a cache whose keys were not its length was refused by the
// batch's pools and by a row, for good: its conversation then decoded
// plain, 38 to 45 ms a step against 14.5 (RTX 5090, finding 158).
func (c *VisitCache) atLength(b engine.Backend) {
	if c.rel == nil || c.K == nil || c.V == nil || c.lent != nil {
		return
	}
	if c.K.Shape()[2] > c.steps-c.first && c.steps > c.first {
		c.K, c.V = c.cut(b, c.steps)
	}
}

// cut is K and V at n positions, on a backend that keeps them whole.
func (c *VisitCache) cut(b engine.Backend, n int) (engine.Tensor, engine.Tensor) {
	return b.Slice(c.K, 2, 0, n-c.first), b.Slice(c.V, 2, 0, n-c.first)
}

// trimSlack is how far past its window a sliding layer's keys and values
// grow before the oldest are dropped. A drop copies what is kept into a
// buffer of its own, so it is done in strides; a cut back into a reply
// reaches this far behind the window.
var trimSlack = 4096

// trim drops the keys and values a sliding layer's window no longer
// reaches, on a backend that keeps them whole (rel): the next token at
// position steps sees window-1 before it. Without it every sliding layer
// kept the whole context, and a 32 GB card held about 40,000 tokens of the
// published model where its full layers alone allow 160,000 ("no room on
// the device" at 28,000 tokens of reply, 2026-11-27). Called between
// forward passes; the marks before the new first position go.
func (c *VisitCache) trim(window int) {
	if c.rel == nil || window <= 0 || c.K == nil {
		return
	}
	keep := window - 1
	held := c.steps - c.first
	if held <= keep+trimSlack {
		return
	}
	c.dropFront(window, held-keep)
}

// dropFront drops the first drop keys and values of a sliding layer of
// window, on a backend that keeps them whole (rel), and its marks that
// cannot be gone back to without them (keepMarks).
func (c *VisitCache) dropFront(window, drop int) {
	if drop <= 0 {
		return
	}
	c.window = window
	c.keepMarks(c.first + drop)
	c.K, c.V = c.rel.TrimFront(c.K, drop), c.rel.TrimFront(c.V, drop)
	c.first += drop
	c.last = nil
}

// keepMarks readies the marks for a cache whose keys will start at
// first: a mark whose window first cuts goes, but for the latest mark,
// which keeps a copy of its window. That is the mark a conversation's
// next turn goes back to (the end of its prompt, qwen.Session's endMark):
// a reply longer than the window would otherwise drop it, and the next
// turn read the whole conversation again. On Inkling 2 Mini the copy is
// 1,023 tokens of 40 sliding visits, 160 MiB.
func (c *VisitCache) keepMarks(first int) {
	latest := -1
	for at := range c.marks {
		latest = max(latest, at)
	}
	reach := func(at int) int { return max(0, at-(c.window-1)) }
	for at, m := range c.marks {
		if reach(at) >= first || m.kept() {
			continue
		}
		if at != latest || reach(at) < c.first || c.K == nil {
			delete(c.marks, at)
			continue
		}
		lo, b := reach(at), c.rel.(engine.Backend)
		m.k = c.rel.TrimFront(b.Slice(c.K, 2, 0, at-c.first), lo-c.first)
		m.v = c.rel.TrimFront(b.Slice(c.V, 2, 0, at-c.first), lo-c.first)
		if hk, ok := b.(engine.HostKeeper); ok && hostMarks {
			if m.hk, m.hv = hk.ToHost(m.k), hk.ToHost(m.v); m.hk != nil && m.hv != nil {
				if fr, ok := b.(engine.Freer); ok {
					fr.Free(m.k, m.v)
				}
				m.k, m.v = nil, nil
			} else {
				m.hk, m.hv = nil, nil
			}
		}
		c.marks[at] = m
	}
}

// lazyMarks is MEMDOORLLM_INKLING_LAZY_MARKS=1: a conversation whose reply
// ends under a sliding layer's window is pooled without a copy of the
// window at its latest mark (keepMarksPooled).
func lazyMarks() bool { return envvar.Getenv("MEMDOORLLM_INKLING_LAZY_MARKS") == "1" }

// keepMarksPooled readies the marks of a sliding visit for its row of a
// pool, a ring of the window. The ring passes a mark's window once the
// conversation is longer than the window, so the latest mark keeps a copy
// of it and the others go (keepMarks): 40 conversations of 139 tokens,
// 0.28 s of copies to host memory before their first step (finding 244).
// A conversation that stays under the window to the end of its reply
// (upTo, the prompt and the most tokens the reply may have) needs none:
// the ring holds every key, the row comes back with them (giveBack), and
// its marks stay cuts of them.
func (c *VisitCache) keepMarksPooled() {
	if lazyMarks() && c.first == 0 && c.upTo > 0 && c.upTo < c.window-1 {
		return
	}
	c.keepMarks(c.steps)
}

// MarkKeepsNothing reports whether a mark of the cache needs no copy of
// its keys (qwen.NothingKeptMarker): a full-attention visit, whose keys
// stay, or a sliding one whose conversation ends under the window, as
// keepMarksPooled leaves it.
func (c *VisitCache) MarkKeepsNothing() bool {
	return c.slides == 0 || (lazyMarks() && c.first == 0 && c.upTo > 0 && c.upTo < c.slides-1)
}

// DropSpan lets go of the last forward's span: the cache is then cut back
// only to its marks (qwen's late begin).
func (c *VisitCache) DropSpan() { c.last = nil }

// KeepSpans tells the cache whether a forward of several tokens is kept
// whole, or only its length (qwen.SpanKeeper).
func (c *VisitCache) KeepSpans(on bool) { c.noSpan = !on }

// begin opens a forward of n tokens: one of several is kept whole, to be
// cut back into.
func (c *VisitCache) begin(n int) {
	c.last = nil
	if n > 1 {
		c.last = &visitSpan{n: n, light: c.noSpan}
	}
}

// slide records a convolution's input for this forward and keeps its tail
// for the next: the last kernel-1 rows.
func (c *VisitCache) slide(b engine.Backend, slot int, window engine.Tensor, kernel int) {
	if c.last != nil && !c.last.light {
		c.last.windows[slot], c.last.tail = window, kernel-1
	}
	n := window.Shape()[1]
	c.Conv[slot] = c.kept(b, b.Slice(window, 1, n-(kernel-1), n))
}

// slideInput is slide of the window of x32 [1, L, C] float32 after tail
// (zeros when nil), its first own tokens: the window is joined only when
// this forward is kept whole or own is shorter than the tail; else the
// tail kept is x32's own last kernel-1 rows, and the join is never
// computed.
func (c *VisitCache) slideInput(b engine.Backend, slot int, x32, tail engine.Tensor, own, kernel int) {
	if (c.last != nil && !c.last.light) || own < kernel-1 {
		if tail == nil {
			tail = zeros(b, 1, kernel-1, x32.Shape()[2])
		}
		c.slide(b, slot, b.Slice(b.Concat(tail, x32, 1), 1, 0, kernel-1+own), kernel)
		return
	}
	c.Conv[slot] = c.kept(b, b.Slice(x32, 1, own-(kernel-1), own))
}

// kept is a tail [1, kernel-1, channels] as the cache keeps it.
func (c *VisitCache) kept(b engine.Backend, tail engine.Tensor) engine.Tensor {
	if c.rel == nil {
		return tail
	}
	ch := tail.Shape()[2]
	return b.Concat(zeros(b, 1, ch, 1), b.Transpose(tail, 0, 2, 1), 2)
}

// zeros is f32 zeros of shape: a node of the graph where the backend makes
// them so (engine.NodeZeroer), else a leaf.
func zeros(b engine.Backend, shape ...int) engine.Tensor {
	if c, ok := b.(*ctx); ok {
		b = c.Backend
	}
	if z, ok := b.(engine.NodeZeroer); ok {
		if t := z.ZerosNode(shape...); t != nil {
			return t
		}
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	return b.FromFloats(make([]float32, n), shape...)
}

// tail is slot's tail as [1, kernel-1, channels], nil at the start.
func (c *VisitCache) tail(b engine.Backend, slot int) engine.Tensor {
	t := c.Conv[slot]
	if t == nil || c.rel == nil {
		return t
	}
	return b.Transpose(b.Slice(t, 2, 1, t.Shape()[2]), 0, 2, 1)
}

// Carry is the state a recorded decode step reads and replaces: the tails
// of the convolutions (qwen's replayCache; a slot a layer does not use is
// nil and left out). The keys and values are
// written in place and are no part of it.
func (c *VisitCache) Carry() []engine.Tensor {
	if c.parked == nil || !readOnCells() {
		c.own() // qwen.Release takes a batch's rows back this way
	} // parked, its tails are its own and its cells stay where they are
	ts := []engine.Tensor{}
	for _, t := range c.Conv {
		if t != nil {
			ts = append(ts, t)
		}
	}
	return ts
}

func (c *VisitCache) SetCarry(ts []engine.Tensor) {
	for i, t := range c.Conv {
		if t != nil && len(ts) > 0 {
			c.Conv[i], ts = ts[0], ts[1:]
		}
	}
}

// Settle sets the cache at n tokens after a recorded step's runs: the
// tails were advanced in place, the keys and values are viewed at n
// positions (the backend counts the ones a trim dropped).
func (c *VisitCache) Settle(rp engine.StepReplayer, n int) {
	if c.rel != nil && c.K != nil {
		c.K, c.V = rp.CacheView(c.K, n), rp.CacheView(c.V, n)
	}
	c.steps, c.last = n, nil
}

// own takes the cache back from the batch it is lent to, and with it every
// other row of that batch (rowBatch.release); on fixed rows, its row
// alone (rowBatch.takeRow).
func (c *VisitCache) own() {
	if c.parked != nil {
		c.parked.batch.unparkRow(c.parked.row)
	}
	if c.lent != nil {
		c.lent.batch.takeRow(c.lent.row, false)
	}
}

// WillReach keeps the most tokens the conversation holds by the end of
// its reply (qwen.LengthHinter).
func (c *VisitCache) WillReach(tokens int) { c.upTo = tokens }

// Lent reports whether the cache is a row of a batch (qwen.Relend).
func (c *VisitCache) Lent() bool { return c.lent != nil }

// CanJoin: sib is a row of a batch on fixed rows, of rows rows, whose row
// j holds no conversation, and the cache fits the visit's pool: its keys,
// the window's on a sliding visit, leave a slot for the next token
// (qwen.RowJoiner).
func (c *VisitCache) CanJoin(b engine.Backend, sib qwen.LayerCache, j, rows int) bool {
	s, ok := sib.(*VisitCache)
	if !ok || s.lent == nil {
		return false
	}
	return c.canJoin(b, s.lent.batch, s.lent.visit, j, rows)
}

// canJoin is CanJoin for visit visit of the batch rb.
func (c *VisitCache) canJoin(b engine.Backend, rb *rowBatch, visit, j, rows int) bool {
	if c.parked != nil && readOnCells() {
		// Parked at this row: it goes on where its cells are.
		l := c.parked
		if l.batch != rb || l.visit != visit || rb.gone || len(rb.rows) != rows {
			return false
		}
		if l.row != j && !rb.swapParked(l.row, j) {
			return false // the slot's row decodes another conversation
		}
		return rb.rows[j] == nil || rb.parked[j] == nil
	}
	if c.lent != nil || c.rel == nil || c.K == nil || c.V == nil {
		return false
	}
	if rb.gone || !rb.fixed || len(rb.rows) != rows || rb.rows[j] != nil {
		return false
	}
	if _, ok := b.(engine.RowWriter); !ok {
		return false
	}
	vr := rb.visits[visit]
	c.atLength(b)
	held := c.K.Shape()[2]
	if held != c.steps-c.first {
		return false
	}
	for slot := range c.Conv {
		if (c.Conv[slot] == nil) != (vr.conv[slot] == nil) {
			return false
		}
	}
	if vr.cells != nil {
		need := max(held, c.upTo) + 1
		if vr.window > 0 {
			need = min(need, vr.window)
		}
		if len(vr.cells.rows[j]) == 0 && !rb.blocksFor(vr.cells, j, need) {
			return false // the store has no blocks for the reply
		}
	}
	if vr.window > 0 {
		held = min(held, vr.window-1)
		if vr.room < vr.window && (c.upTo <= 0 || c.upTo >= vr.room) {
			return false // a ring short of the window fills before the reply ends
		}
	} else if c.upTo >= vr.room {
		return false // the ring would fill before the reply ends
	}
	return held < vr.room
}

// Join writes the cache into row j of sib's batch, its keys and values
// ending at the batch's next slot and its convolution windows at row j,
// and lends it there: the batch's pools and its recorded step stay
// (qwen.RowJoiner). A sliding visit keeps only its window, as poolRows.
func (c *VisitCache) Join(b engine.Backend, sib qwen.LayerCache, j int) {
	l := sib.(*VisitCache).lent
	c.join(b, l.batch, l.visit, j)
}

// join is Join into visit visit of the batch rb.
func (c *VisitCache) join(b engine.Backend, rb *rowBatch, visit, j int) {
	if c.parked != nil {
		rb.resume(b, c, visit, j)
		return
	}
	vr := rb.visits[visit]
	s := vr.at + rb.t
	if vr.window > 0 {
		c.window = vr.window
		c.keepMarksPooled()
		c.dropFront(vr.window, c.K.Shape()[2]-(vr.window-1))
	}
	held := c.K.Shape()[2]
	if vr.cells != nil {
		writeRuns(rb.c, vr, c.K, c.V, vr.cells.hold(j, held))
	} else {
		rb.c.rows.RelPoolSetRow(vr.kp, vr.vp, c.K, c.V, j, s)
	}
	vr.starts[j] = s - held
	w := b.(engine.RowWriter)
	for slot, win := range vr.conv {
		if win != nil {
			w.WriteRow(win, j, c.Conv[slot])
		}
	}
	homes := []engine.Tensor{c.K, c.V}
	c.K, c.V, c.Conv, c.last = nil, nil, [convSlots]engine.Tensor{}, nil
	c.lent = &rowLent{batch: rb, row: j, visit: visit}
	if rb.rows[j] == nil {
		rb.rows[j] = make([]qwen.LayerCache, len(rb.visits))
	}
	rb.rows[j][visit] = c
	rb.base[j] = c.steps - rb.t
	if fr, ok := b.(engine.Freer); ok {
		fr.Free(homes...) // written into the pool now
	}
}

// cacheStarter is a backend that makes a prompt's first chunk of keys and
// values caches its attention reads in place.
type cacheStarter interface {
	StartCache(k, v engine.Tensor) (engine.Tensor, engine.Tensor)
}

// firstChunkCache (MEMDOORLLM_INKLING_FIRST_CHUNK=0 off) is whether a
// prompt's first chunk goes through the attention that reads caches in
// place, as its later chunks do.
var firstChunkCache = envvar.Getenv("MEMDOORLLM_INKLING_FIRST_CHUNK") != "0"
