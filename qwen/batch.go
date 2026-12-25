package qwen

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/guregodevo/memdoorllm/engine"
)

// BatchStepper computes one decode step for B sessions: session j reads
// toks[j] at offsets[j] on its caches[j]. It returns B rows of vocab
// logits (qwen35.BatchDecoder).
type BatchStepper interface {
	Step(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache) []float32
}

// Gen is one session's reply in progress, decoded a token at a time together
// with other sessions' by StepBatch. Begin makes one; Finish records it.
// The tokens it commits are the ones Generate commits, without speculation
// and without replay: StepBatch reads every token through the model.
type Gen struct {
	S      *Session
	p      SampleParams
	rng    *rand.Rand
	newIDs []int32
	nGen   int
	gen    []int32
	tok    int32 // the token sampled and not yet committed
	valid  int   // tokens the caches hold
	done   bool
	// late: tok is the prompt's last token, read by the first step, whose
	// logits give the reply's first token (BeginLate).
	late bool
	// stop is the stop token the reply ended on, and fed whether a step
	// launched ahead read it (or the reply's last token) into the caches
	// after the reply ended (engine.GPUPipe): Finish then counts it.
	stop    int32
	stopped bool
	fed     bool
	// rowsDiffer, rowsDifferAt: the first token of the reply drawn by a
	// step launched ahead whose rows were not the ones the step would have
	// had without launching ahead (a reply beside it had ended, or the
	// replies changed): from there the reply may round otherwise than the
	// host's, as vLLM's does (engine.GPUPipe).
	rowsDiffer   bool
	rowsDifferAt int
}

// LaunchedRowsDifferAt is the index of the reply's first token drawn by a
// step launched ahead over other rows than without launching ahead, and
// whether there was one.
func (g *Gen) LaunchedRowsDifferAt() (int, bool) { return g.rowsDifferAt, g.rowsDiffer }

// rowsDifferNow marks the replies still decoding as drawing their next
// token in a step whose rows differ from the host's (LaunchedRowsDifferAt).
func rowsDifferNow(gens []*Gen) {
	for _, g := range gens {
		if !g.done && !g.rowsDiffer {
			g.rowsDiffer, g.rowsDifferAt = true, len(g.gen)
		}
	}
}

// Begin prefills newIDs into the session, as Generate does, and samples the
// reply's first token. It returns nil when newIDs is empty or Cancel fired
// during the prefill.
func (s *Session) Begin(b engine.Backend, newIDs []int32, nGen int, p SampleParams) *Gen {
	if len(newIDs) == 0 {
		return nil
	}
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, len(newIDs)+nGen)
	}
	floats, ok := s.prefill(b, newIDs, p.Cancel, true) // the prompt-end mark, as Generate
	if !ok {
		return nil
	}
	s.told(p)
	s.hintLength(len(newIDs) + nGen)
	g := &Gen{S: s, p: p, rng: rand.New(rand.NewSource(int64(p.Seed))), newIDs: newIDs, nGen: nGen, valid: len(newIDs)}
	g.first(floats)
	return g
}

// BeginLate is Begin with the prompt's last token left to the first
// batched step: the prefill reads all but the last token and marks the
// state there, where Begin marks it too, and the step that reads the last
// token with the other replies' gives the reply's first token. Begin reads
// that token in a forward of its own, every weight read for one token. A
// prompt the caches hold all but its last token of, or a reply of no
// token, begins as Begin does.
func (s *Session) BeginLate(b engine.Backend, newIDs []int32, nGen int, p SampleParams) *Gen {
	n := len(newIDs)
	if n < 3 || nGen < 1 || (lcp(s.IDs, newIDs) > n-2 && cachedLen(s.Caches) > n-2) {
		return s.Begin(b, newIDs, nGen, p)
	}
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, n+nGen)
	}
	// The pass is not cut back into: its span is dropped below. The
	// caches are told to keep none of it but its length.
	s.spanless = lightSpans
	keepSpans(s.Caches, !s.spanless)
	_, ok := s.prefill(b, newIDs[:n-1], p.Cancel, false)
	s.spanless = false
	keepSpans(s.Caches, true)
	if !ok {
		return nil
	}
	s.told(p)
	s.hintLength(n + nGen)
	if !canTruncate(s.Caches, 1) || (n-1 >= markMinTokens && marksKeepNothing(s.Caches)) {
		s.mark(b, n-1, true) // the end of the prompt but its last token, as Begin's prefill marks
	}
	dropSpans(s.Caches)
	return &Gen{S: s, p: p, rng: rand.New(rand.NewSource(int64(p.Seed))), newIDs: newIDs, nGen: nGen,
		valid: n - 1, tok: newIDs[n-1], late: true}
}

// Tokens is what the conversation holds once its caches are whole: the
// prompt and the reply so far, the last of them read by the next step.
func (g *Gen) Tokens() []int32 {
	return append(append(make([]int32, 0, len(g.newIDs)+len(g.gen)), g.newIDs...), g.gen...)
}

// Size is len(Tokens()).
func (g *Gen) Size() int { return len(g.newIDs) + len(g.gen) }

// Reread reads g's tokens again into its session, whose caches were dropped
// between two steps, as BeginLate reads a prompt: all but the last, which
// the next step reads. The reply goes on where it was, its sampler, its
// grammar and what it has told its client as they were. False, the reply
// ended, when Cancel fired meanwhile.
func (g *Gen) Reread(b engine.Backend) bool {
	ids, s := g.Tokens(), g.S
	n := len(ids)
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, len(g.newIDs)+g.nGen)
	}
	s.spanless = lightSpans
	keepSpans(s.Caches, !s.spanless)
	_, ok := s.prefill(b, ids[:n-1], g.p.Cancel, false)
	s.spanless = false
	keepSpans(s.Caches, true)
	if !ok {
		g.done = true
		return false
	}
	s.hintLength(len(g.newIDs) + g.nGen)
	dropSpans(s.Caches)
	g.valid, g.tok = n-1, ids[n-1]
	return true
}

// End ends a reply between two steps, its last token given.
func (g *Gen) End() { g.done = true }

// EndIfCancelled ends a reply no step decodes when Cancel fired.
func (g *Gen) EndIfCancelled() bool {
	if g.p.Cancel != nil && g.p.Cancel() {
		g.done = true
	}
	return g.done
}

// NothingKeptMarker is a cache that says whether a mark made now keeps
// nothing but what the cache holds anyway (inkling2.VisitCache: no copy of
// a sliding window's keys, the conversation ending under the window).
type NothingKeptMarker interface{ MarkKeepsNothing() bool }

// marksKeepNothing reports whether every cache marks without a copy. A
// prompt read in one pass can be cut back inside the pass, so it got no
// mark at its end; the pass is dropped once the reply begins, and the
// second turn read the first prompt again (finding 272). The mark is made
// where it is free. Made for every prompt it kept each long prompt's
// window, 160 MiB, and a burst of 40 lost 7% (finding 273).
func marksKeepNothing(caches []LayerCache) bool {
	for _, c := range caches {
		if m, ok := c.(NothingKeptMarker); !ok || !m.MarkKeepsNothing() {
			return false
		}
	}
	return len(caches) > 0
}

// SpanKeeper is a cache that keeps its last forward whole only when told
// to (inkling2.VisitCache): told not to, it keeps the forward's length
// and answers CanTruncate as before. A late begin never cuts back into its
// pass. A read of 1,139 tokens of Inkling 2 Mini held each short
// convolution's whole input and the keys and values before the trim until
// the span was dropped, after the read's results had been given memory:
// 1,391 of the 1,610 MiB the batch held (finding 280).
type SpanKeeper interface{ KeepSpans(on bool) }

// lightSpans is off with MEMDOORLLM_LIGHT_SPANS=0: a late begin's prefill
// then keeps its pass whole until the reply begins, as before.
var lightSpans = envvar.Getenv("MEMDOORLLM_LIGHT_SPANS") != "0"

// SetLightSpans sets lightSpans and returns the value it replaces.
func SetLightSpans(on bool) bool {
	old := lightSpans
	lightSpans = on
	return old
}

func keepSpans(caches []LayerCache, on bool) {
	for _, c := range caches {
		if k, ok := c.(SpanKeeper); ok {
			k.KeepSpans(on)
		}
	}
}

// spanDropper is a cache that keeps its last forward whole, to be cut
// back inside it (inkling2.VisitCache: each convolution's input).
type spanDropper interface{ DropSpan() }

// dropSpans lets go of what the prefill's forward kept whole: the step that
// follows a late begin reads one token and drops it anyway, and until then
// a burst holds one a prompt. Inkling 2 Mini kept 1,883 MiB for a prompt of
// 1,539 tokens against 438 of caches, and 8 such prompts failed every reply
// for want of room for the pools (RTX 5090). A cache that could be cut
// back inside the prompt only through it can be cut back to its marks.
func dropSpans(caches []LayerCache) {
	for _, c := range caches {
		if d, ok := c.(spanDropper); ok {
			d.DropSpan()
		}
	}
}

// sharedWith is the tokens of the session's caches a prefill of newIDs
// keeps, as prefill finds them: the prefix newIDs shares with them, or the
// mark below it where they cannot be cut back there. 0 where prefill would
// read newIDs whole, start a new mark where the prompts part, or have
// nothing left to read.
func (s *Session) sharedWith(newIDs []int32) int {
	held := cachedLen(s.Caches)
	P := min(lcp(s.IDs, newIDs), len(newIDs)-1, held)
	if P < held && !canTruncate(s.Caches, P) {
		at := P
		P = s.markBelow(P)
		if P < markMinTokens || !canTruncate(s.Caches, P) {
			return 0
		}
		if g := markGapTokens(); at >= markMinTokens && (g <= 0 || at-P >= g) {
			return 0 // prefill marks where the prompts parted
		}
	}
	return P
}

// RowsPrefiller reads the prompts of several conversations in one forward,
// each after the tokens its caches hold, each conversation's caches keeping
// its own (inkling2.Model.PrefillRows). False, nothing read, where it
// cannot.
type RowsPrefiller interface {
	PrefillRows(b engine.Backend, caches [][]LayerCache, prompts [][]int32) bool
}

// InPlaceReader is a RowsPrefiller that reads a conversation's next tokens
// where its keys and values are kept, a batch's store, with no copy of
// them out or back (inkling2.Model, a row parked in a batch's cells).
type InPlaceReader interface {
	ReadsInPlace(caches []LayerCache) bool
}

// BeginLateRows is BeginLate for several sessions, each holding no
// conversation or the one its prompt goes on with (its caches a prefix of
// the prompt): what each has left to read but the last token is read in one
// forward (RowsPrefiller), and each reply's first token is the next step's.
// vLLM reads waiting prompts together the same way, up to a budget of
// tokens a step. Nil, nothing read, when it cannot: fewer than two
// sessions, a session whose caches hold tokens the prompt does not begin
// with or marks where the next prompt parts, a prompt BeginLate would read
// whole, a prefiller that cannot.
func BeginLateRows(b engine.Backend, pf RowsPrefiller, ss []*Session, prompts [][]int32, nGen []int, ps []SampleParams) []*Gen {
	if len(ss) == 1 {
		// One conversation is read this way only where it is read in
		// place, with no copy of its keys and values (InPlaceReader).
		if ip, ok := pf.(InPlaceReader); !ok || !ip.ReadsInPlace(ss[0].Caches) {
			return nil
		}
	}
	if len(ss) < 1 {
		return nil
	}
	most := 0
	held := make([]int, len(ss)) // tokens each session's caches hold of its prompt
	for j, s := range ss {
		if len(prompts[j]) < 3 || nGen[j] < 1 || s.parked || s.MarkAt >= markMinTokens {
			return nil
		}
		if s.Caches != nil || len(s.IDs) > 0 {
			// A conversation that goes on: its caches are cut back to what
			// the prompt shares with them, as prefill cuts them, where that
			// needs no new mark; at least one token before the prompt's
			// last is left to read.
			if held[j] = s.sharedWith(prompts[j][:len(prompts[j])-1]); held[j] <= 0 {
				return nil
			}
		}
		most = max(most, len(prompts[j])+nGen[j])
	}
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, most)
	}
	heads := make([][]int32, len(ss))
	caches := make([][]LayerCache, len(ss))
	var old []engine.Tensor
	for j, s := range ss {
		heads[j] = prompts[j][held[j] : len(prompts[j])-1]
		if held[j] > 0 {
			old = append(old, cacheTensors(s.Caches)...)
			if held[j] < cachedLen(s.Caches) {
				for _, c := range s.Caches {
					c.Truncate(b, held[j])
				}
				s.returned(held[j])
				// Each conversation's cut in a graph of its own: the cuts
				// of 6 left in the forward's graph ran its allocator out
				// of free blocks (Inkling 2 Mini, RTX 5090).
				b.Eval(cacheTensors(s.Caches)...)
			}
			caches[j] = s.Caches
			continue
		}
		if s.InPlace() {
			s.Reset(b) // the conversation before gives its tokens' room first
		}
		caches[j] = make([]LayerCache, s.NLayers)
		for l := range caches[j] {
			caches[j][l] = s.newCache(l)
		}
	}
	if !pf.PrefillRows(b, caches, heads) {
		for j := range ss {
			if held[j] == 0 {
				leaveAll(caches[j])
			}
		}
		return nil
	}
	sw, _ := b.(engine.Sweeper)
	gens := make([]*Gen, len(ss))
	var kept []engine.Tensor
	for j, s := range ss {
		n := len(prompts[j])
		s.Caches, s.Reused, s.MarkAt = caches[j], held[j], 0
		if sw != nil {
			pinCaches(sw, s.Caches)
			kept = append(kept, cacheTensors(s.Caches)...)
		}
		s.told(ps[j])
		s.hintLength(n + nGen[j])
		if !canTruncate(s.Caches, 1) {
			s.mark(b, n-1, true) // the end of the prompt but its last token, as BeginLate marks
		}
		if held[j] > 0 {
			dropSpans(s.Caches)
		}
		gens[j] = &Gen{S: s, p: ps[j], rng: rand.New(rand.NewSource(int64(ps[j].Seed))), newIDs: prompts[j], nGen: nGen[j],
			valid: n - 1, tok: prompts[j][n-1], late: true}
	}
	if sw != nil && len(old) > 0 {
		unpinGone(sw, old, kept)
	}
	if sw != nil {
		sw.Sweep()
	}
	return gens
}

// first samples the reply's first token from the prompt's last logits.
func (g *Gen) first(floats []float32) {
	g.tok = g.firstToken(floats)
	g.commit()
}

// firstToken is the reply's first token sampled from floats.
func (g *Gen) firstToken(floats []float32) int32 {
	tok := sampleToken(floats, g.p, g.rng, nil)
	if g.p.Stop[tok] && g.nGen > 0 {
		// As in Generate: a reply never ends before its first token.
		for id := range g.p.Stop {
			if int(id) >= 0 && int(id) < len(floats) {
				floats[id] = float32(math.Inf(-1))
			}
		}
		tok = sampleToken(floats, g.p, g.rng, nil)
	}
	return tok
}

// commit takes the sampled token into the reply, or ends the reply on a stop
// token, the token budget or Cancel: Generate's loop head.
func (g *Gen) commit() {
	if g.p.Stop[g.tok] {
		g.done, g.stop, g.stopped = true, g.tok, true
		return
	}
	g.gen = append(g.gen, g.tok)
	if g.p.Grammar != nil {
		g.p.Grammar.Advance(g.tok)
	}
	if g.p.OnToken != nil {
		g.p.OnToken(g.tok)
	}
	if len(g.gen) >= g.nGen || (g.p.Cancel != nil && g.p.Cancel()) {
		g.done = true
	}
}

// Done reports whether the reply has ended.
func (g *Gen) Done() bool { return g.done }

// Len is how many tokens the reply has so far.
func (g *Gen) Len() int { return len(g.gen) }

// Finish records the prompt and the reply as the session's tokens, for the
// next prompt's prefix reuse, and returns the reply.
func (g *Gen) Finish() []int32 {
	g.S.IDs = append(append([]int32(nil), g.newIDs...), g.gen...)
	if g.fed && g.stopped {
		// A step launched ahead read the stop token into the caches: the
		// session's tokens are what they hold.
		g.S.IDs = append(g.S.IDs, g.stop)
	}
	return g.gen
}

// CacheTensors is the tensors the conversations' caches hold now.
func CacheTensors(caches [][]LayerCache) []engine.Tensor {
	var ts []engine.Tensor
	for _, cs := range caches {
		ts = append(ts, cacheTensors(cs)...)
	}
	return ts
}

// ReadFreed reads a step's logits to the host with the cache tensors the
// step replaced freed first, prev being CacheTensors before it: on a
// backend that writes a step's keys and values into a cache's buffer in
// place only when nothing else holds the buffer (engine.KVAppender: MLX),
// as one conversation's read does (Session.readBlock). Read first, the
// buffers the step replaced were still held when it ran, and every layer's
// keys and values were copied whole each step: one conversation of ~1,500
// tokens decoded at 85 tok/s where it decodes at 127 alone (Qwen3-0.6B, an
// M4, performance.md finding 457). Elsewhere it is b.Floats.
func ReadFreed(b engine.Backend, logits engine.Tensor, prev []engine.Tensor, caches [][]LayerCache) []float32 {
	sw, sweeps := b.(engine.Sweeper)
	if _, appends := b.(engine.KVAppender); !sweeps || !appends {
		return b.Floats(logits)
	}
	kept := CacheTensors(caches)
	sw.Pin(logits)
	sw.Pin(kept...)
	unpinGone(sw, prev, kept)
	sw.Sweep()
	floats := b.Floats(logits)
	sw.Unpin(logits)
	return floats
}

// StepBatch reads the last committed token of every Gen not done in one
// step, then samples and commits each one's next token. The order of gens
// is the batch's row order: a stable order lets the model keep the batch's
// stacked state between steps.
func StepBatch(b engine.Backend, st BatchStepper, gens []*Gen) {
	if engine.GPUPipe && stepPiped(b, st, gens) {
		return
	}
	var live []*Gen
	for _, g := range gens {
		if !g.done {
			live = append(live, g)
		}
	}
	if len(live) == 0 {
		return
	}
	ids := make([]int32, len(live))
	offsets := make([]int, len(live))
	caches := make([][]LayerCache, len(live))
	var prev []engine.Tensor
	for j, g := range live {
		ids[j], offsets[j], caches[j] = g.tok, g.valid, g.S.Caches
		prev = append(prev, cacheTensors(g.S.Caches)...)
	}
	var all, vals []float32
	var cands []int32
	n := 0
	if ss, ok := st.(SampleStepper); ok && engine.GPUSample {
		if k := candidatesFor(live); k > 0 && sampleWindowFits(live) {
			set, ring := sampleRows(live)
			if toks, ok := ss.StepSampled(b, ids, offsets, caches, k, set, ring); ok {
				if sw, ok := b.(engine.Sweeper); ok {
					repin(sw, live, prev)
				}
				for j, g := range live {
					g.valid++
					g.tok = toks[j]
					g.commit()
				}
				return
			}
		}
	}
	if cs, ok := st.(CandidateStepper); ok {
		if k := candidatesFor(live); k > 0 {
			cands, vals, n, ok = cs.StepCandidates(b, ids, offsets, caches, k)
			if !ok {
				cands = nil
			}
		}
	}
	if cands == nil {
		all = st.Step(b, ids, offsets, caches)
	}
	if sw, ok := b.(engine.Sweeper); ok {
		repin(sw, live, prev)
	}
	if cands != nil {
		for j, g := range live {
			g.valid++ // seen: no logits hook (candidatesFor)
			g.tok = sampleCandidates(cands[j*n:(j+1)*n], vals[j*n:(j+1)*n], g.p, g.gen)
			g.commit()
		}
		return
	}
	width := len(all) / len(live)
	takeRows(live, func(j int) []float32 { return all[j*width : (j+1)*width] })
}

// SampleStepper is a BatchStepper whose replayed steps can draw each row's
// token on the device (qwen35.BatchDecoder with MEMDOORLLM_GGML_GPU_SAMPLE): at
// least k candidates a row, else ok false and nothing run.
type SampleStepper interface {
	StepSampled(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, k int, set, ring []int32) ([]int32, bool)
}

// sampleWindowFits is whether every reply's penalty window fits the ring a
// device draw keeps.
func sampleWindowFits(gens []*Gen) bool {
	for _, g := range gens {
		if g.p.RepeatPenalty > 1 && g.p.RepeatLastN > engine.SampleWindow {
			return false
		}
	}
	return true
}

// sampleRows is the replies' settings and last tokens as a device draw
// reads them (engine.SampleStep): the draw at each reply's position from
// its seed, the same as sampleCandidates on the host.
func sampleRows(gens []*Gen) (set, ring []int32) {
	W := engine.SampleWindow
	set, ring = make([]int32, 8*len(gens)), make([]int32, W*len(gens))
	for j, g := range gens {
		p, n := g.p, len(g.gen)
		pen := p.RepeatPenalty
		if pen <= 1 {
			pen = 1
		}
		copy(set[8*j:], []int32{int32(uint32(p.Seed)), int32(uint32(p.Seed >> 32)), int32(n), int32(p.TopK), int32(p.RepeatLastN),
			int32(math.Float32bits(p.Temp)), int32(math.Float32bits(p.TopP)), int32(math.Float32bits(pen))})
		for pos := max(0, n-W); pos < n; pos++ {
			ring[W*j+pos%W] = g.gen[pos]
		}
	}
	return set, ring
}

// CandidateStepper is a BatchStepper whose replayed steps can read each
// row's n most likely tokens and their logits instead of every logit
// (qwen35.BatchDecoder with MEMDOORLLM_GGML_TOPK): at least k a row, else ok
// false and nothing run.
type CandidateStepper interface {
	StepCandidates(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, k int) (ids []int32, vals []float32, n int, ok bool)
}

// candidatesFor is how many of each row's most likely tokens draw the
// token every logit draws: its top-k, plus the repetition penalty's window
// when it has one (a penalty lowers a logit, so a token past the top-k by
// more than the tokens penalized cannot reach it). A top-k at a
// temperature, no grammar, a bounded penalty window, no logits hook, no
// forced token, not the reply's first token (BeginLate). 0 otherwise: the
// step reads every logit.
func candidatesFor(gens []*Gen) int {
	k := 0
	for _, g := range gens {
		p := g.p
		if g.late || g.S.OnLogits != nil || len(g.gen) < len(g.S.Force) || p.Grammar != nil ||
			(p.Temp > 0 && p.TopK <= 0) || (p.RepeatPenalty > 1 && p.RepeatLastN <= 0) {
			return 0
		}
		n := p.TopK
		if p.Temp <= 0 {
			// Greedy: the top candidate, which the device draws at a
			// temperature of zero, and sampleCandidates takes. Every logit
			// read to the host was a megabyte a step of Qwen4's 248,320,
			// and no step was launched ahead (engine.GPUPipe).
			n = 1
		}
		if p.RepeatPenalty > 1 {
			n += p.RepeatLastN
		}
		k = max(k, n)
	}
	return k
}

// Release takes back the rows sessions lent to the batch they decoded in
// last (recurrent states' stacks, key/value pools), all of them before any
// pin changes. Call it on every member of that
// batch when the batch changes (a reply ends, or a session is used alone):
// the members share one stacked tensor, and pins are flags, so a member
// that took its row back alone would unpin the stack under the others.
func Release(b engine.Backend, sessions []*Session) {
	if sw, ok := b.(engine.Sweeper); ok && engine.MoveRows {
		releaseByLayers(sw, sessions)
		return
	}
	var prev []engine.Tensor
	for _, s := range sessions {
		prev = append(prev, cacheTensors(s.Caches)...)
	}
	for _, s := range sessions {
		for _, c := range s.Caches {
			if kv, ok := c.(*KVCache); ok {
				kv.Own() // a key/value pool row
			} else if rc, ok := c.(replayCache); ok {
				rc.Carry() // a recurrent state's row of the stack
			}
		}
	}
	if sw, ok := b.(engine.Sweeper); ok {
		var kept []engine.Tensor
		for _, s := range sessions {
			pinCaches(sw, s.Caches)
			kept = append(kept, cacheTensors(s.Caches)...)
		}
		unpinGone(sw, prev, kept)
	}
	if f, ok := b.(ownFlusher); ok {
		f.FlushOwned()
	}
}

// ownFlusher is a backend whose Pin can leave the copy of a row taken back
// to the next flush (ggml with MEMDOORLLM_MOVE_ROWS=1): Release flushes once
// after the last row, so all the copies run in one graph.
type ownFlusher interface{ FlushOwned() }

// RowStepper is a BatchStepper that runs with rows held
// (qwen35.BatchDecoder.StepOn): on[j] false keeps conversation j's caches
// as they were.
type RowStepper interface {
	StepOn(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, on []bool) []float32
}

// FirstRowsStepper is a RowStepper that leaves out the last rows when
// they are held (qwen35.BatchDecoder.StepFirst, engine.RowPrefix): it
// returns the logits of the rows it computed, the first ones, and how
// many they are; every row on is among them.
type FirstRowsStepper interface {
	StepFirst(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, on []bool) ([]float32, int)
}

// stepsFirstRows: the stepper leaves out the last rows whatever
// engine.RowPrefix (inkling2.BatchDecoder, whose pools keep every slot).
func stepsFirstRows(st any) bool {
	f, ok := st.(interface{ StepsFirstRows() bool })
	return ok && f.StepsFirstRows()
}

// rowsPiped is MEMDOORLLM_ROWS_PIPED=0 to turn off: with rows that stay in
// place (MEMDOORLLM_FIXED_ROWS), a step whose rows on are the batch's first
// rows is launched ahead (engine.GPUPipe).
var rowsPiped = envvar.Getenv("MEMDOORLLM_ROWS_PIPED") != "0"

// RowsPiped reports MEMDOORLLM_ROWS_PIPED with engine.GPUPipe.
func RowsPiped() bool { return rowsPiped && engine.GPUPipe }

// RowCandidateStepper is a RowStepper whose replayed steps can read each
// row's candidates instead of every logit, with rows held
// (qwen35.BatchDecoder.StepRowsCandidates): ids and vals hold n a row for
// the first rows computed.
type RowCandidateStepper interface {
	StepRowsCandidates(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, on []bool, k int) (ids []int32, vals []float32, n, rows int, ok bool)
}

// CacheKeeper is a RowStepper whose candidate steps (StepRowsCandidates,
// StepRowsProbs) change no cache tensor: they run a recorded step again
// over rows the batch holds, written in place (inkling2.BatchDecoder's
// pools and windows). StepRows then pins and unpins nothing after one.
// Listing every row's cache tensors before the step, pinning them and
// listing them again to compare was 1.1 ms of a 28.9 ms step at 40 rows
// of Inkling 2 Mini, 15,696 tensors (RTX 5090, 2026-12-11).
type CacheKeeper interface {
	KeepsCaches() bool
}

// pinRows pins the sessions' cache tensors after a step, unpins those of
// prev (the list before it) they no longer hold, and sweeps the step's
// temporaries. kept: the step changed no cache tensor (CacheKeeper), and
// only sweeps.
func pinRows(b engine.Backend, sessions []*Session, prev []engine.Tensor, kept bool) {
	sw, ok := b.(engine.Sweeper)
	if !ok {
		return
	}
	if !kept {
		var now []engine.Tensor
		for _, s := range sessions {
			pinCaches(sw, s.Caches)
			now = append(now, cacheTensors(s.Caches)...)
		}
		unpinGone(sw, prev, now)
	}
	sw.Sweep()
}

// RowProbStepper is a RowCandidateStepper whose replayed steps can also
// read each candidate's probability among every token, at the rows'
// 1/temperature invT (inkling2.BatchDecoder with
// MEMDOORLLM_GGML_TOPK_PROBS): row(j) is row j's logits, for a draw its
// candidates do not reach. At least k candidates a row, else ok false and
// nothing run.
type RowProbStepper interface {
	StepRowsProbs(b engine.Backend, toks []int32, offsets []int, caches [][]LayerCache, on []bool, k int, invT []float32, need bool) (ids []int32, vals, probs []float32, n int, row func(j int) []float32, ok bool)
}

// probsFor is how many candidates a row, with their probabilities, draw
// the token every logit draws for every one of gens, and each row's
// 1/temperature: a greedy reply takes the top one, a reply with a top-k
// its candidatesFor, a reply at a temperature with no top-k as many as
// there are (its draw reads the logits when it falls past them). No
// grammar, no logits hook, no forced token, not the reply's first token,
// and a repetition penalty only with a top-k and a window. some reports a
// reply that needs the probabilities; ok false when a reply fits none.
func probsFor(gens []*Gen) (k int, invT []float32, some, ok bool) {
	invT = make([]float32, len(gens))
	for i, g := range gens {
		p := g.p
		invT[i] = 1
		if g.late || g.S.OnLogits != nil || len(g.gen) < len(g.S.Force) || p.Grammar != nil {
			return 0, nil, false, false
		}
		switch {
		case p.Temp <= 0:
			if p.RepeatPenalty > 1 {
				return 0, nil, false, false
			}
			k = max(k, 1)
		case p.TopK > 0:
			if p.RepeatPenalty > 1 && p.RepeatLastN <= 0 {
				return 0, nil, false, false
			}
			n := p.TopK
			if p.RepeatPenalty > 1 {
				n += p.RepeatLastN
			}
			k = max(k, n)
		default:
			if p.RepeatPenalty > 1 {
				return 0, nil, false, false
			}
			k, some = max(k, 1), true
			invT[i] = 1 / p.Temp
		}
	}
	return k, invT, some, len(gens) > 0
}

// drawCandidates is the token of a reply probsFor let in, from its row's
// candidates.
func (g *Gen) drawCandidates(ids []int32, vals, probs []float32, full func() []float32) int32 {
	switch p := g.p; {
	case p.Temp <= 0:
		return topCandidate(ids, vals)
	case p.TopK > 0:
		return sampleCandidates(ids, vals, p, g.gen)
	default:
		return sampleCandidateProbs(ids, vals, probs, p, g.rng, full)
	}
}

// LengthHinter is a layer cache told the most tokens its conversation
// holds by the end of the reply being begun: the prompt and its token
// budget. A pool of rows that must not be made again sizes itself by it.
type LengthHinter interface{ WillReach(tokens int) }

// hintLength tells every cache of s that hears it the length it reaches.
func (s *Session) hintLength(tokens int) {
	for _, c := range s.Caches {
		if h, ok := c.(LengthHinter); ok {
			h.WillReach(tokens)
		}
	}
}

// RowJoiner is a layer cache that joins a batch's stack at its row in
// place: sib is the same layer's cache of a conversation in the stack,
// rows the stack's rows.
type RowJoiner interface {
	CanJoin(b engine.Backend, sib LayerCache, j, rows int) bool
	Join(b engine.Backend, sib LayerCache, j int)
}

// StepRows is StepBatch on fixed rows: every session decodes as its row,
// in sessions' order, whether it has a reply or not. gens[i] is session
// i's reply, nil when it has none; a session without one, or whose reply
// is done, is held: computed with the others, its caches kept as they
// were. The rows never change, so the stacks and the recorded step stay
// while replies come and go (Reclaim, Relend).
func StepRows(b engine.Backend, st RowStepper, sessions []*Session, gens []*Gen) {
	n := len(sessions)
	ids := make([]int32, n)
	offsets := make([]int, n)
	caches := make([][]LayerCache, n)
	on := make([]bool, n)
	any := false
	// keeps: a candidate step of st changes no cache tensor (CacheKeeper),
	// so the tensors before it are listed only for a step computed in full.
	keeps := false
	if ck, ok := st.(CacheKeeper); ok {
		keeps = ck.KeepsCaches()
	}
	var prev []engine.Tensor
	for i, s := range sessions {
		if s.Caches == nil {
			s.Caches = make([]LayerCache, s.NLayers)
			for l := range s.Caches {
				s.Caches[l] = s.newCache(l)
			}
		}
		if g := gens[i]; g != nil && !g.done {
			ids[i], offsets[i], on[i], any = g.tok, g.valid, true, true
		} else {
			offsets[i] = cachedLen(s.Caches)
		}
		caches[i] = s.Caches
		if !keeps {
			prev = append(prev, cacheTensors(s.Caches)...)
		}
	}
	if !any {
		return
	}
	if bs, ok := st.(BatchStepper); ok && engine.GPUPipe && rowsPiped {
		// The rows on are the first rows and none is held among them: their
		// step is launched ahead, as a batch's (stepPiped). Else the step in
		// flight is collected, and is this call's step.
		first := 0
		for first < n && on[first] {
			first++
		}
		compact := first >= 1
		for i := first; i < n; i++ {
			compact = compact && !on[i]
		}
		if compact && stepPiped(b, bs, gens[:first]) {
			return
		}
		if f := launched[bs]; f != nil {
			rowsDifferNow(f.gens)
			DrainSteps(b, bs) // the step in flight is this call's
			return
		}
	}
	var all []float32
	computed := n
	if ps, ok := st.(RowProbStepper); ok {
		// Each row's candidates and their probabilities: a draw with no
		// top-k, or a greedy one, without every logit on the host.
		invT := make([]float32, len(gens))
		var live []*Gen
		for i, g := range gens {
			invT[i] = 1
			if on[i] {
				live = append(live, g)
			}
		}
		if k, inv, need, ok := probsFor(live); ok {
			at := 0
			for i := range gens {
				if on[i] {
					invT[i] = inv[at]
					at++
				}
			}
			if cands, vals, probs, m, row, ok := ps.StepRowsProbs(b, ids, offsets, caches, on, k, invT, need); ok {
				pinRows(b, sessions, prev, keeps)
				for i, g := range gens {
					if !on[i] {
						continue
					}
					g.valid++ // seen: no logits hook (probsFor)
					var p []float32
					if probs != nil {
						p = probs[i*m : (i+1)*m]
					}
					g.tok = g.drawCandidates(cands[i*m:(i+1)*m], vals[i*m:(i+1)*m], p, func() []float32 { return row(i) })
					g.commit()
				}
				return
			}
		}
	}
	if cs, ok := st.(RowCandidateStepper); ok {
		// Each row's candidates, not every logit, when every reply's
		// sampling can do with them (StepBatch does the same).
		var live []*Gen
		for i, g := range gens {
			if on[i] {
				live = append(live, g)
			}
		}
		if k := candidatesFor(live); k > 0 {
			if cands, vals, m, _, ok := cs.StepRowsCandidates(b, ids, offsets, caches, on, k); ok {
				pinRows(b, sessions, prev, keeps)
				for i, g := range gens {
					if !on[i] {
						continue
					}
					g.valid++ // seen: no logits hook (candidatesFor)
					g.tok = sampleCandidates(cands[i*m:(i+1)*m], vals[i*m:(i+1)*m], g.p, g.gen)
					g.commit()
				}
				return
			}
		}
	}
	if keeps {
		for _, s := range sessions {
			prev = append(prev, cacheTensors(s.Caches)...)
		}
	}
	if fs, ok := st.(FirstRowsStepper); ok && (engine.RowPrefix > 0 || stepsFirstRows(st)) {
		all, computed = fs.StepFirst(b, ids, offsets, caches, on)
	} else {
		all = st.StepOn(b, ids, offsets, caches, on)
	}
	pinRows(b, sessions, prev, false)
	width := len(all) / computed
	var rows []*Gen
	var at []int
	for i, g := range gens {
		if on[i] {
			rows, at = append(rows, g), append(at, i)
		}
	}
	takeRows(rows, func(j int) []float32 { return all[at[j]*width : (at[j]+1)*width] })
}

// take reads the logits of the token the step read: the reply's next token.
func (g *Gen) take(floats []float32) {
	g.seen(floats)
	g.tok = g.draw(floats)
	g.commit()
}

// seen counts the token the step read and shows its logits to OnLogits.
func (g *Gen) seen(floats []float32) {
	g.valid++
	if !g.late && g.S.OnLogits != nil {
		g.S.OnLogits(floats)
	}
}

// draw is the token sampled from the step's logits: the reply's first
// when the step read the prompt's last token (BeginLate). It changes only
// the Gen's own state (its random source, late), so the rows of a step
// draw in parallel.
func (g *Gen) draw(floats []float32) int32 {
	if g.late {
		g.late = false
		return g.firstToken(floats)
	}
	tok := sampleToken(floats, g.p, g.rng, g.gen)
	if len(g.gen) < len(g.S.Force) {
		tok = g.S.Force[len(g.gen)]
	}
	return tok
}

// ParallelSample (MEMDOORLLM_PARALLEL_SAMPLE=1) samples a batched step's rows
// in parallel, one goroutine a core, and has the backend read the step's
// logits into one buffer it keeps. Each row draws from its own random
// source, so the tokens are the ones drawn in turn. Sampled in turn, 32
// rows of Inkling 2 Mini's 201,024 logits took 5.1 ms of a 69 ms step on
// an RTX 5090 host, greedy (2026-11-29, pprof); a draw at a temperature
// costs more. Opt-in until measured.
var ParallelSample = envvar.Getenv("MEMDOORLLM_PARALLEL_SAMPLE") == "1"

// takeRows is take for every row of a step, gens[j] reading row(j). In
// turn, or with ParallelSample the draws in parallel and the rest in turn:
// the commits, and their callbacks, in row order.
func takeRows(gens []*Gen, row func(j int) []float32) {
	if !ParallelSample || len(gens) < 2 {
		for j, g := range gens {
			g.take(row(j))
		}
		return
	}
	for j, g := range gens {
		g.seen(row(j))
	}
	toks := make([]int32, len(gens))
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := min(len(gens), runtime.GOMAXPROCS(0)); w > 0; w-- {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := int(next.Add(1) - 1); j < len(gens); j = int(next.Add(1) - 1) {
				toks[j] = gens[j].draw(row(j))
			}
		}()
	}
	wg.Wait()
	for j, g := range gens {
		g.tok = toks[j]
		g.commit()
	}
}

// RowsWouldReplay reports whether StepRows of these sessions and replies
// is a recorded step run again: nothing stacked, recorded or allocated.
// False for a stepper that cannot tell.
func RowsWouldReplay(st RowStepper, sessions []*Session, gens []*Gen) bool {
	r, ok := st.(interface {
		ReplaysRows(offsets []int, caches [][]LayerCache, on []bool) bool
	})
	if !ok {
		return false
	}
	n := len(sessions)
	offsets, caches, on := make([]int, n), make([][]LayerCache, n), make([]bool, n)
	for i, s := range sessions {
		if s.Caches == nil {
			return false
		}
		if g := gens[i]; g != nil && !g.done {
			offsets[i], on[i] = g.valid, true
		} else {
			offsets[i] = cachedLen(s.Caches)
		}
		caches[i] = s.Caches
	}
	return r.ReplaysRows(offsets, caches, on)
}

// Reclaim takes session j's rows back from the batch's stacks, for a use
// of its own (a prefill); the other sessions' rows stay where they are.
func Reclaim(b engine.Backend, sessions []*Session, j int) {
	restack(b, sessions, func() {
		for _, c := range sessions[j].Caches {
			if kv, ok := c.(*KVCache); ok {
				kv.Own()
			} else if rc, ok := c.(replayCache); ok {
				rc.Carry()
			}
		}
	})
}

// DropRow takes session j out of the batch's stacks with nothing copied:
// its conversation is dropped, and the other sessions' rows stay where they
// are. For a reply that ended where the device has no room for Reclaim's
// copy beside the stacks.
func DropRow(b engine.Backend, sessions []*Session, j int) {
	restack(b, sessions, func() { sessions[j].Forget() })
}

// Relend writes session j's caches into its row of the stacks the other
// sessions decode in, and lends them there: the batch's stacks and its
// recorded step stay as they are. False, changing nothing, when a layer
// cannot join (no stack yet, no room in a pool, a backend that does not
// write rows): the next step then stacks the rows again.
func Relend(b engine.Backend, sessions []*Session, j int) bool {
	s := sessions[j]
	sib := -1
	for i, o := range sessions {
		if i != j && o.Caches != nil && lentAll(o.Caches) {
			sib = i
			break
		}
	}
	if sib < 0 || s.Caches == nil {
		return false
	}
	for l, c := range s.Caches {
		if hostOnly(c) {
			continue
		}
		rj, ok := c.(RowJoiner)
		if !ok || !rj.CanJoin(b, sessions[sib].Caches[l], j, len(sessions)) {
			return false
		}
	}
	engine.RowsTogether(b, func() {
		restack(b, sessions, func() {
			for l, c := range s.Caches {
				if !hostOnly(c) {
					c.(RowJoiner).Join(b, sessions[sib].Caches[l], j)
				}
			}
		})
	})
	return true
}

// HostOnly is a cache that holds nothing on the device (qwen4's tokens
// read, for its n-gram embedding): a batch stacks no row of it, so it is
// in any row and joins any (Relend), and is lent with the others.
type HostOnly interface{ HostOnly() }

func hostOnly(c LayerCache) bool {
	_, ok := c.(HostOnly)
	return ok
}

// EmptyRowJoiner is a stepper that keeps its batch's stacks and recorded
// step when the last row is taken back, and takes a conversation into a
// row of them (inkling2.BatchDecoder).
type EmptyRowJoiner interface {
	JoinEmpty(b engine.Backend, caches []LayerCache, j, rows int) bool
}

// RelendEmpty is Relend with no session lent: session j's caches are
// written into its row of the stacks st kept from the conversations
// before, if it kept any (EmptyRowJoiner). False, the stacks let go, when
// it cannot: the next step stacks the rows again.
func RelendEmpty(b engine.Backend, st any, sessions []*Session, j int) bool {
	ej, ok := st.(EmptyRowJoiner)
	if !ok || sessions[j].Caches == nil {
		return false
	}
	for _, o := range sessions {
		if o.Caches != nil && lentAll(o.Caches) {
			return false
		}
	}
	joined := false
	engine.RowsTogether(b, func() {
		restack(b, sessions, func() {
			joined = ej.JoinEmpty(b, sessions[j].Caches, j, len(sessions))
		})
	})
	return joined
}

// RowMover is a layer cache lent to a batch's stack that moves to another
// row of it, its tokens copied there: false, nothing changed, when it
// cannot.
type RowMover interface {
	MoveRow(b engine.Backend, to int) bool
}

// MoveRow copies the cache's keys and values to row to of the pool it is
// lent to and lends them there (RowMover).
func (c *KVCache) MoveRow(_ engine.Backend, to int) bool {
	w, ok := c.pool.(engine.PoolRowWriter)
	if c.pool == nil || !ok {
		return false
	}
	if c.n > 0 {
		k, v := c.pool.Row(c.row, c.n)
		w.SetRow(to, k, v)
	}
	c.row = to
	return true
}

// SwapRows exchanges sessions i and j, both lent to the batch's stacks,
// and their rows: session i's rows are taken back, session j's moved to
// row i, and session i's written into row j. The stacks and the recorded
// steps stay. With engine.RowPrefix an idle slot before the last reply
// then leaves the rows a step computes. swapped false: nothing changed.
// joined false: the sessions are exchanged and the one now at j could not
// join its row; the next step stacks the rows again.
func SwapRows(b engine.Backend, sessions []*Session, i, j int) (swapped, joined bool) {
	si, sj := sessions[i], sessions[j]
	if si.Caches == nil || sj.Caches == nil || !lentAll(si.Caches) || !lentAll(sj.Caches) {
		return false, false
	}
	for _, c := range sj.Caches {
		if _, ok := c.(RowMover); !ok && !hostOnly(c) {
			return false, false
		}
	}
	if _, ok := b.(ownFlusher); !ok {
		return false, false
	}
	Reclaim(b, sessions, i)
	b.(ownFlusher).FlushOwned() // row i is read before it is written
	// Row j is copied to row i, then written: one flush, in that order.
	engine.RowsTogether(b, func() {
		restack(b, sessions, func() {
			for _, c := range sj.Caches {
				if hostOnly(c) {
					continue
				}
				if !c.(RowMover).MoveRow(b, i) {
					panic("qwen: a row lent to a stack could not move in it")
				}
			}
		})
		sessions[i], sessions[j] = sj, si
		joined = Relend(b, sessions, j)
	})
	return true, joined
}

// LaterMarker is a layer cache whose marks may wait on the device for a
// move to host memory (qwen35.LinearCache with MEMDOORLLM_HOST_MARKS_LATER=1).
type LaterMarker interface {
	MarksLater() int
	MarkToHostNow(b engine.Backend) bool
}

// MarksToHost moves waiting marks of the sessions' caches to host memory:
// a twelfth of those waiting, at least two, so a prompt's 48 marks of the
// 27B are gone in a dozen steps and many prompts' do not pile up on the
// device. It moves the pins: a tensor only such a mark held is then free.
// Called between steps; it returns how many moved. all moves every one:
// before another prompt is read, so that one prompt's marks wait at most
// (a burst's prompts read back to back left 20 prompts' on the device,
// 5.7 GB more at the peak of a burst of the 27B, r66).
func MarksToHost(b engine.Backend, sessions []*Session, all bool) int {
	waiting := 0
	for _, s := range sessions {
		for _, c := range s.Caches {
			if lm, ok := c.(LaterMarker); ok {
				waiting += lm.MarksLater()
			}
		}
	}
	if waiting == 0 {
		return 0
	}
	budget, moved := max(2, (waiting+11)/12), 0
	if all {
		budget = waiting
	}
	restack(b, sessions, func() {
		for _, s := range sessions {
			for _, c := range s.Caches {
				lm, ok := c.(LaterMarker)
				for ok && moved < budget && lm.MarksLater() > 0 {
					lm.MarkToHostNow(b)
					moved++
				}
			}
		}
	})
	return moved
}

// GrowPools gives the pools the sessions are lent to room for what each
// session reaches (LengthHinter) and spare tokens more, where a pool has
// less: the keys and values are copied, the sessions stay lent, and the
// batch's stacks stay as they are. The caller has ended the batch's
// recorded step. False when a pool cannot grow (engine.PoolGrower): the
// rows are then taken back and stacked again.
func GrowPools(sessions []*Session, spare int) bool {
	need := map[engine.Pool]int{}
	for _, s := range sessions {
		for _, c := range s.Caches {
			kv, ok := c.(*KVCache)
			if !ok || kv.pool == nil {
				continue
			}
			need[kv.pool] = max(need[kv.pool], kv.Len()+1+spare, kv.upTo+1+spare)
		}
	}
	// A session not lent yet joins a row of its layer's pool: its reach
	// counts for the pool the others of its layer are lent to.
	for _, s := range sessions {
		for l, c := range s.Caches {
			kv, ok := c.(*KVCache)
			if !ok || kv.pool != nil {
				continue
			}
			for _, o := range sessions {
				if l < len(o.Caches) {
					if ok2, isKV := o.Caches[l].(*KVCache); isKV && ok2.pool != nil {
						need[ok2.pool] = max(need[ok2.pool], kv.Len()+1+spare, kv.upTo+1+spare)
						break
					}
				}
			}
		}
	}
	for p, n := range need {
		if n <= p.Room() {
			continue
		}
		g, ok := p.(engine.PoolGrower)
		if !ok {
			return false
		}
		g.Grow(n)
	}
	return true
}

// PoolsShort reports whether a session reaches past the pool it is lent
// to, or is to join (GrowPools's condition, with no spare).
func PoolsShort(sessions []*Session) bool {
	room := map[int]int{} // by layer: the room of the pool its sessions are lent to
	for _, s := range sessions {
		for l, c := range s.Caches {
			if kv, ok := c.(*KVCache); ok && kv.pool != nil {
				room[l] = kv.pool.Room()
			}
		}
	}
	for _, s := range sessions {
		for l, c := range s.Caches {
			if kv, ok := c.(*KVCache); ok {
				if r, pooled := room[l]; pooled && (kv.Len() >= r || kv.upTo >= r) {
					return true
				}
			}
		}
	}
	return false
}

// PoolFullAt says which session's keys and values fill their pool, for a
// log line: "session 3: 2176 tokens in a pool of 2176".
func PoolFullAt(sessions []*Session) string {
	for i, s := range sessions {
		for _, c := range s.Caches {
			if kv, ok := c.(*KVCache); ok {
				if p, _ := kv.Lent(); p != nil && kv.Len() >= p.Room() {
					return fmt.Sprintf("session %d: %d tokens in a pool of %d (told %d)", i, kv.Len(), p.Room(), kv.upTo)
				}
			}
		}
	}
	return "a pool is full"
}

// lentAll reports whether every cache is lent to a batch's stack.
func lentAll(caches []LayerCache) bool {
	for _, c := range caches {
		if hostOnly(c) {
			continue
		}
		if l, ok := c.(interface{ Lent() bool }); ok {
			if !l.Lent() {
				return false
			}
		} else if kv, ok := c.(*KVCache); ok {
			if p, _ := kv.Lent(); p == nil {
				return false
			}
		} else {
			return false
		}
	}
	return true
}

// restack runs change on the sessions' caches and moves the pins: the
// stacks the sessions share stay pinned while any session holds them.
func restack(b engine.Backend, sessions []*Session, change func()) {
	var prev []engine.Tensor
	for _, s := range sessions {
		prev = append(prev, cacheTensors(s.Caches)...)
	}
	change()
	if sw, ok := b.(engine.Sweeper); ok {
		var kept []engine.Tensor
		for _, s := range sessions {
			pinCaches(sw, s.Caches)
			kept = append(kept, cacheTensors(s.Caches)...)
		}
		unpinGone(sw, prev, kept)
	}
}

// CanJoin: the stack sib's pool, of rows rows, has room for the cache
// and writes rows (RowJoiner).
func (c *KVCache) CanJoin(_ engine.Backend, sib LayerCache, _, rows int) bool {
	s, ok := sib.(*KVCache)
	if !ok || s.pool == nil || c.pool != nil || s.pool.Rows() != rows {
		return false
	}
	if _, ok := s.pool.(engine.PoolRowWriter); !ok {
		return false
	}
	return c.Len() < s.pool.Room()
}

// Join writes the cache's tokens into row j of sib's pool and lends them
// there (RowJoiner).
func (c *KVCache) Join(_ engine.Backend, sib LayerCache, j int) {
	p := sib.(*KVCache).pool
	n := c.Len()
	if n > 0 {
		p.(engine.PoolRowWriter).SetRow(j, c.K, c.V)
	}
	c.Lend(p, j, n)
}

// PipeStepper is a BatchStepper whose replayed steps can be launched ahead
// (qwen35.BatchDecoder with engine.GPUPipe): StepLaunch queues the next step
// of the same rows, StepCollect waits for the oldest launched and returns
// its tokens.
type PipeStepper interface {
	StepLaunch(b engine.Backend, offsets []int, caches [][]LayerCache, k int, toks, set, ring []int32) bool
	StepCollect() []int32
}

// TokenStepper is a PipeStepper that can tell whether its next run must be
// given the host's tokens (a step that reads inputs made of them).
type TokenStepper interface {
	StepNeedsTokens(caches [][]LayerCache) bool
}

// needsTokens: st's step over gens is launched with the host's tokens.
func needsTokens(st BatchStepper, gens []*Gen) bool {
	ts, ok := st.(TokenStepper)
	return ok && ts.StepNeedsTokens(gensCaches(gens))
}

// inFlight is a step launched and not yet collected: its replies in row
// order, and the offsets it read at.
type inFlight struct {
	gens    []*Gen
	offsets []int
}

// launched is each stepper's step in flight (engine.GPUPipe).
var launched = map[BatchStepper]*inFlight{}

// pipeLog (MEMDOORLLM_PIPE_LOG=1) prints what stepPiped does with each call:
// for finding where a reply launched ahead parts from the host's.
var pipeLog = envvar.Getenv("MEMDOORLLM_PIPE_LOG") == "1"

// LogPipe prints what for MEMDOORLLM_PIPE_LOG.
func LogPipe(what string) {
	if pipeLog {
		fmt.Fprintf(os.Stderr, "pipe: %s\n", what)
	}
}

func logPipe(what string, gens []*Gen) {
	if !pipeLog {
		return
	}
	v := make([]int, len(gens))
	for j, g := range gens {
		v[j] = len(g.gen)
		if g.done {
			v[j] = -v[j] - 1
		}
	}
	fmt.Fprintf(os.Stderr, "pipe: %s, %d rows, tokens %v\n", what, len(gens), v)
}

// stepPiped is StepBatch launching ahead (engine.GPUPipe), as vLLM's
// asynchronous scheduling runs: the next step of the same replies is
// launched, reading the tokens the step before drew on the device, then
// the step before is collected and committed, while the next one runs. A
// first step is launched with the host's tokens and settings and nothing
// committed; a step in flight that the next cannot follow is collected and
// committed alone. false: nothing done, the replies step as before.
func stepPiped(b engine.Backend, st BatchStepper, gens []*Gen) bool {
	ps, ok := st.(PipeStepper)
	if !ok {
		return false
	}
	live := liveGens(gens)
	if f := launched[st]; f != nil && sameGens(f.gens, live) && needsTokens(st, live) {
		// A step whose next run reads the host's tokens (TokenStepper): the
		// one in flight is collected and committed first, then the next
		// launched with what it drew. Two batches stepped in turn (the
		// engine's row groups) keep two GPUs busy: one batch's next run
		// starts on the first device while the other's runs on the second.
		commitLaunched(f.gens, ps.StepCollect())
		delete(launched, st)
		if anyDone(f.gens) {
			logPipe("collected: a reply ended", f.gens)
			return true
		}
		ids, offsets := make([]int32, len(live)), make([]int, len(live))
		for j, g := range live {
			ids[j], offsets[j] = g.tok, g.valid
		}
		set, ring := sampleRows(live)
		if ps.StepLaunch(b, offsets, gensCaches(live), candidatesFor(live), ids, set, ring) {
			launched[st] = &inFlight{gens: live, offsets: offsets}
		}
		return true
	}
	if f := launched[st]; f != nil {
		if sameGens(f.gens, live) {
			next := make([]int, len(f.offsets))
			for j, o := range f.offsets {
				next[j] = o + 1
			}
			if ps.StepLaunch(b, next, gensCaches(live), candidatesFor(live), nil, nil, nil) {
				commitLaunched(f.gens, ps.StepCollect())
				f.offsets = next
				if anyDone(f.gens) {
					// A reply ended: the step launched behind it is collected
					// now, so the caller finishes the reply and settles its
					// row with nothing in flight, as without launching ahead
					// (r95e: rows finished beside a step in flight parted from
					// the host's from the next step on).
					logPipe("drain: a reply ended", f.gens)
					rowsDifferNow(f.gens)
					DrainSteps(b, st)
				}
				return true
			}
			logPipe("drain: the next step does not launch", f.gens)
		} else {
			logPipe("drain: other replies", f.gens)
			rowsDifferNow(f.gens)
		}
		// Another set of replies, or a step that cannot be launched: the
		// one in flight is this call's step. A reply it ended goes back to
		// the caller first, which finishes it and settles its row; a step
		// here over the replies left would take the row out of the batch
		// behind the engine's back (r93: a row settled after, on a pool
		// already freed).
		DrainSteps(b, st)
		return true
	}
	if len(live) == 0 {
		return false
	}
	k := candidatesFor(live)
	if k == 0 || !sampleWindowFits(live) {
		return false
	}
	ids, offsets := make([]int32, len(live)), make([]int, len(live))
	for j, g := range live {
		ids[j], offsets[j] = g.tok, g.valid
	}
	set, ring := sampleRows(live)
	if !ps.StepLaunch(b, offsets, gensCaches(live), k, ids, set, ring) {
		logPipe("no launch: the step is not recorded for these rows", live)
		return false
	}
	logPipe("first launch", live)
	launched[st] = &inFlight{gens: live, offsets: offsets}
	return true
}

// DrainSteps collects and commits the step st launched ahead, if any: before
// anything else reads or changes the replies, their rows or their caches.
func DrainSteps(b engine.Backend, st BatchStepper) {
	f := launched[st]
	if f == nil {
		return
	}
	logPipe("drained", f.gens)
	delete(launched, st)
	if ps, ok := st.(PipeStepper); ok {
		if toks := ps.StepCollect(); toks != nil {
			commitLaunched(f.gens, toks)
		}
	}
}

// commitLaunched takes a collected step's tokens into its replies. A reply
// that ended while the step ran had its last token, or its stop token,
// read into its caches by it: counted, and the token drawn dropped.
func commitLaunched(gens []*Gen, toks []int32) {
	for j, g := range gens {
		g.valid++
		if g.done {
			g.fed = true
			continue
		}
		g.tok = toks[j]
		g.commit()
	}
}

func anyDone(gens []*Gen) bool {
	for _, g := range gens {
		if g.done {
			return true
		}
	}
	return false
}

// WouldReplay reports whether StepBatch of gens, none of them done, runs the
// stepper's recorded step again: no stack is built, no step recorded, no
// memory asked for. False for a stepper that cannot tell.
func WouldReplay(st BatchStepper, gens []*Gen) bool {
	r, ok := st.(interface {
		Replays(offsets []int, caches [][]LayerCache) bool
	})
	if !ok || len(gens) == 0 {
		return false
	}
	offsets := make([]int, len(gens))
	for j, g := range gens {
		if g.done {
			return false
		}
		offsets[j] = g.valid
	}
	return r.Replays(offsets, gensCaches(gens))
}

func liveGens(gens []*Gen) []*Gen {
	var live []*Gen
	for _, g := range gens {
		if !g.done {
			live = append(live, g)
		}
	}
	return live
}

func sameGens(a, b []*Gen) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func gensCaches(gens []*Gen) [][]LayerCache {
	out := make([][]LayerCache, len(gens))
	for j, g := range gens {
		out[j] = g.S.Caches
	}
	return out
}
