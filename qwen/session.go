package qwen

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"math/rand"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// debugPrefill logs the prefix-reuse split per generation (MLX_DEBUG_PREFILL=1)
// so we can see how much of a prompt is re-prefilled vs reused across turns.
var debugPrefill = envvar.Getenv("MLX_DEBUG_PREFILL") == "1"

// prefillTrace (MEMDOORLLM_PREFILL_TRACE=1) logs where each prefill's time
// goes: the set-up, each chunk's graph, its pins and sweep, its eval, the
// marks, the logits read.
var prefillTrace = envvar.Getenv("MEMDOORLLM_PREFILL_TRACE") == "1"

// markMinTokens is the shortest shared prefix a recurrent cache is marked
// at and brought back to when prompts part (MEMDOORLLM_MARK_MIN_TOKENS,
// default 256): a mark of the 27B's states took ~27 ms to bring back from
// host memory where a token of prompt reads in ~0.3 ms on an RTX 5090.
// MarkMinTokens is the shortest prefix a session marks and returns to: a
// prompt sharing less with a conversation is read from its start.
func MarkMinTokens() int { return markMinTokens }

var markMinTokens = func() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MARK_MIN_TOKENS")); err == nil && n >= 0 {
		return n
	}
	return 256
}()

// markGapTokens (MEMDOORLLM_MARK_GAP_TOKENS, 0 for off) is how far past the
// mark a session returns to a prompt must part from it for the parting
// point to get a mark of its own. A mark there is a forward of its own
// that ends at it: an agent's next request repeats the reply's first two
// tokens and parts, and the 2 tokens before the mark cost 22 to 30 ms of a
// prompt read of 100 where the other 105 cost 44 (Inkling 2 Mini, RTX
// 5090, finding 232). Read per prompt.
func markGapTokens() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MARK_GAP_TOKENS"))
	return n
}

// SetMarkMinTokens sets markMinTokens and returns the value it replaces.
func SetMarkMinTokens(n int) int {
	old := markMinTokens
	markMinTokens = n
	return old
}

// passMark (MEMDOORLLM_PASS_MARK=1) keeps the state one token short of a
// prompt's end from inside the prompt's last forward (PassMarker), where
// the last token was a forward of its own.
var passMark = envvar.Getenv("MEMDOORLLM_PASS_MARK") == "1"

// SetPassMark sets MEMDOORLLM_PASS_MARK and returns the value it replaces.
func SetPassMark(on bool) bool {
	old := passMark
	passMark = on
	return old
}

// passMarkers reports whether every cache can mark inside a forward.
func passMarkers(caches []LayerCache) bool {
	for _, c := range caches {
		if _, ok := c.(PassMarker); !ok {
			return false
		}
	}
	return true
}

// phaseClock times a prefill's phases for prefillTrace; nil when off.
type phaseClock struct {
	t0, t time.Time
	parts []string
}

func newPhaseClock() *phaseClock {
	if !prefillTrace {
		return nil
	}
	now := time.Now()
	return &phaseClock{t0: now, t: now}
}

func (c *phaseClock) lap(name string) {
	if c == nil {
		return
	}
	now := time.Now()
	c.parts = append(c.parts, fmt.Sprintf("%s %.1f", name, float64(now.Sub(c.t).Microseconds())/1000))
	c.t = now
}

func (c *phaseClock) log(what string) {
	if c == nil {
		return
	}
	debugLog("prefill trace %s: %.1f ms | %s", what, float64(time.Since(c.t0).Microseconds())/1000, strings.Join(c.parts, " | "))
}

func debugLog(format string, a ...any) {
	fmt.Fprintf(os.Stderr, "[mlx] "+format+"\n", a...)
}

// prefillChunk is the chunked-prefill window: peak activation during prefill is
// bounded by this many tokens rather than the whole prompt. 256 keeps the spike
// small while staying efficient; a backend may name its own
// (engine.PrefillChunker); override with MLX_PREFILL_CHUNK.
var prefillChunk, prefillChunkSet = func() (int, bool) {
	if v := envvar.Getenv("MLX_PREFILL_CHUNK"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n, true
		}
	}
	return 256, false
}()

// Session keeps a conversation's KV cache alive across requests so a follow-up
// only prefills the new suffix (longest-common-prefix reuse), instead of
// re-prefilling the whole growing conversation each turn.
type Session struct {
	// Reused is how many tokens of the last prompt prefill took from the
	// caches instead of reading them again.
	Reused  int
	NLayers int
	// ReplaysAt, when set, says whether the decode step at an offset is
	// the step before it, to be recorded and run again; nil: always.
	ReplaysAt func(offset int) bool
	Vocab     int
	Forward   ForwardFunc

	// PrefillChunk overrides the global prefill window for this session (0 = use
	// the global default). MoE models set it to 1 so each prompt token is
	// prefilled through the stream-free decode path (nTok==1, no per-layer eval),
	// instead of one batched per-layer-eval pass that re-materializes ~all the
	// prompt's experts at once — ~3x faster prefill on Qwen3-30B-A3B.
	PrefillChunk int

	// KeyAlign ends a prompt's chunks where the keys read number a multiple
	// of it (0: what the backend asks, engine.KeyAligner).
	KeyAlign int
	// ChunkFor is the prefill window for a prompt of tokens, for a model
	// whose forward costs memory by a count of its own (0: the backend's or
	// the global one). MLX_PREFILL_CHUNK and PrefillChunk come before it.
	ChunkFor func(tokens int) int
	// BetweenChunks, when set, is called after each chunk of a prefill but
	// the last, the caches holding the prompt so far: an engine decodes a
	// step of the other replies there (MEMDOORLLM_PREFILL_SLICE).
	BetweenChunks func()

	// NewCache builds layer i's cache. Nil means plain KV attention on every
	// layer; hybrid architectures (qwen3_5) supply their own per-layer mix.
	NewCache func(layer int) LayerCache

	// Speculator, with ForwardAll, turns on speculative decoding: after
	// each token the speculator drafts the next few, the model reads them
	// in one pass, and the session keeps the drafts the model would have
	// sampled itself and takes the rest back. The reply is the one plain
	// decoding gives. ForwardAll is Forward for every position:
	// [1, seqLen, vocab]. Both nil (the default) leave decoding as it was.
	Speculator Speculator
	ForwardAll ForwardFunc
	// OnLogits, if set, sees the logits each decode step samples from (a
	// diagnostic hook, for comparing two ways of computing a step).
	OnLogits func(logits []float32)
	// Force, if set, is the reply's tokens in order, taken instead of the
	// sampled ones while it lasts (a diagnostic hook, with OnLogits: two
	// ways of computing a step compared over the same tokens).
	Force []int32
	// LookupN and LookupK turn on prompt lookup (lookup.go) with ForwardAll:
	// the LookupK tokens that followed the last LookupN of the reply, where
	// they occurred before in the prompt or the reply, are the drafts. Zero
	// (the default) leaves decoding as it was.
	LookupN, LookupK int
	// Drafted and Accepted count the tokens proposed and the ones kept.
	Drafted, Accepted int

	IDs    []int32 // tokens currently materialized in the caches
	Caches []LayerCache

	// marks are the lengths every cache can return to: where two prompts
	// that shared a prefix parted (the end of a coder's system prompt and
	// tools, the same in every conversation; the end of a turn whose reply
	// the client renders differently). A KV cache returns to any length; a
	// recurrent one only to a mark, so without them a hybrid model prefilled
	// every new conversation from its first token. At most maxMarks, the
	// least recently returned to forgotten first.
	marks []sessionMark
	uses  int
	// parked: the caches are in host memory, moved there for the room they
	// took on the device while the conversation waits for its next call
	// (Park); the next prompt brings them back (Unpark).
	parked bool
	// MarkAt is a length inside the next prompt to mark at, 0 for none:
	// where the prompt and another conversation part, their system prompt,
	// so that the next conversation that shares it starts from this one
	// (ForkFrom). Set by the engine for one prefill.
	MarkAt int

	// spanless: the prefill under way is a late begin that is never cut
	// back into, read with no span kept (SpanKeeper).
	spanless bool
	// MaxChunk caps the prefill window whatever chose it, 0 for no cap: an
	// engine that decodes a step of the other replies between chunks
	// (BetweenChunks) bounds how long they wait for one.
	MaxChunk int
}

// sessionMark is a mark at a length and when it was last made or returned
// to. end: made at a prompt's end (prefill's endMark), where the next
// request of the conversation parts from the reply as it was generated.
type sessionMark struct {
	at, used int
	end      bool
}

// oneEndMark is MEMDOORLLM_ONE_END_MARK=1 (on by default where measured,
// defaults.go; =0 turns it off): a session keeps the
// mark at its last prompt's end and forgets the ones at the ends of the
// prompts before, which the conversation has read past. An agent's
// conversation kept four, 150 MiB each for the 27B: 8 agents filled the 4
// GiB of pinned memory the marks are copied into, and each mark after that
// was copied synchronously, 49-87 ms of a one-line follow-up against 22
// (RTX 5090, 2026-12-06). A request that goes back past the last prompt
// (a turn before the last regenerated) reads from the mark before it.
var oneEndMark = envvar.Getenv("MEMDOORLLM_ONE_END_MARK") == "1"

// SetOneEndMark sets MEMDOORLLM_ONE_END_MARK for the marks made from now on and
// returns the value it replaces.
func SetOneEndMark(on bool) bool {
	old := oneEndMark
	oneEndMark = on
	return old
}

// maxMarks bounds what the recurrent layers keep: for the 27B about 100 MB
// a mark across its 48 linear layers.
const maxMarks = 4

// Marks lists the lengths the session can return to, for tests and traces.
func (s *Session) Marks() []int {
	out := make([]int, len(s.marks))
	for i, m := range s.marks {
		out[i] = m.at
	}
	sort.Ints(out)
	return out
}

// markBelow is the largest mark at or below n, 0 for none.
func (s *Session) markBelow(n int) int {
	best := 0
	for _, m := range s.marks {
		if m.at <= n && m.at > best {
			best = m.at
		}
	}
	return best
}

// returned records a return to the mark at n and drops the marks past n,
// whose prefix changes from there.
func (s *Session) returned(n int) {
	s.uses++
	kept := s.marks[:0]
	for _, m := range s.marks {
		if m.at == n {
			m.used = s.uses
		}
		if m.at <= n {
			kept = append(kept, m)
		}
	}
	s.marks = kept
}

// mark keeps every cache's state at its current length, n, forgetting the
// least recently used mark when there are too many.
func (s *Session) mark(b engine.Backend, n int, end bool) {
	s.forgetEndMarks(n, end)
	for _, c := range s.Caches {
		c.Mark()
		if h, ok := c.(HostMarker); ok {
			h.MarkToHost(b)
		}
	}
	s.keepMark(n, end)
}

// forgetEndMarks forgets the marks at the ends of earlier prompts before
// one is made at this prompt's end, n (oneEndMark): before, so that what
// they held is free for the new one.
func (s *Session) forgetEndMarks(n int, end bool) {
	if !end || !oneEndMark {
		return
	}
	kept := s.marks[:0]
	for _, m := range s.marks {
		if m.end && m.at != n {
			for _, c := range s.Caches {
				c.Forget(m.at)
			}
			continue
		}
		kept = append(kept, m)
	}
	s.marks = kept
}

// markedWithin records the mark at n the caches kept inside the forward
// that ran past it (PassMarker).
func (s *Session) markedWithin(b engine.Backend, n int) {
	s.forgetEndMarks(n, true)
	for _, c := range s.Caches {
		c.(PassMarker).MarkWithin(0)
		c.(PassMarker).MarkToHostAt(b, n)
	}
	s.keepMark(n, true)
}

// keepMark records a mark at n, forgetting the least recently used one when
// there are too many.
func (s *Session) keepMark(n int, end bool) {
	s.uses++
	for i := range s.marks {
		if s.marks[i].at == n {
			s.marks[i].used = s.uses
			s.marks[i].end = s.marks[i].end && end // a mark prompts parted at stays
			return
		}
	}
	s.marks = append(s.marks, sessionMark{at: n, used: s.uses, end: end})
	if len(s.marks) > maxMarks {
		old := 0
		for i, m := range s.marks {
			if m.used < s.marks[old].used {
				old = i
			}
		}
		for _, c := range s.Caches {
			c.Forget(s.marks[old].at)
		}
		s.marks = append(s.marks[:old], s.marks[old+1:]...)
	}
}

// ReserveLimit, when set, is the most tokens a conversation's caches are
// sized for as it begins (engine.CacheReserver): what the engine's token
// budget leaves beside the conversations it holds. A reply's max_tokens
// reserved whole would take the room the budget gives the others.
var ReserveLimit func() int

// reserve sizes the caches made from now on for n tokens, no more than
// ReserveLimit.
func reserve(r engine.CacheReserver, n int) {
	if ReserveLimit != nil {
		if l := ReserveLimit(); l > 0 {
			n = min(n, l)
		}
	}
	r.ReserveCache(n)
}

// Speculator drafts tokens for a session to verify.
type Speculator interface {
	// Propose returns the tokens expected after tok, which the session has
	// sampled and not yet read; none is a valid answer. caches are the
	// session's, holding every token before tok.
	Propose(b engine.Backend, tok int32, caches []LayerCache) []int32
}

func (s *Session) newCache(layer int) LayerCache {
	if s.NewCache != nil {
		c := s.NewCache(layer)
		if k, ok := c.(SpanKeeper); ok && s.spanless {
			k.KeepSpans(false)
		}
		return c
	}
	return &KVCache{}
}

func lcp(a, b []int32) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

func cachedLen(caches []LayerCache) int {
	if len(caches) == 0 || caches[0] == nil {
		return 0
	}
	return caches[0].Len()
}

// Recurrent is a cache whose state cannot be cut back into what it read
// but to a mark (qwen35's LinearCache): a speculated run is marked before.
// Asking CanTruncate is not the same: a mark the session keeps one token
// short of a prompt's end answers it, and without a mark of the run's own
// a rejected draft reset Qwen4's delta nets to nothing.
type Recurrent interface{ Recurrent() bool }

// recurrent reports whether a cache is Recurrent.
func recurrent(caches []LayerCache) bool {
	for _, c := range caches {
		if r, ok := c.(Recurrent); ok && r.Recurrent() {
			return true
		}
	}
	return false
}

// canTruncate reports whether every cache can be cut back to n.
func canTruncate(caches []LayerCache, n int) bool {
	for _, c := range caches {
		if !c.CanTruncate(n) {
			return false
		}
	}
	return true
}

// prefill runs the chunked prefill of newIDs over the reused prefix and returns
// the last-position logits on the host; false means cancel fired first. The
// caller owns s.IDs: Prefill records the whole prompt, Generate appends the
// reply to it.
//
// endMark also marks the prompt one token short of its end, for Generate.
// The next request of a conversation replays this reply in the template's
// form, not as generated, so it parts from these ids where the reply
// begins: a recurrent cache with no mark there went back to the system
// prompt and prefilled the whole conversation again on every agent call.
// One token short because the mark keeps the state tensors themselves, and
// a recorded decode step writes the latest state in place; the last prompt
// token's chunk makes new ones from the marked state.
func (s *Session) prefill(b engine.Backend, newIDs []int32, cancel func() bool, endMark bool) ([]float32, bool) {
	s.Unpark(b)
	clk := newPhaseClock()
	sw, _ := b.(engine.Sweeper)
	old := cacheTensors(s.Caches) // previous turn's caches, to be freed
	prevLen := cachedLen(s.Caches)

	// Reuse the shared prefix; keep at least one token to prefill (we need its
	// logits to predict the first reply token).
	P := lcp(s.IDs, newIDs)
	if P > len(newIDs)-1 {
		P = len(newIDs) - 1
	}
	// A reply cut at its token limit ends on a token recorded and never
	// read: the caches are one short of the ids, and the prefix reused is
	// what the caches hold. Reading on from the ids skipped that token.
	if s.Caches != nil && P > prevLen {
		P = prevLen
	}
	// want is where to mark during this prefill, 0 for nowhere: the point
	// the prompts parted when no cache could return to it, so the next
	// prompt that shares it starts there.
	want := 0
	if s.Caches == nil {
		s.Caches = make([]LayerCache, s.NLayers)
		for i := range s.Caches {
			s.Caches[i] = s.newCache(i)
		}
	} else if P < cachedLen(s.Caches) {
		// A recurrent (linear-attention) cache stores only its latest state
		// and its mark, so it cannot be cut back to any other mid-history
		// prefix: the session returns to the mark when the prompts share it,
		// else resets, re-prefills from scratch and marks where they parted.
		// Prefix EXTENSION (the common multi-turn case) never lands here.
		// Else the largest mark at or below P, and a new mark at P: the
		// prompts parted there, the next one may part there too (a server's
		// warm-up request shares one token with the prompts after it; a
		// follow-up turn parts at the end of the last turn; a new
		// conversation at the end of the system prompt). Each gets a mark,
		// the set stays small, the least used goes first.
		if !canTruncate(s.Caches, P) {
			want, P = P, s.markBelow(P)
			// A prefix shorter than markMinTokens is read again: a
			// recurrent state's mark (150 MiB for the 27B) costs more to
			// keep and bring back than its tokens cost to read (the chat
			// template's 3 tokens every conversation shares: a prompt
			// 400 -> 314 ms, finding 112).
			if want < markMinTokens {
				want = 0
			}
			// A parting point a few tokens past the mark returned to gets
			// no mark of its own: the next prompt that parts there reads
			// those tokens again from the mark (markGapTokens).
			if g := markGapTokens(); g > 0 && P >= markMinTokens && want-P < g {
				want = 0
			}
			if P < markMinTokens || !canTruncate(s.Caches, P) {
				P = 0
			}
		}
		for _, c := range s.Caches {
			c.Truncate(b, P)
		}
		s.returned(P)
	}

	// A previous prompt whose caches are not reused, or only a prefix of
	// them, is gone before the new prefill rather than after it: on a 22 GB
	// card the 27B held a 9.8K-token prompt's caches through the whole
	// prefill of the next, unrelated one and ran out of room (2026-10-26).
	// When the new prompt extends the old one the caches are the same
	// tensors and stay.
	if sw != nil && P < prevLen {
		pinCaches(sw, s.Caches)
		unpinGone(sw, old, cacheTensors(s.Caches))
		sw.Sweep()
		old = nil
	}

	if want == 0 && s.MarkAt >= markMinTokens && s.MarkAt > P && s.MarkAt < len(newIDs)-1 {
		want = s.MarkAt
	}
	s.MarkAt = 0
	suffix := newIDs[P:]
	offset := P
	s.Reused = P
	clk.lap(fmt.Sprintf("setup (reuse %d of %d)", P, len(newIDs)))

	// Chunked prefill. Forwarding a long prompt in one pass holds EVERY layer's
	// activations (~seq × intermediate × layers) live until the single eval —
	// multiple GB at a few-thousand-token RAG prompt, which jetsam-kills the
	// process on constrained unified memory (measured: a ~5k-token prefill on a
	// 3B model OOMs a 16GB Mac). Processing the suffix in fixed-size chunks caps
	// peak activation at one chunk's worth; the KV cache (pinned) carries state
	// across chunks, so the final logits are identical to a single forward — the
	// same mechanism as incremental decode. We MUST eval+sweep each chunk, else
	// MLX defers every chunk to one eval and the spike returns.
	chunkSize := prefillChunk
	var replan engine.PrefillReplanner // the backend's plan, not a setting's
	if pc, ok := b.(engine.PrefillChunker); ok && !prefillChunkSet {
		if n := pc.PrefillChunk(len(newIDs)); n > 0 {
			chunkSize = n
			replan, _ = b.(engine.PrefillReplanner)
		}
	}
	if s.ChunkFor != nil || s.PrefillChunk > 0 || s.MaxChunk > 0 {
		replan = nil
	}
	if s.ChunkFor != nil && !prefillChunkSet {
		if n := s.ChunkFor(len(newIDs)); n > 0 {
			chunkSize = n
		}
	}
	if s.PrefillChunk > 0 {
		chunkSize = s.PrefillChunk
	}
	if s.MaxChunk > 0 && chunkSize > s.MaxChunk {
		chunkSize = s.MaxChunk
	}

	if debugPrefill {
		head := func(ids []int32) []int32 { return ids[:min(4, len(ids))] }
		debugLog("prefill: total=%d reused=%d new=%d (chunk=%d) marks=%v had=%v got=%v", len(newIDs), P, len(suffix), chunkSize, s.Marks(), head(s.IDs), head(newIDs))
	}
	// No end mark below markMinTokens: neither prefill (above) nor
	// MarkAtOrBelow returns to a mark that short, and making it copied a
	// recurrent state nobody read (150 MiB to host memory for the 27B, 20 ms
	// of a 10-word prompt's 76, finding 143).
	last := 0
	if endMark && len(newIDs)-1 >= markMinTokens {
		last = len(newIDs) - 1
	}
	// within: the end mark is kept inside the forward that runs past it.
	within := last > 0 && passMark && passMarkers(s.Caches)
	align := s.KeyAlign
	if ka, ok := b.(engine.KeyAligner); ok && align == 0 {
		align = ka.KeyAlign()
	}
	var logits engine.Tensor
	for i := 0; i < len(suffix); {
		end := i + chunkSize
		if end > len(suffix) {
			end = len(suffix)
		}
		end = alignedEnd(P, i, end, len(suffix), align)
		// A chunk ends at a mark, so the state kept is the one at exactly
		// that length.
		for _, at := range []int{want, last} {
			if m := at - P; m > i && m < end && !(within && at == last && at != want) {
				end = m
			}
		}
		chunk := suffix[i:end]
		i = end
		inside := within && last != want && last > offset && last < offset+len(chunk)
		if inside {
			for _, c := range s.Caches {
				c.(PassMarker).MarkWithin(last)
			}
		}
		prev := cacheTensors(s.Caches)
		if sw != nil && logits != nil {
			// Only the last chunk's logits are read. An earlier chunk's stayed
			// pinned for good: a vocab-wide row per chunk, about 1 MB, on
			// every request (22 MB for a 5,600-token prompt in 256-token
			// chunks, measured on Qwen3.5-0.8B).
			sw.Unpin(logits)
		}
		logits = s.Forward(b, b.FromInt32(chunk, len(chunk)), len(chunk), offset, s.Caches)
		clk.lap(fmt.Sprintf("graph %d", len(chunk)))
		offset += len(chunk)
		if want > 0 && offset == want {
			s.mark(b, want, false)
			clk.lap("mark")
		}
		if last > 0 && offset == last && last != want && !canTruncate(s.Caches, 1) {
			s.mark(b, last, true)
			clk.lap("mark")
		}
		if inside && !canTruncate(s.Caches, 1) {
			s.markedWithin(b, last)
			clk.lap("mark")
		}
		if sw != nil {
			// Sweep this chunk's intermediates BEFORE its eval: the graph holds
			// its own references to what it still needs, so MLX frees each
			// buffer once its last consumer has run and reuses it within the
			// pass. Swept after the eval, every layer's activations were alive
			// at once: the 9B peaked 3.7 GB over its weights on a 256-token
			// chunk. Keep the caches (state) and the running logits (needed
			// for sampling after the last chunk) pinned across the sweep.
			sw.Pin(logits)
			pinCaches(sw, s.Caches)
			unpinGone(sw, prev, cacheTensors(s.Caches))
			sw.Sweep()
			clk.lap("pin+sweep")
			b.Eval(append(cacheTensors(s.Caches), logits)...)
			clk.lap("eval")
		}
		if cancel != nil && cancel() {
			// Cancelled mid-prefill: the cache now holds `offset` tokens, so record
			// that exact prefix as the session state — keeps the next turn's KV
			// prefix-reuse consistent instead of claiming the full prompt is cached.
			s.IDs = append([]int32(nil), newIDs[:offset]...)
			return nil, false
		}
		if replan != nil && i < len(suffix) {
			if n := replan.PrefillChunkRead(len(chunk), offset, len(newIDs)); n > 0 {
				chunkSize = n
			}
		}
		if s.BetweenChunks != nil && i < len(suffix) {
			s.BetweenChunks()
		}
	}
	floats := b.Floats(logits) // last-position logits
	clk.lap("logits")
	if sw != nil {
		sw.Unpin(logits)
		pinCaches(sw, s.Caches)
		unpinGone(sw, old, cacheTensors(s.Caches))
		sw.Sweep()
		clk.lap("sweep")
	}
	clk.log(fmt.Sprintf("%d new", len(suffix)))
	return floats, true
}

// Prefill materializes newIDs into the session's caches (reusing the cached
// prefix it shares with the previous call) and returns the last-position
// logits on the host, or nil when cancel fired mid-prefill. No token is
// sampled and nothing is decoded: this is the read-only half of Generate, for
// callers that consume the next-token distribution directly (Engine.Decide).
// The full prompt is recorded as the session state, so a second call sharing
// its prefix (same state, different question) prefills only the suffix.
func (s *Session) Prefill(b engine.Backend, newIDs []int32, cancel func() bool) []float32 {
	if len(newIDs) == 0 {
		return nil
	}
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, len(newIDs))
	}
	floats, ok := s.prefill(b, newIDs, cancel, false)
	if !ok {
		return nil
	}
	s.IDs = append([]int32(nil), newIDs...)
	return floats
}

// Generate decodes a reply for the full prompt newIDs, reusing the cached prefix
// it shares with the previous turn.
func (s *Session) Generate(b engine.Backend, newIDs []int32, nGen int, p SampleParams) []int32 {
	if len(newIDs) == 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(int64(p.Seed)))
	sw, _ := b.(engine.Sweeper)
	if r, ok := b.(engine.CacheReserver); ok {
		reserve(r, len(newIDs)+nGen)
	}
	floats, ok := s.prefill(b, newIDs, p.Cancel, true)
	if !ok {
		return nil
	}
	s.told(p)
	offset := len(newIDs)
	tok := sampleToken(floats, p, rng, nil)
	if p.Stop[tok] && nGen > 0 {
		// A turn that ends before it begins is never the right outcome: on the
		// full 8k-token agent prompt the streamed 30B sampled <|im_end|> as its
		// FIRST token, producing zero-token "empty final text" turns after 25
		// minutes of prefill. Mask every stop token for the first position and
		// resample — the model must say something; downstream absorbers can
		// handle whatever that is.
		for id := range p.Stop {
			if int(id) >= 0 && int(id) < len(floats) {
				floats[id] = float32(math.Inf(-1))
			}
		}
		tok = sampleToken(floats, p, rng, nil)
	}

	var gen []int32
	var rp replaying
	// quiet is the plain steps still to be read before the recorded step is
	// started again: recording costs more than the steps it saves while
	// proposals follow each other.
	quiet := 0
	var lk *lookup
	var hist []int32
	if s.LookupN > 0 && s.LookupK > 0 && s.ForwardAll != nil && s.Speculator == nil {
		lk = newLookup(s.LookupN, s.LookupK)
		hist = append(make([]int32, 0, len(newIDs)+nGen), newIDs...)
	}
	// base is the length the caches held when the verified run began, with a
	// mark there on every cache: a recurrent state cannot be cut back to a
	// length in the middle of the run, so it returns to the mark and reads
	// the confirmed tokens again.
	base, kept := -1, false // kept: the session holds a mark at base of its own
	var block []int32
	// A verified run: rows are the logits after each drafted token still
	// unread, drafts the tokens they were computed on, and valid the number
	// of tokens the caches hold that the reply has confirmed.
	var rows [][]float32
	var drafts []int32
	valid := offset
	cut := func() {
		// Take back what was read past the confirmed tokens.
		if cachedLen(s.Caches) > valid {
			prev := cacheTensors(s.Caches)
			if base >= 0 && !canTruncate(s.Caches, valid) {
				for _, c := range s.Caches {
					c.Truncate(b, base)
				}
				s.readBlock(b, sw, block[:valid-base], base, false)
			} else {
				for _, c := range s.Caches {
					c.Truncate(b, valid)
				}
			}
			if sw != nil {
				pinCaches(sw, s.Caches)
				unpinGone(sw, prev, cacheTensors(s.Caches))
			}
		}
		if base >= 0 {
			if !kept {
				for _, c := range s.Caches {
					c.Forget(base)
				}
			}
			base = -1
		}
		rows, drafts = nil, nil
	}
	for {
		if p.Stop[tok] {
			break
		}
		gen = append(gen, tok)
		if lk != nil {
			hist = append(hist, tok)
		}
		if p.Grammar != nil {
			p.Grammar.Advance(tok) // commit the token so the next sample sees updated state
		}
		if p.OnToken != nil {
			p.OnToken(tok)
		}
		if len(gen) >= nGen {
			break
		}
		if p.Cancel != nil && p.Cancel() {
			break
		}
		var floats []float32
		var f []float32
		var found []int32
		if len(rows) == 0 && lk != nil {
			found = lk.propose(hist)
		}
		if len(rows) == 0 && len(found) == 0 && quiet == 0 {
			f = s.replay(b, &rp, tok, valid)
		}
		if f != nil {
			floats = f
			valid++
		} else if len(rows) > 0 {
			// tok was drafted and read already: its logits are here.
			floats, rows = rows[0], rows[1:]
			valid++
			s.Accepted++
		} else {
			cut()
			block = []int32{tok}
			mark := false
			if s.Speculator != nil && s.ForwardAll != nil {
				drafts = s.Speculator.Propose(b, tok, s.Caches)
				s.Drafted += len(drafts)
				block = append(block, drafts...)
				// A recurrent state cannot be cut back into the run: it is
				// marked before it (Qwen4's delta net layers).
				mark = len(drafts) > 0 && recurrent(s.Caches)
			}
			if len(found) > 0 {
				drafts = found
				s.Drafted += len(drafts)
				block = append(block, drafts...)
				quiet, rp.failed = lookupQuiet, 0
				mark = true
			}
			if mark {
				// The recorded step holds the caches: they are read at valid
				// again, and marked, before the run reads past it.
				rp.settle(s, valid)
				base = valid
				kept = slices.ContainsFunc(s.marks, func(m sessionMark) bool { return m.at == base })
				for _, c := range s.Caches {
					c.Mark()
				}
			}
			if len(block) == 1 && quiet > 0 {
				quiet--
			}
			all := s.readBlock(b, sw, block, valid, len(block) > 1)
			width := len(all) / len(block)
			floats = all[:width]
			for i := 1; i < len(block); i++ {
				rows = append(rows, all[i*width:(i+1)*width])
			}
			valid++
		}
		if s.OnLogits != nil {
			s.OnLogits(floats)
		}
		tok = sampleToken(floats, p, rng, gen)
		if len(gen) < len(s.Force) {
			tok = s.Force[len(gen)]
		}
		// The rows left were computed on the drafts: they hold only while
		// the model's own token is the drafted one.
		if len(rows) > 0 {
			if at := len(drafts) - len(rows); tok != drafts[at] {
				cut()
			}
		}
	}
	rp.settle(s, valid) // first: a recorded step's caches read their bucket's length
	cut()

	s.IDs = append(append([]int32(nil), newIDs...), gen...)
	return gen
}

// told reports what the last prefill reused to p.OnReused.
func (s *Session) told(p SampleParams) {
	if p.OnReused != nil {
		p.OnReused(s.Reused)
	}
}

// readBlock reads the tokens of block at offset into the caches and returns
// the logits of every position when all is set, else those of the last.
func (s *Session) readBlock(b engine.Backend, sw engine.Sweeper, block []int32, offset int, all bool) []float32 {
	prev := cacheTensors(s.Caches)
	var logits engine.Tensor
	if all {
		logits = s.ForwardAll(b, b.FromInt32(block, len(block)), len(block), offset, s.Caches)
	} else {
		logits = s.Forward(b, b.FromInt32(block, len(block)), len(block), offset, s.Caches)
	}
	if sw != nil {
		// Swept before the eval, as in prefill: MLX frees and reuses each
		// intermediate once its last consumer has run.
		sw.Pin(logits)
		pinCaches(sw, s.Caches)
		unpinGone(sw, prev, cacheTensors(s.Caches))
		sw.Sweep()
	}
	floats := b.Floats(logits)
	if sw != nil {
		sw.Unpin(logits)
	}
	return floats
}

// alignedEnd is where the chunk suffix[i:end] of a prompt read from token P
// ends so that the keys its attention reads, P+end, number a multiple of
// align: shortened to the multiple below, never lengthened (a chunk's size
// is what the device has room for). The prompt's last chunk ends with the
// prompt. ggml-cuda's flash attention shares a key head's queries only on
// such a count (KeyAligner): a prompt read from token 0 in chunks of 2,048
// had it by chance, one read from a shared prefix of 37 tokens had it in no
// chunk, and its attention took 2.6 times as long.
func alignedEnd(P, i, end, n, align int) int {
	if align <= 1 || end >= n {
		return end
	}
	if r := (P + end) % align; r != 0 && end-r > i {
		return end - r
	}
	return end
}
