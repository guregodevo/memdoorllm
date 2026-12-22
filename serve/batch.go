package serve

import (
	"context"
	"errors"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"log"
	"runtime"
	"runtime/debug"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	llm "github.com/guregodevo/memdoorllm"
)

// Batcher is a Generator that decodes several replies together
// (llm.Engine with MEMDOORLLM_PARALLEL above 1 on a Qwen3.5 text model or on
// Inkling 2).
type Batcher interface {
	Slots() int
	BeginChat(msgs []llm.Message, opts llm.Options, onDelta func(string)) (llm.Reply, error)
	StepChats(rs []llm.Reply)
	FinishChat(r llm.Reply) string
}

// batched is the Batcher a request decodes on, nil when it decodes alone.
func (s *Server) batched(req chatRequest, msgs []llm.Message) Batcher {
	b, ok := s.current.(Batcher)
	if !ok || b.Slots() < 2 {
		return nil
	}
	for _, m := range msgs {
		if len(m.Images) > 0 {
			return nil
		}
	}
	return b
}

// pendingChat is a request waiting for, then holding, a slot.
type pendingChat struct {
	ctx     context.Context
	msgs    []llm.Message
	opts    llm.Options
	onDelta func(string)
	reply   string
	err     error
	done    chan struct{}
	// arrived, started, begun, first: when the request was queued, its
	// BeginChat was called and returned, and its first token was streamed,
	// for firstTokenLog.
	arrived, started, begun, first time.Time
	decodingAtStart                int
	// began, if set, is told when the engine starts on the prompt (metrics.go).
	began func()
}

// firstTokenLog (MEMDOORLLM_BATCH_STATS=1) prints, for each request, where the
// time to its first token went: waiting in the queue, BeginChat (the
// prompt's encode and prefill), and from there to the first token streamed
// (the steps it waited for).
var firstTokenLog = envvar.Getenv("MEMDOORLLM_BATCH_STATS") == "1"

// queue holds the requests the batch loop has not started, and whether the
// loop runs. decoding is the number of replies the loop holds, read and
// written on the engine thread only.
type queue struct {
	mu       sync.Mutex
	waiting  []*pendingChat
	running  bool
	decoding int
	// sentBack is how many of the prompts startMany last began went back
	// to the queue (no room): the engine thread's own.
	sentBack int
	// arriving counts the requests whose set-up ran on the engine thread
	// and that have not joined waiting yet (awaitArrivals).
	arriving atomic.Int64
}

// awaitArrivalsOn is MEMDOORLLM_AWAIT_ARRIVALS=1; off unset. On, 8 agents'
// next turns were all begun in one round after the last reply had ended,
// none of their conversations still in the batch's cells: each was read
// alone, 52-57 ms, where off they arrive while the others decode and are
// read in place together, 7 in 131 ms. 8 agents 574-581 -> 478-482 tok/s,
// first token 0.27 -> 0.63 s, against 12 short +0.8% (Inkling 2 Mini, RTX
// 5090, finding 321).
var awaitArrivalsOn = envvar.Getenv("MEMDOORLLM_AWAIT_ARRIVALS") == "1"

// arrivalWait bounds awaitArrivals: a request's goroutine joins the queue
// microseconds after its set-up.
var arrivalWait = 2 * time.Millisecond

// awaitArrivals waits, up to arrivalWait, for the requests whose set-up
// runQueued just ran to join waiting, so the prompts read next include
// them. A request sets itself up on the engine thread and joins the queue
// from its own goroutine after: taken at once, the queue held only those
// that had got there, and 12 prompts sent together were read in passes of
// 1, 2 and 9, each pass every expert's weights again.
func (s *Server) awaitArrivals() {
	if !awaitArrivalsOn || s.batch.arriving.Load() == 0 {
		return
	}
	end := time.Now().Add(arrivalWait)
	for s.batch.arriving.Load() > 0 && time.Now().Before(end) {
		runtime.Gosched()
	}
}

// chatBatched is ChatStream on b: the request joins the batch loop's queue,
// starting the loop if it is not running, and returns its reply once the
// loop has decoded it. ctx done before the request got a slot is ctx.Err().
// began is told when the engine starts on the prompt.
func (s *Server) chatBatched(ctx context.Context, b Batcher, msgs []llm.Message, opts llm.Options, onDelta func(string), began func(), joined ...func()) (string, error) {
	pc := &pendingChat{ctx: ctx, msgs: msgs, opts: opts, onDelta: onDelta, done: make(chan struct{}), arrived: time.Now(), began: began}
	if firstTokenLog && onDelta != nil {
		pc.onDelta = func(d string) {
			if pc.first.IsZero() {
				pc.first = time.Now()
				ms := func(a, b time.Time) float64 { return float64(b.Sub(a).Microseconds()) / 1000 }
				if pc.begun.IsZero() {
					// The first token came inside BeginChat: the prompt's last
					// token read by a forward of its own.
					log.Printf("first token %.0f ms: queued %.0f, then %.0f in BeginChat (%d decoding when it began)",
						ms(pc.arrived, pc.first), ms(pc.arrived, pc.started), ms(pc.started, pc.first), pc.decodingAtStart)
				} else {
					log.Printf("first token %.0f ms: queued %.0f, begin %.0f, then %.0f (%d decoding when it began)",
						ms(pc.arrived, pc.first), ms(pc.arrived, pc.started), ms(pc.started, pc.begun), ms(pc.begun, pc.first), pc.decodingAtStart)
				}
			}
			onDelta(d)
		}
	}
	s.batch.mu.Lock()
	s.batch.waiting = append(s.batch.waiting, pc)
	start := !s.batch.running
	s.batch.running = true
	s.batch.mu.Unlock()
	for _, f := range joined {
		f()
	}
	if start {
		go s.onEngine(func() { s.runBatch(b) })
	}
	<-pc.done
	return pc.reply, pc.err
}

// prefillAll is MEMDOORLLM_PREFILL_ALL=N (runBatch), how many waiting requests
// begin in one round of the loop (1 unset). 20 requests arriving together
// were begun one a round, a decode step between each: the batch changed 20
// times, each change a step not replayed (273 ms at 20 rows of the 27B on
// an RTX 5090) and the first steps decoded few rows. Not every one at once:
// the 27B's 20th prefill beside 19 replies not yet in the batch's stacks
// and pools found no room for 4.2 GB on a 32 GB card; 12 at once fit.
//
// Unset, it is what memdoorllm resolved for the model it opened
// (llm.DefaultPrefillAll: 20 for the Qwen3.5 family on CUDA at 6 streams
// and more), else 1. prefillAll 0 means unset. It was 6 while the 20th
// prefill found no room and while a first token waited for its group's
// first step: the rows of replies that end together now come back at once
// and a stream sends a first token as it comes (findings 147, 149, 150).
var prefillAll = func() int {
	v, set := envvar.Lookup("MEMDOORLLM_PREFILL_ALL")
	if !set {
		return 0
	}
	n, _ := strconv.Atoi(v)
	return max(n, 1)
}()

// startPasses is MEMDOORLLM_START_PASSES: how many times a round begins the
// prompts waiting before its step, on an engine that reads prompts
// together. 1, unset: once, and the prompts that arrived during that read
// wait for the step.
var startPasses = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_START_PASSES"))
	return max(n, 1)
}()

// prefillAllNow is prefillAll, or the default resolved when it is unset.
func prefillAllNow() int {
	if prefillAll > 0 {
		return prefillAll
	}
	return max(llm.DefaultPrefillAll(), 1)
}

// runBatch is the batch loop, on the engine thread. Each round it runs the
// engine calls queued meanwhile (a new request's set-up among them, so it
// can join), starts at most one waiting request, a prefill of its own, then
// decodes one token of every reply in one forward. The replies keep their
// order, so the model keeps their stacked state between rounds. It returns
// when nothing waits and nothing decodes.
func (s *Server) runBatch(b Batcher) {
	var replies []llm.Reply
	var owners []*pendingChat
	var starting *pendingChat
	var startingMany []*pendingChat
	// full is how many replies decoded when a prompt last found no room
	// (0: none did): nothing begins until fewer than that decode.
	full := 0
	defer func() { s.batch.decoding = 0; s.metrics.decoding.Store(0) }()
	if db, ok := b.(interface{ DeviceBytes() (int64, int) }); ok {
		total, n := db.DeviceBytes()
		s.metrics.deviceBytes.Store(total)
		s.metrics.devices.Store(int64(n))
	}
	if sp, ok := b.(interface {
		StepPaths() (paths, notRecorded map[string]int64)
	}); ok {
		read := sp.StepPaths
		s.metrics.stepPaths.Store(&read)
	}
	if mm, ok := b.(interface{ MemoryMetrics() llm.MemoryMetrics }); ok {
		read := mm.MemoryMetrics
		s.metrics.memory.Store(&read)
	}
	defer func() {
		if r := recover(); r != nil {
			s.engineFailed(b, r, append(append(owners, starting), startingMany...))
		}
	}()
	finish := func(i int) {
		pc := owners[i]
		pc.reply = b.FinishChat(replies[i])
		if pc.ctx.Err() != nil {
			pc.err = pc.ctx.Err()
		}
		close(pc.done)
		replies = append(replies[:i], replies[i+1:]...)
		owners = append(owners[:i], owners[i+1:]...)
	}
	for {
		s.batch.decoding = len(replies)
		s.runQueued()
		if len(replies) < b.Slots() && (full == 0 || len(replies) < full) {
			if rb, ok := b.(rowsBatcher); ok && rb.PromptRows() {
				s.awaitArrivals()
				var pcs []*pendingChat
				for len(replies)+len(pcs) < b.Slots() {
					pc := s.nextWaiting(len(replies) == 0 && len(pcs) == 0)
					if pc == nil {
						break
					}
					pcs = append(pcs, pc)
				}
				if len(pcs) > 0 {
					full = 0
					starting = nil
					if !s.startMany(rb, pcs, &replies, &owners, &startingMany) {
						full = len(replies)
					}
					startingMany = nil
					if full == 0 && !s.startArrived(rb, &replies, &owners, &startingMany) {
						full = len(replies)
					}
				} else if len(replies) == 0 {
					return
				}
			} else if pc := s.nextWaiting(len(replies) == 0); pc != nil {
				full = 0
				starting = pc
				if !s.start(b, pc, &replies, &owners) {
					full = len(replies)
				}
				starting = nil
				// MEMDOORLLM_PREFILL_ALL=N: up to N requests waiting that a
				// slot can take start before the next step, so the batch
				// changes once for them, not once a request.
				for n := 1; full == 0 && n < prefillAllNow() && len(replies) < b.Slots(); n++ {
					if sf, ok := b.(interface{ StackFirst() bool }); ok && sf.StackFirst() {
						break // a step first: it stacks the rows the prompts waiting join
					}
					pc := s.nextWaiting(false)
					if pc == nil {
						break
					}
					starting = pc
					if !s.start(b, pc, &replies, &owners) {
						full = len(replies)
					}
					starting = nil
				}
			} else if len(replies) == 0 {
				return
			}
		}
		if len(replies) == 0 {
			continue
		}
		s.metrics.decoding.Store(int64(len(replies)))
		stepped := time.Now()
		b.StepChats(replies)
		s.metrics.stepped(len(replies), time.Since(stepped))
		if kv, ok := b.(interface{ KVBlocks() (int, int) }); ok {
			s.metrics.kvBlocks(kv.KVBlocks())
		}
		for i := len(replies) - 1; i >= 0; i-- {
			if replies[i].Done() {
				finish(i)
			}
		}
	}
}

// rowsBatcher is a Batcher that begins several requests at once, reading
// the prompts it can in one forward (llm.Engine.BeginChats), when
// PromptRows reports it does.
type rowsBatcher interface {
	Batcher
	PromptRows() bool
	BeginChats(reqs []llm.ChatRequest) ([]llm.Reply, []error)
}

// startMany is start for several requests begun at once (rowsBatcher): every
// request a free slot takes, as vLLM schedules every waiting prompt that
// fits a step. The requests that found no room, and those after them, go
// back to the front of the queue in order, and startMany returns false,
// when replies decode; when none does, the first is begun alone (start).
func (s *Server) startMany(b rowsBatcher, pcs []*pendingChat, replies *[]llm.Reply, owners *[]*pendingChat, starting *[]*pendingChat) bool {
	*starting = pcs
	reqs := make([]llm.ChatRequest, len(pcs))
	for i, pc := range pcs {
		pc.started, pc.decodingAtStart = time.Now(), len(*replies)
		if pc.began != nil {
			pc.began()
		}
		reqs[i] = llm.ChatRequest{Msgs: pc.msgs, Opts: pc.opts, OnDelta: pc.onDelta}
	}
	if h, ok := b.(interface{ PromptsWaiting(int) }); ok {
		s.batch.mu.Lock()
		n := len(s.batch.waiting) + len(pcs)
		s.batch.mu.Unlock()
		h.PromptsWaiting(n)
	}
	rs, errs := b.BeginChats(reqs)
	var back []*pendingChat
	untilStep := false // the first prompt with no room has room after the next step
	readOn := true     // every prompt sent back was read in part (llm.ErrReadOn)
	for i, pc := range pcs {
		pc.begun = time.Now()
		r, err := rs[i], errs[i]
		if len(back) == 0 && errors.Is(err, llm.ErrNoRoomUntilStep) {
			untilStep = true
		}
		if (errors.Is(err, llm.ErrNotBegun) || errors.Is(err, llm.ErrNoRoom)) && !errors.Is(err, llm.ErrReadOn) {
			readOn = false
		}
		switch {
		case errors.Is(err, llm.ErrNotBegun) || errors.Is(err, llm.ErrNoRoom):
			back = append(back, pc)
			continue
		case err != nil:
			pc.err = err
		case r == nil:
			pc.err = context.Canceled // cancelled during the prefill
			if e := pc.ctx.Err(); e != nil {
				pc.err = e
			}
		case r.Done():
			pc.reply = b.FinishChat(r)
		default:
			*replies = append(*replies, r)
			*owners = append(*owners, pc)
			continue
		}
		close(pc.done)
	}
	*starting = nil // each one answered, decoding, or going back to the queue
	s.batch.sentBack = len(back)
	if len(back) == 0 {
		return true
	}
	if readOn {
		// Read in part: first in line again, read on at the next round
		// with whatever arrived since, after a step of the replies
		// decoding if any (MEMDOORLLM_PROMPT_ROUNDS).
		s.batch.mu.Lock()
		s.batch.waiting = append(back, s.batch.waiting...)
		s.batch.mu.Unlock()
		return true
	}
	if len(*replies) == 0 {
		// Nothing decodes for them to wait on: the first is begun alone,
		// and answered with no room if it finds none alone either.
		s.batch.mu.Lock()
		s.batch.waiting = append(back[1:], s.batch.waiting...)
		s.batch.mu.Unlock()
		*starting = back[:1]
		return s.start(b, back[0], replies, owners)
	}
	if untilStep {
		s.logf("%d prompts found no room until the next step pools %d replies", len(back), len(*replies))
	} else {
		s.logf("%d prompts found no room; they wait for one of %d replies to end", len(back), len(*replies))
	}
	s.batch.mu.Lock()
	s.batch.waiting = append(back, s.batch.waiting...)
	s.batch.mu.Unlock()
	return untilStep // a step pools the replies begun, and they begin after
}

// startArrived begins the prompts that arrived while startMany read the
// ones before them, before the round's step, up to startPasses - 1 times
// (MEMDOORLLM_START_PASSES): the step then stacks the rows of a burst once,
// not once for the prompts that were first in the queue and again for the
// rest (finding 243). A prompt sent back for room waits for the step, as
// before. False when a prompt found no room and waits for a reply to end
// (startMany).
func (s *Server) startArrived(b rowsBatcher, replies *[]llm.Reply, owners *[]*pendingChat, starting *[]*pendingChat) bool {
	for pass := 1; pass < startPasses && s.batch.sentBack == 0 && len(*replies) < b.Slots(); pass++ {
		s.runQueued()
		s.awaitArrivals()
		var more []*pendingChat
		for len(*replies)+len(more) < b.Slots() {
			pc := s.nextWaiting(false)
			if pc == nil {
				break
			}
			more = append(more, pc)
		}
		if len(more) == 0 {
			return true
		}
		ok := s.startMany(b, more, replies, owners, starting)
		*starting = nil
		if !ok {
			return false
		}
	}
	return true
}

// engineFailed answers the requests an engine call failed under (a panic:
// out of device memory) with the error, drops what the engine's sessions
// hold, and starts the loop again for the requests still waiting: the
// server stays up. Runs on the engine thread.
func (s *Server) engineFailed(b Batcher, r any, hit []*pendingChat) {
	s.logf("engine failed: %v\n%s", r, debug.Stack())
	err := fmt.Errorf("the engine failed: %v", r)
	for _, pc := range hit {
		if pc != nil {
			pc.err = err
			close(pc.done)
		}
	}
	s.resetEngine(b)
	s.batch.mu.Lock()
	s.batch.running = len(s.batch.waiting) > 0
	again := s.batch.running
	s.batch.mu.Unlock()
	if again {
		go s.onEngine(func() { s.runBatch(b) })
	}
}

// resetEngine drops what g's sessions hold, when g can (llm.Engine): their
// caches may hold a prefill or a step that never ended.
func (s *Server) resetEngine(g any) {
	r, ok := g.(interface{ ResetSessions() })
	if !ok {
		return
	}
	defer func() {
		if p := recover(); p != nil {
			s.logf("engine reset failed: %v", p)
		}
	}()
	r.ResetSessions()
}

// runQueued runs the engine calls waiting for the thread, without waiting
// for one.
func (s *Server) runQueued() {
	for {
		select {
		case f := <-s.work:
			f()
		default:
			return
		}
	}
}

// nextWaiting takes the first waiting request whose client is still there;
// the others are answered with their ctx's error. With none waiting and last
// set (nothing decodes), the loop is marked stopped under the same lock, so a
// request that arrives after starts a new loop.
func (s *Server) nextWaiting(last bool) *pendingChat {
	s.batch.mu.Lock()
	defer s.batch.mu.Unlock()
	for len(s.batch.waiting) > 0 {
		pc := s.batch.waiting[0]
		s.batch.waiting = s.batch.waiting[1:]
		if err := pc.ctx.Err(); err != nil {
			pc.err = err
			close(pc.done)
			continue
		}
		return pc
	}
	if last {
		s.batch.running = false
	}
	return nil
}

// start prefills pc on a slot and adds its reply at the end of the batch.
// A prompt the device had no room for while other replies decode goes back
// to the front of the queue, and start returns false: it begins again once
// one of them ends. Alone, it is answered with llm.ErrNoRoom.
func (s *Server) start(b Batcher, pc *pendingChat, replies *[]llm.Reply, owners *[]*pendingChat) bool {
	pc.started, pc.decodingAtStart = time.Now(), len(*replies)
	if pc.began != nil {
		pc.began()
	}
	if h, ok := b.(interface{ PromptsWaiting(int) }); ok {
		s.batch.mu.Lock()
		n := len(s.batch.waiting)
		s.batch.mu.Unlock()
		h.PromptsWaiting(n)
	}
	r, err := b.BeginChat(pc.msgs, pc.opts, pc.onDelta)
	pc.begun = time.Now()
	switch {
	case errors.Is(err, llm.ErrNoRoom) && len(*replies) > 0:
		untilStep := errors.Is(err, llm.ErrNoRoomUntilStep)
		if untilStep {
			s.logf("%v; it waits for the next step", err)
		} else {
			s.logf("%v; it waits for one of %d replies to end", err, len(*replies))
		}
		s.batch.mu.Lock()
		s.batch.waiting = append([]*pendingChat{pc}, s.batch.waiting...)
		s.batch.mu.Unlock()
		return untilStep // a step pools the replies begun, and it begins after
	case err != nil:
		pc.err = err
	case r == nil:
		pc.err = context.Canceled // cancelled during the prefill
		if e := pc.ctx.Err(); e != nil {
			pc.err = e
		}
	case r.Done():
		pc.reply = b.FinishChat(r)
	default:
		*replies = append(*replies, r)
		*owners = append(*owners, pc)
		return true
	}
	close(pc.done)
	return true
}
