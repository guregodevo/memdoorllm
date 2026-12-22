package serve

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/guregodevo/memdoorllm"
)

// failingBatcher is a fakeBatcher whose engine calls panic, as a ggml
// flush with no room on the device does, for the reply whose last
// message says so: "fail the prefill" in BeginChat, "fail the step" in
// StepChats. It counts ResetSessions.
type failingBatcher struct {
	fakeBatcher
	resets atomic.Int32
}

func (f *failingBatcher) BeginChat(msgs []llm.Message, opts llm.Options, onDelta func(string)) (llm.Reply, error) {
	if msgs[len(msgs)-1].Content == "fail the prefill" {
		panic("ggml: no room on the device for a batch of 32 results")
	}
	return f.fakeBatcher.BeginChat(msgs, opts, onDelta)
}

func (f *failingBatcher) StepChats(rs []llm.Reply) {
	for _, r := range rs {
		if strings.Join(r.(*fakeReply).words, " ") == "reply to fail the step" {
			panic("ggml: no room on the device for a batch of 2599 results")
		}
	}
	f.fakeBatcher.StepChats(rs)
}

func (f *failingBatcher) ResetSessions() { f.resets.Add(1) }

// decoding is whether a step has run.
func (f *failingBatcher) decoding() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.largest > 0
}

func newFailingServer(t *testing.T, eng *failingBatcher) string {
	t.Helper()
	installFake(t, "Qwen3-8B-4bit", 40960)
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = func(string, ...any) {}
	return serveFor(t, s)
}

// serveFor serves s; net/http's own log of a handler's panic is dropped.
func serveFor(t *testing.T, s *Server) string {
	t.Helper()
	srv := httptest.NewUnstartedServer(s.Handler())
	srv.Config.ErrorLog = log.New(io.Discard, "", 0)
	srv.Start()
	t.Cleanup(srv.Close)
	return srv.URL
}

func ask(t *testing.T, url, content string, stream bool) (int, string) {
	t.Helper()
	st := ""
	if stream {
		st = `"stream":true,`
	}
	resp, err := http.Post(url+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"Qwen3-8B-4bit",`+st+`"messages":[{"role":"user","content":"`+content+`"}]}`))
	if err != nil {
		return 0, err.Error()
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b)
}

// AN ENGINE FAILURE FAILS ITS REQUESTS, AND THE SERVER GOES ON.
//
// A batched prefill that panics answers its request with a 500 and the
// reason; the sessions are reset once, and the next request is answered.
func TestAFailedPrefillAnswersAnErrorAndTheServerGoesOn(t *testing.T) {
	eng := &failingBatcher{fakeBatcher: fakeBatcher{slots: 4}}
	url := newFailingServer(t, eng)
	code, body := ask(t, url, "fail the prefill", false)
	if code != http.StatusInternalServerError || !strings.Contains(body, "no room on the device") {
		t.Fatalf("failed prefill: %d %s, want a 500 naming the failure", code, body)
	}
	if code, body = ask(t, url, "hello", false); code != http.StatusOK || !strings.Contains(body, "reply to hello") {
		t.Fatalf("next request: %d %s", code, body)
	}
	if n := eng.resets.Load(); n != 1 {
		t.Errorf("sessions reset %d times, want 1", n)
	}
}

// A step that panics fails every reply in it, streamed or not: a stream
// ends with an error event and no [DONE]. Requests after are answered.
func TestAFailedStepFailsEveryReplyInItAndTheServerGoesOn(t *testing.T) {
	eng := &failingBatcher{fakeBatcher: fakeBatcher{slots: 4}}
	url := newFailingServer(t, eng)
	var codes [2]int
	var bodies [2]string
	streamed := make(chan struct{})
	go func() {
		defer close(streamed)
		codes[1], bodies[1] = ask(t, url, "a long question"+strings.Repeat(" and more", 200), true)
	}()
	for !eng.decoding() {
		time.Sleep(time.Millisecond)
	}
	codes[0], bodies[0] = ask(t, url, "fail the step", false)
	<-streamed
	if codes[0] != http.StatusInternalServerError || !strings.Contains(bodies[0], "no room on the device") {
		t.Errorf("failing reply: %d %s", codes[0], bodies[0])
	}
	if strings.Contains(bodies[1], "[DONE]") {
		t.Errorf("the stream decoded with it ended as done: %s", bodies[1])
	}
	if !strings.Contains(bodies[1], "no room on the device") {
		t.Errorf("the stream decoded with it has no error event: %s", bodies[1])
	}
	if code, body := ask(t, url, "hello", false); code != http.StatusOK || !strings.Contains(body, "reply to hello") {
		t.Fatalf("next request: %d %s", code, body)
	}
	if eng.resets.Load() < 1 {
		t.Error("sessions not reset")
	}
}

// panickingEngine is a one-at-a-time engine whose generation panics once.
type panickingEngine struct {
	fakeEngine
	panics atomic.Int32
	resets atomic.Int32
}

func (p *panickingEngine) ChatStream(msgs []llm.Message, opts llm.Options, onDelta func(string)) string {
	if p.panics.Add(1) == 1 {
		panic("ggml: no room on the device")
	}
	return p.fakeEngine.ChatStream(msgs, opts, onDelta)
}

func (p *panickingEngine) ResetSessions() { p.resets.Add(1) }

// One at a time (no slots), a generation that panics ends its request; the
// sessions are reset and the engine thread answers the next request. The
// log has the panic's own stack, which names the engine's function: raised
// again on the request's goroutine, it showed only the server's.
func TestAFailedGenerationEndsItsRequestAndTheServerGoesOn(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &panickingEngine{fakeEngine: fakeEngine{reply: "fine"}}
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	var logged strings.Builder
	var mu sync.Mutex
	s.logf = func(f string, a ...any) { mu.Lock(); fmt.Fprintf(&logged, f, a...); mu.Unlock() }
	url := serveFor(t, s)
	defer func() {
		mu.Lock()
		defer mu.Unlock()
		if !strings.Contains(logged.String(), "engine panic") || !strings.Contains(logged.String(), "panickingEngine") {
			t.Errorf("the log does not name where the panic began:\n%s", logged.String())
		}
	}()
	if code, _ := ask(t, url, "first", false); code == http.StatusOK {
		t.Fatal("the failed generation answered 200")
	}
	if code, body := ask(t, url, "second", false); code != http.StatusOK || !strings.Contains(body, "fine") {
		t.Fatalf("next request: %d %s", code, body)
	}
	if n := eng.resets.Load(); n != 1 {
		t.Errorf("sessions reset %d times, want 1", n)
	}
}

// roomBatcher is a fakeBatcher whose device has no room for the prompt
// "needs room" while another reply decodes, and none ever for "never fits":
// BeginChat answers llm.ErrNoRoom, as the engine does once it has dropped
// the prompt's slot.
type roomBatcher struct {
	fakeBatcher
	decodingNow atomic.Int32
	refused     atomic.Int32
	resets      atomic.Int32
	steps       atomic.Int32
}

func (f *roomBatcher) BeginChat(msgs []llm.Message, opts llm.Options, onDelta func(string)) (llm.Reply, error) {
	switch last := msgs[len(msgs)-1].Content; {
	case last == "never fits", last == "needs room" && f.decodingNow.Load() > 0:
		f.refused.Add(1)
		return nil, fmt.Errorf("%w: ggml: no room on the device for a batch of 1815 results", llm.ErrNoRoom)
	case last == "after a step" && f.steps.Load() == 0:
		f.refused.Add(1)
		return nil, fmt.Errorf("%w: pools of 40 rows", llm.ErrNoRoomUntilStep)
	}
	return f.fakeBatcher.BeginChat(msgs, opts, onDelta)
}

func (f *roomBatcher) StepChats(rs []llm.Reply) {
	f.steps.Add(1)
	f.fakeBatcher.StepChats(rs)
	n := int32(0)
	for _, r := range rs {
		if !r.Done() {
			n++
		}
	}
	f.decodingNow.Store(n)
}

func (f *roomBatcher) ResetSessions() { f.resets.Add(1) }

// A PROMPT WITH NO ROOM BESIDE THE REPLIES DECODING WAITS FOR ONE TO END.
//
// The replies decoding are not failed and no session is reset: the prompt
// goes back to the front of the queue and begins once the reply beside it
// has ended (#141: one prefill out of room failed three agents' replies).
func TestAPromptWithNoRoomWaitsForAReplyToEnd(t *testing.T) {
	eng := &roomBatcher{fakeBatcher: fakeBatcher{slots: 4}}
	installFake(t, "Qwen3-8B-4bit", 40960)
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = func(string, ...any) {}
	url := serveFor(t, s)
	var long string
	streamed := make(chan struct{})
	go func() {
		defer close(streamed)
		_, long = ask(t, url, "a long question"+strings.Repeat(" and more", 400), true)
	}()
	for eng.decodingNow.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	code, body := ask(t, url, "needs room", false)
	<-streamed
	if code != http.StatusOK || !strings.Contains(body, "reply to needs room") {
		t.Fatalf("the prompt with no room: %d %s, want its reply once the other ended", code, body)
	}
	if !strings.Contains(long, "[DONE]") || strings.Contains(long, "no room") {
		t.Errorf("the reply decoding beside it did not end as done: %s", long[max(0, len(long)-300):])
	}
	if eng.refused.Load() < 1 {
		t.Error("the prompt was never refused: the test did not put it beside a reply")
	}
	if n := eng.resets.Load(); n != 0 {
		t.Errorf("sessions reset %d times, want 0", n)
	}
}

// A PROMPT WITH NO ROOM EVEN ALONE IS ANSWERED 503, WITH RETRY-AFTER.
func TestAPromptWithNoRoomAloneIsAnswered503(t *testing.T) {
	eng := &roomBatcher{fakeBatcher: fakeBatcher{slots: 4}}
	installFake(t, "Qwen3-8B-4bit", 40960)
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = func(string, ...any) {}
	url := serveFor(t, s)
	resp, err := http.Post(url+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"never fits"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusServiceUnavailable || resp.Header.Get("Retry-After") == "" || !strings.Contains(string(b), "no room") {
		t.Fatalf("%d, Retry-After %q, %s; want a 503 with Retry-After naming the reason", resp.StatusCode, resp.Header.Get("Retry-After"), b)
	}
	if code, body := ask(t, url, "hello", false); code != http.StatusOK || !strings.Contains(body, "reply to hello") {
		t.Fatalf("next request: %d %s", code, body)
	}
}

// rowsRoomBatcher is a roomBatcher that begins several requests at once
// (rowsBatcher), as llm.Engine.BeginChats does: in order, and after one that
// finds no room the rest are llm.ErrNotBegun.
type rowsRoomBatcher struct {
	roomBatcher
	calls [][]string // the requests of each BeginChats call
}

func (f *rowsRoomBatcher) PromptRows() bool { return true }

func (f *rowsRoomBatcher) BeginChats(reqs []llm.ChatRequest) ([]llm.Reply, []error) {
	var call []string
	rs, errs := make([]llm.Reply, len(reqs)), make([]error, len(reqs))
	for i, r := range reqs {
		call = append(call, r.Msgs[len(r.Msgs)-1].Content)
		if rs[i], errs[i] = f.roomBatcher.BeginChat(r.Msgs, r.Opts, r.OnDelta); errs[i] != nil {
			for j := i + 1; j < len(reqs); j++ {
				errs[j] = llm.ErrNotBegun
			}
			break
		}
	}
	f.calls = append(f.calls, call)
	return rs, errs
}

// A PROMPT WITH NO ROOM UNTIL THE NEXT STEP WAITS FOR THAT STEP.
//
// Before the first step the replies begun hold caches of their own beside
// the pools the step makes (llm.ErrNoRoomUntilStep): the prompt goes back to
// the front of the queue, and the server does not wait for a reply to end,
// begun alone or with others.
func TestAPromptWithNoRoomUntilTheNextStepWaitsForThatStep(t *testing.T) {
	eng := &rowsRoomBatcher{roomBatcher: roomBatcher{fakeBatcher: fakeBatcher{slots: 8}}}
	s := &Server{logf: func(string, ...any) {}, metrics: newMetrics()}
	pending := func(q string) *pendingChat {
		return &pendingChat{ctx: context.Background(), msgs: []llm.Message{{Role: "user", Content: q}}, done: make(chan struct{})}
	}
	var replies []llm.Reply
	var owners, starting []*pendingChat
	pcs := []*pendingChat{pending("first"), pending("after a step"), pending("third")}
	if !s.startMany(eng, pcs, &replies, &owners, &starting) {
		t.Error("startMany waits for a reply to end, want the next step")
	}
	if len(replies) != 1 || len(s.batch.waiting) != 2 || s.batch.waiting[0] != pcs[1] {
		t.Errorf("%d replies and %d waiting, want the first begun and the other two at the front", len(replies), len(s.batch.waiting))
	}
	pc := s.batch.waiting[0]
	s.batch.waiting = s.batch.waiting[1:]
	if !s.start(eng, pc, &replies, &owners) {
		t.Error("start waits for a reply to end, want the next step")
	}
	eng.StepChats(replies)
	pcs, s.batch.waiting = s.batch.waiting, nil
	if !s.startMany(eng, pcs, &replies, &owners, &starting) || len(replies) != 3 {
		t.Errorf("after the step: %d replies, want 3", len(replies))
	}
}

// REQUESTS BEGUN TOGETHER: ONE WITH NO ROOM WAITS IN ITS PLACE.
//
// Four requests begun in one call (startMany) beside a reply decoding: the
// second finds no room, and it and the two behind it go back to the front
// of the queue in order, ahead of the one waiting already; the first
// decodes. With no reply decoding, the first of those begins alone, and one
// that never fits is answered with no room.
func TestRequestsBegunTogetherOneWithNoRoomWaitsInItsPlace(t *testing.T) {
	eng := &rowsRoomBatcher{roomBatcher: roomBatcher{fakeBatcher: fakeBatcher{slots: 8}}}
	eng.decodingNow.Store(1)
	s := &Server{logf: func(string, ...any) {}, metrics: newMetrics()}
	pending := func(q string) *pendingChat {
		return &pendingChat{ctx: context.Background(), msgs: []llm.Message{{Role: "user", Content: q}}, done: make(chan struct{})}
	}
	decoding, _ := eng.BeginChat([]llm.Message{{Role: "user", Content: "a long question"}}, llm.Options{}, nil)
	replies, owners := []llm.Reply{decoding}, []*pendingChat{pending("a long question")}
	s.batch.waiting = []*pendingChat{pending("fifth")}
	var starting []*pendingChat
	pcs := []*pendingChat{pending("first"), pending("needs room"), pending("third"), pending("fourth")}
	if s.startMany(eng, pcs, &replies, &owners, &starting) {
		t.Error("startMany reported every request begun")
	}
	if len(replies) != 2 || owners[1] != pcs[0] {
		t.Errorf("%d replies decode, want the one decoding and the first", len(replies))
	}
	var queue []string
	for _, pc := range s.batch.waiting {
		queue = append(queue, pc.msgs[0].Content)
	}
	if want := "[needs room third fourth fifth]"; fmt.Sprint(queue) != want {
		t.Errorf("the queue %v, want %s", queue, want)
	}
	if starting != nil {
		t.Errorf("%d requests left as starting: a failure now would answer them twice", len(starting))
	}
	for _, pc := range pcs[1:] {
		select {
		case <-pc.done:
			t.Errorf("request %q answered: %v", pc.msgs[0].Content, pc.err)
		default:
		}
	}

	eng.decodingNow.Store(0)
	replies, owners = nil, nil
	pcs, s.batch.waiting = s.batch.waiting[:2], s.batch.waiting[2:]
	pcs[0].msgs[0].Content = "never fits"
	if !s.startMany(eng, pcs, &replies, &owners, &starting) || len(replies) != 0 {
		t.Errorf("with nothing decoding: %d replies, want the prompt that never fits begun alone and answered", len(replies))
	}
	if len(s.batch.waiting) != 3 || s.batch.waiting[0] != pcs[1] {
		t.Errorf("with nothing decoding: %d waiting, want the one behind the prompt that never fits first of 3", len(s.batch.waiting))
	}
	<-pcs[0].done
	if !errors.Is(pcs[0].err, llm.ErrNoRoom) {
		t.Errorf("the prompt that never fits: %v, want no room", pcs[0].err)
	}
}

// readOnBatcher is a rowsRoomBatcher whose prompts are read in rounds
// (MEMDOORLLM_PROMPT_ROUNDS): a request is read in part, llm.ErrReadOn, the
// first rounds times it is given, and begun at the next.
type readOnBatcher struct {
	rowsRoomBatcher
	rounds int
	seen   map[string]int
}

func (f *readOnBatcher) BeginChats(reqs []llm.ChatRequest) ([]llm.Reply, []error) {
	var call []string
	rs, errs := make([]llm.Reply, len(reqs)), make([]error, len(reqs))
	for i, r := range reqs {
		q := r.Msgs[len(r.Msgs)-1].Content
		call = append(call, q)
		if f.seen[q]++; f.seen[q] <= f.rounds {
			errs[i] = fmt.Errorf("%w: round %d", llm.ErrReadOn, f.seen[q])
			continue
		}
		rs[i], errs[i] = f.roomBatcher.BeginChat(r.Msgs, r.Opts, r.OnDelta)
	}
	f.calls = append(f.calls, call)
	return rs, errs
}

// A PROMPT READ IN PART IS READ ON WITH WHAT ARRIVED SINCE.
//
// With nothing decoding, a prompt read in part (llm.ErrReadOn) goes back to
// the front of the queue and the next call reads it on, with a request that
// came meanwhile: it is not begun alone, read whole, as a prompt with no
// room is when nothing decodes.
func TestAPromptReadInPartIsReadOnWithWhatArrivedSince(t *testing.T) {
	eng := &readOnBatcher{rowsRoomBatcher: rowsRoomBatcher{roomBatcher: roomBatcher{fakeBatcher: fakeBatcher{slots: 8}}}, rounds: 2, seen: map[string]int{}}
	s := &Server{logf: func(string, ...any) {}, metrics: newMetrics()}
	pending := func(q string) *pendingChat {
		return &pendingChat{ctx: context.Background(), msgs: []llm.Message{{Role: "user", Content: q}}, done: make(chan struct{})}
	}
	var replies []llm.Reply
	var owners, starting []*pendingChat
	first := pending("first")
	if !s.startMany(eng, []*pendingChat{first}, &replies, &owners, &starting) {
		t.Error("startMany waits for a reply to end, want the next round")
	}
	if len(replies) != 0 || len(s.batch.waiting) != 1 || s.batch.waiting[0] != first || len(eng.calls) != 1 {
		t.Fatalf("%d replies, %d waiting, %d calls: want the first back at the front, not begun alone", len(replies), len(s.batch.waiting), len(eng.calls))
	}
	second := pending("arrived")
	pcs := []*pendingChat{s.batch.waiting[0], second}
	s.batch.waiting = nil
	s.startMany(eng, pcs, &replies, &owners, &starting)
	pcs, s.batch.waiting = s.batch.waiting, nil
	if fmt.Sprint(eng.calls[1]) != "[first arrived]" || len(pcs) != 2 {
		t.Fatalf("second round %v, %d back; want both read on together", eng.calls[1], len(pcs))
	}
	s.startMany(eng, pcs, &replies, &owners, &starting)
	pcs, s.batch.waiting = s.batch.waiting, nil
	s.startMany(eng, pcs, &replies, &owners, &starting)
	if len(replies) != 2 || len(s.batch.waiting) != 0 {
		t.Errorf("%d replies and %d waiting after the rounds, want both begun", len(replies), len(s.batch.waiting))
	}
}
