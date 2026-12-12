package serve

import (
	"context"
	"testing"

	llm "github.com/guregodevo/memdoorllm"
)

// arrivingBatcher is a rowsRoomBatcher during whose first BeginChats one
// more request joins the server's queue, as a burst's later requests do
// while the first are read.
type arrivingBatcher struct {
	rowsRoomBatcher
	arrive func()
}

func (f *arrivingBatcher) BeginChats(reqs []llm.ChatRequest) ([]llm.Reply, []error) {
	if f.arrive != nil {
		f.arrive()
		f.arrive = nil
	}
	return f.rowsRoomBatcher.BeginChats(reqs)
}

// A PROMPT THAT ARRIVED DURING A READ BEGINS BEFORE THE STEP.
//
// MEMDOORLLM_START_PASSES=2: two prompts begin, a third joins the queue
// while they are read, and it begins in a second call before any step.
// Unset (1), it waits in the queue for the round after the step. A prompt
// sent back for room ends the passes: it waits for the step.
func TestAPromptThatArrivedDuringAReadBeginsBeforeTheStep(t *testing.T) {
	pending := func(q string) *pendingChat {
		return &pendingChat{ctx: context.Background(), msgs: []llm.Message{{Role: "user", Content: q}}, done: make(chan struct{})}
	}
	run := func(passes int, late string) (*arrivingBatcher, *Server, int) {
		old := startPasses
		startPasses = passes
		defer func() { startPasses = old }()
		eng := &arrivingBatcher{rowsRoomBatcher: rowsRoomBatcher{roomBatcher: roomBatcher{fakeBatcher: fakeBatcher{slots: 8}}}}
		s := &Server{logf: func(string, ...any) {}, metrics: newMetrics()}
		eng.arrive = func() {
			s.batch.mu.Lock()
			s.batch.waiting = append(s.batch.waiting, pending(late))
			s.batch.mu.Unlock()
		}
		var replies []llm.Reply
		var owners, starting []*pendingChat
		if !s.startMany(eng, []*pendingChat{pending("first"), pending("second")}, &replies, &owners, &starting) {
			t.Fatal("the first two did not begin")
		}
		if !s.startArrived(eng, &replies, &owners, &starting) {
			t.Error("startArrived waits for a reply to end")
		}
		return eng, s, len(replies)
	}
	if eng, s, n := run(2, "third"); n != 3 || len(eng.calls) != 2 || len(s.batch.waiting) != 0 {
		t.Errorf("2 passes: %d replies in %d calls, %d waiting; want 3 in 2 and none waiting", n, len(eng.calls), len(s.batch.waiting))
	}
	if eng, s, n := run(1, "third"); n != 2 || len(eng.calls) != 1 || len(s.batch.waiting) != 1 {
		t.Errorf("1 pass: %d replies in %d calls, %d waiting; want 2 in 1 and the third waiting", n, len(eng.calls), len(s.batch.waiting))
	}
	if eng, s, n := run(4, "after a step"); n != 2 || len(eng.calls) != 2 || len(s.batch.waiting) != 1 {
		t.Errorf("a prompt with no room until the step: %d replies in %d calls, %d waiting; want 2 in 2, tried once, and it waiting", n, len(eng.calls), len(s.batch.waiting))
	}
}
