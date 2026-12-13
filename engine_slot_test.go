package llm

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

func seq(from, n int) []int32 {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(from + i)
	}
	return ids
}

// slotsOf is an engine whose slots hold convs, each begun with a prompt of
// first tokens (0: the slot holds nothing), used in their order.
func slotsOf(convs [][]int32, first []int) *Engine {
	e := &Engine{slotBusy: make([]bool, len(convs)), slotUsed: make([]int, len(convs)), slotFirst: first}
	for i, c := range convs {
		e.slots = append(e.slots, &qwen.Session{IDs: c})
		if len(c) > 0 {
			e.slotClock++
			e.slotUsed[i] = e.slotClock
		}
	}
	return e
}

// Two agents share a system prompt of 80 tokens. Agent B's prompt took agent
// A's free slot for the 80 tokens it shares, an empty slot beside it, and
// wrote over A's conversation: A's next call read it all again and took
// B's slot the same way.
func TestAPromptOfAnotherConversationLeavesTheSlotOfTheFirst(t *testing.T) {
	system := seq(0, 80)
	a := append(append([]int32{}, system...), seq(1000, 40)...) // A's prompt, 100, and its reply, 20
	b := append(append([]int32{}, system...), seq(2000, 20)...)
	e := slotsOf([][]int32{a, nil, nil}, []int{100, 0, 0})
	if got := e.pickSlot(b); got != 1 {
		t.Fatalf("another conversation sharing the system prompt: slot %d, want the empty slot 1", got)
	}
}

func TestAConversationStaysOnItsSlot(t *testing.T) {
	system := seq(0, 80)
	a := append(append([]int32{}, system...), seq(1000, 40)...)
	other := append(append([]int32{}, system...), seq(3000, 60)...)
	e := slotsOf([][]int32{other, a, nil}, []int{140, 100, 0})
	for name, prompt := range map[string][]int32{
		"its next turn":      append(append([]int32{}, a...), seq(5000, 30)...),
		"its reply again":    a[:100],
		"its turn rewritten": append(append([]int32{}, a[:100]...), seq(6000, 10)...),
	} {
		if got := e.pickSlot(prompt); got != 1 {
			t.Errorf("%s: slot %d, want its slot 1", name, got)
		}
	}
}

// With no empty slot the least recently used conversation goes, not the one
// sharing most.
func TestWithNoEmptySlotTheLeastRecentlyUsedGoes(t *testing.T) {
	system := seq(0, 80)
	old := seq(9000, 50) // shares nothing
	a := append(append([]int32{}, system...), seq(1000, 40)...)
	e := slotsOf([][]int32{old, a}, []int{50, 100})
	b := append(append([]int32{}, system...), seq(2000, 20)...)
	if got := e.pickSlot(b); got != 0 {
		t.Fatalf("slot %d, want the least recently used slot 0", got)
	}
	e.slotBusy[0] = true
	if got := e.pickSlot(b); got != 1 {
		t.Fatalf("the only free slot: %d, want 1", got)
	}
	e.slotBusy[1] = true
	if got := e.pickSlot(b); got != -1 {
		t.Fatalf("every slot busy: %d, want -1", got)
	}
}

type heldTensor []int

func (h *heldTensor) Shape() []int { return *h }

// oneCache is a cache of one tensor, a row of a stack or its own.
type oneCache struct {
	t    *heldTensor
	lent bool
	host engine.HostCopy // while parked
	was  *heldTensor
}

func (c *oneCache) Len() int                     { return 1 }
func (c *oneCache) CanTruncate(int) bool         { return true }
func (c *oneCache) Truncate(engine.Backend, int) {}
func (c *oneCache) Mark()                        {}
func (c *oneCache) Forget(int)                   {}
func (c *oneCache) Tensors() []engine.Tensor {
	if c.t == nil {
		return nil
	}
	return []engine.Tensor{c.t}
}
func (c *oneCache) Lent() bool { return c.lent }

// Park moves the cache's tensor to host memory, unless it is a view
// (qwen.Parker).
func (c *oneCache) Park(keep func(engine.Tensor) engine.HostCopy) ([]engine.Tensor, bool) {
	h := keep(c.t)
	if h == nil {
		return nil, false
	}
	c.host, c.was = h, c.t
	c.t = nil
	return []engine.Tensor{c.was}, true
}
func (c *oneCache) Unpark(engine.Backend) { c.t, c.host = c.was, nil }
func (c *oneCache) ParkedBytes() int {
	if c.host == nil {
		return 0
	}
	return c.host.Size()
}

type hostBytes int

func (h hostBytes) Size() int { return int(h) }

// hostNow is a backend that copies to host memory in the middle of a call
// (engine.HostNower): a tensor's first dimension is its bytes, a negative
// one a tensor it cannot copy.
type hostNow struct{ engine.Backend }

func (hostNow) ToHostNow(t engine.Tensor) engine.HostCopy {
	if n := t.Shape()[0]; n >= 0 {
		return hostBytes(n)
	}
	return nil
}

// A backend out of room is given the least recently used conversation that
// waits for its next call: not a reply decoding, not the slot a prompt is
// read on, not a conversation whose caches are rows of a stack. With none
// left it is given nothing, and the allocation fails as before.
func TestABackendOutOfRoomIsGivenTheLeastRecentlyUsedWaitingConversation(t *testing.T) {
	e := slotsOf([][]int32{seq(0, 10), seq(100, 10), seq(200, 10), seq(300, 10), seq(400, 10)}, []int{5, 5, 5, 5, 5})
	held := make([]*heldTensor, len(e.slots))
	for i, s := range e.slots {
		held[i] = &heldTensor{i}
		s.Caches = []qwen.LayerCache{&oneCache{t: held[i], lent: i == 1}}
	}
	e.slotUsed = []int{1, 2, 3, 4, 5}
	e.slotBusy[0] = true // the oldest decodes
	e.beginning = 2      // a prompt is read on the third
	// Slot 1 is a row of a stack: slot 3 goes, then slot 4, then nothing.
	for _, want := range []int{3, 4} {
		ts := e.giveUpWaiting()
		if len(ts) != 1 || ts[0] != engine.Tensor(held[want]) {
			t.Fatalf("given %v, want the caches of slot %d", ts, want)
		}
		if e.slots[want].Caches != nil || len(e.slots[want].IDs) != 0 || e.slotFirst[want] != 0 {
			t.Fatalf("slot %d still holds its conversation", want)
		}
	}
	if ts := e.giveUpWaiting(); ts != nil {
		t.Fatalf("given %v with no conversation left to give", ts)
	}
	for _, i := range []int{0, 1, 2} {
		if e.slots[i].Caches == nil || len(e.slots[i].IDs) != 10 {
			t.Errorf("slot %d lost its conversation", i)
		}
	}
}

// The conversation a prompt started from is not given up for room while
// that prompt is read: the prompt's keys and values are slices of its own,
// recorded and not computed yet. The next least recently used goes; with
// none, nothing. Once the prompt is read it can go as any other.
func TestTheConversationAPromptStartedFromIsNotGivenUpWhileThePromptIsRead(t *testing.T) {
	e := slotsOf([][]int32{seq(0, 10), seq(100, 10), seq(200, 10)}, []int{5, 5, 5})
	held := make([]*heldTensor, len(e.slots))
	for i, s := range e.slots {
		held[i] = &heldTensor{i}
		s.Caches = []qwen.LayerCache{&oneCache{t: held[i]}}
	}
	e.slotUsed = []int{1, 2, 3}
	e.beginning = 2           // a prompt is read on the third
	e.startsFrom = e.slots[0] // started from the first, the least recently used
	if ts := e.giveUpWaiting(); len(ts) != 1 || ts[0] != engine.Tensor(held[1]) {
		t.Fatalf("given %v, want the caches of slot 1: slot 0 is read by the prompt on slot 2", ts)
	}
	if ts := e.giveUpWaiting(); ts != nil {
		t.Fatalf("given %v, want nothing: only the conversation the prompt started from is left", ts)
	}
	if e.slots[0].Caches == nil || len(e.slots[0].IDs) != 10 || e.slotFirst[0] != 5 {
		t.Fatalf("slot 0 lost its conversation while the prompt that started from it was read")
	}
	e.beginning, e.startsFrom = -1, nil // the prompt is read
	if ts := e.giveUpWaiting(); len(ts) != 1 || ts[0] != engine.Tensor(held[0]) {
		t.Errorf("given %v once the prompt is read, want the caches of slot 0", ts)
	}
}

// A backend that copies to host memory is given the least recently used
// waiting conversation's tensors to free and the conversation stays, in
// host memory: its slot still names it. One whose cache cannot be copied is
// dropped. Past the host budget the least recently used parked conversation
// is dropped.
func TestAWaitingConversationIsMovedToHostMemoryForRoom(t *testing.T) {
	was := parkBudget
	defer func() { parkBudget = was }()
	parkBudget = 250
	e := slotsOf([][]int32{seq(0, 10), seq(100, 10), seq(200, 10), seq(300, 10)}, []int{5, 5, 5, 5})
	e.bk = hostNow{}
	e.beginning = -1
	held := []*heldTensor{{100}, {100}, {-1}, {100}} // the third cannot be copied
	for i, s := range e.slots {
		s.Caches = []qwen.LayerCache{&oneCache{t: held[i]}}
	}
	e.slotUsed = []int{1, 2, 3, 4}
	parked := func(i int) bool { return e.slots[i].Parked() && len(e.slots[i].IDs) == 10 && e.slotFirst[i] == 5 }
	dropped := func(i int) bool { return e.slots[i].Caches == nil && len(e.slots[i].IDs) == 0 && e.slotFirst[i] == 0 }

	for _, i := range []int{0, 1} { // 100 and 200 bytes of 250
		if ts := e.giveUpWaiting(); len(ts) != 1 || ts[0] != engine.Tensor(held[i]) || !parked(i) {
			t.Fatalf("given %v, slot %d parked: %v; want its tensor, the conversation in host memory", ts, i, parked(i))
		}
	}
	if got := e.slots[0].ParkedBytes() + e.slots[1].ParkedBytes(); got != 200 {
		t.Fatalf("%d bytes in host memory, want 200", got)
	}
	// The third cannot be copied: dropped.
	if ts := e.giveUpWaiting(); len(ts) != 1 || ts[0] != engine.Tensor(held[2]) || !dropped(2) {
		t.Fatalf("given %v, slot 2 dropped: %v; want its tensor, the conversation dropped", ts, dropped(2))
	}
	// The fourth is parked, 300 bytes of 250: the least recently used parked one goes.
	if ts := e.giveUpWaiting(); len(ts) != 1 || ts[0] != engine.Tensor(held[3]) || !parked(3) {
		t.Fatalf("given %v, slot 3 parked: %v", ts, parked(3))
	}
	if !dropped(0) || !parked(1) {
		t.Errorf("past the host budget: slot 0 dropped %v, slot 1 parked %v; want both", dropped(0), parked(1))
	}
	if ts := e.giveUpWaiting(); ts != nil {
		t.Errorf("given %v with nothing left on the device", ts)
	}
	// Unparked, a conversation holds its tensor again.
	e.slots[1].Unpark(nil)
	if e.slots[1].Parked() || len(e.slots[1].Caches[0].Tensors()) != 1 {
		t.Errorf("slot 1 after Unpark: parked %v, tensors %v", e.slots[1].Parked(), e.slots[1].Caches[0].Tensors())
	}
}

// failingSweeper is a Sweeper whose first sweeps find no room (or fail
// another way).
type failingSweeper struct {
	sweepCounter
	fail []any // what each sweep panics with, nil for none
}

type sweepCounter struct{ sweeps int }

func (s *sweepCounter) PinAll()                {}
func (s *sweepCounter) Pin(...engine.Tensor)   {}
func (s *sweepCounter) Unpin(...engine.Tensor) {}

func (s *failingSweeper) Sweep() {
	s.sweeps++
	if s.sweeps <= len(s.fail) && s.fail[s.sweeps-1] != nil {
		panic(s.fail[s.sweeps-1])
	}
}

// After a prompt found no room the sweep computes what the prompt recorded,
// and may find no room again: it is made once more, with nothing left to
// compute. A failure of another kind is not hidden.
func TestTheSweepAfterAPromptWithNoRoomIsMadeAgainWhenItFindsNoRoomToo(t *testing.T) {
	ok := &failingSweeper{}
	sweepAfterNoRoom(ok)
	if ok.sweeps != 1 {
		t.Errorf("a sweep with room: %d sweeps, want 1", ok.sweeps)
	}
	full := &failingSweeper{fail: []any{"ggml: no room on the device for a batch of 1235 results, 0 of them held (9093.8 MiB without reuse)"}}
	sweepAfterNoRoom(full)
	if full.sweeps != 2 {
		t.Errorf("a sweep with no room: %d sweeps, want 2", full.sweeps)
	}
	defer func() {
		if r := recover(); r != "ggml: compute failed (3)" {
			t.Errorf("another failure: recovered %v, want it to go on up", r)
		}
	}()
	sweepAfterNoRoom(&failingSweeper{fail: []any{"ggml: compute failed (3)"}})
}

// After a burst of 40, the first slot with no conversation was slot 16: an
// agent's prompt took it and 8 agents stacked every row. The conversation
// moves to the first slot with no reply, and that slot's to the one it
// left; a conversation that is a row of a stack stays where it is.
func TestAPromptsConversationMovesToTheFirstSlotWithNoReply(t *testing.T) {
	a, b, c := seq(0, 10), seq(100, 10), seq(200, 10)
	e := slotsOf([][]int32{a, b, nil, c}, []int{10, 10, 0, 10})
	e.slotTokens, e.slotPrompt = make([]int, 4), make([][]int32, 4)
	e.slotBusy[0] = true
	if got := e.firstFree(2); got != 1 {
		t.Fatalf("the prompt given slot 2 is on slot %d, want 1, the first with no reply", got)
	}
	if len(e.slots[1].IDs) != 0 || &e.slots[2].IDs[0] != &b[0] || e.slotFirst[2] != 10 || e.slotUsed[1] != 0 {
		t.Errorf("slot 1 holds %d tokens and slot 2 %d: want the empty conversation on 1 and B, with its counts, on 2", len(e.slots[1].IDs), len(e.slots[2].IDs))
	}
	e.slots[1].Caches = []qwen.LayerCache{&oneCache{lent: true}}
	if got := e.firstFree(3); got != 3 {
		t.Errorf("the prompt given slot 3 is on slot %d: slot 1's conversation is a row of a stack and stays", got)
	}
}

// Inkling 2 stacks the rows that hold replies. A prompt waiting takes a
// free slot below the last reply: 8 agents with one prompt waiting are 8
// rows, not 9 and so every slot. Past 8, every slot; fewer only once no
// reply decodes.
func TestTheRowsOfRepliesCountAWaitingPromptInAFreeSlot(t *testing.T) {
	e := slotsOf(make([][]int32, 40), make([]int, 40))
	e.beginning = -1
	rows := func(busy []int, waiting int) int {
		for i := range e.slotBusy {
			e.slotBusy[i] = false
		}
		for _, i := range busy {
			e.slotBusy[i] = true
		}
		e.promptsWaiting = waiting
		return e.rowsOfReplies()
	}
	for _, c := range []struct {
		busy    []int
		waiting int
		want    int
		why     string
	}{
		{[]int{0}, 0, 1, "one reply"},
		{[]int{0, 1}, 0, 2, "two replies"},
		{[]int{0, 1, 2}, 0, 4, "three replies, by fours"},
		{[]int{0, 1, 2, 3, 4, 5, 7}, 1, 8, "seven replies of eight agents and one prompt waiting for slot 6"},
		{[]int{0, 1, 2, 3, 4, 5, 6, 7}, 1, 40, "eight replies and a ninth prompt: every slot"},
		{[]int{0}, 0, 40, "one reply left decoding: the rows stay"},
		{nil, 0, 1, "no reply: one row"},
	} {
		if got := rows(c.busy, c.waiting); got != c.want {
			t.Errorf("%s: %d rows, want %d", c.why, got, c.want)
		}
	}
}

// The pools hold every slot (permRows) until a lone prompt finds no room
// beside them: while a conversation that long is held the rows are pooled
// by need, and every slot again once the longest held is shorter.
func TestEverySlotIsPooledUntilALonePromptFoundNoRoom(t *testing.T) {
	defer func(v bool) { permRows = v }(permRows)
	permRows = true
	e := slotsOf(make([][]int32, 40), make([]int, 40))
	e.beginning, e.slotTokens = -1, make([]int, 40)
	e.slotBusy[0], e.slotTokens[0] = true, 3500
	if got := e.rowsOfReplies(); got != 40 {
		t.Fatalf("no prompt found no room: %d rows, want every slot", got)
	}
	e.permShort = 3000
	if got := e.rowsOfReplies(); got != 40 {
		t.Errorf("a reply decodes: %d rows, want the 40 held (the count comes down only while none does)", got)
	}
	e.slotBusy[0] = false
	e.beginNeed = 3500 // the prompt read again
	if got := e.rowsOfReplies(); got != 1 {
		t.Errorf("a prompt of 3,000 tokens found no room and one of 3,500 is read: %d rows, want 1", got)
	}
	e.beginNeed = 1500
	if got := e.rowsOfReplies(); got != 40 {
		t.Errorf("the longest conversation is 1,500 tokens: %d rows, want every slot again", got)
	}
}

// A prompt is read in slices only when that buys something: a reply is
// decoding, which the steps between slices keep moving, and no other
// prompt waits behind it.
func TestAPromptIsSlicedOnlyWhileAReplyDecodesAndNoPromptWaits(t *testing.T) {
	e := slotsOf(make([][]int32, 4), make([]int, 4))
	if e.slicesHelp(0) {
		t.Error("nothing decodes: slices only delay the first token")
	}
	e.slotBusy[0] = true // the slot the prompt is read on
	if e.slicesHelp(0) {
		t.Error("only the prompt's own slot is busy: nothing to step between slices")
	}
	e.slotBusy[2] = true
	if !e.slicesHelp(0) {
		t.Error("a reply decodes on slot 2 and no prompt waits: want slices")
	}
	e.promptsWaiting = 1
	if e.slicesHelp(0) {
		t.Error("a prompt waits: each slice makes it wait longer")
	}
	sliceAlways = true
	defer func() { sliceAlways = false }()
	if !e.slicesHelp(0) {
		t.Error("MEMDOORLLM_SLICE_ALWAYS=1 slices every prompt")
	}
}

// parker is a batch decoder that parks and drops rows, and counts.
type parker struct {
	lent, parked   bool
	parks, dropped int
	slotDecoder
}

func (p *parker) Park([]qwen.LayerCache) bool {
	if !p.lent {
		return false
	}
	p.lent, p.parked, p.parks = false, true, p.parks+1
	return true
}

func (p *parker) DropParked([]qwen.LayerCache) bool {
	if !p.parked {
		return false
	}
	p.parked, p.dropped = false, p.dropped+1
	return true
}

// A REPLY THAT ENDED AT THE BATCH'S LAST STEP IS DROPPED WHERE IT IS.
//
// The replies of a burst end at one step, and no step follows to park
// their rows. A prompt that shares nothing with the conversation on its
// slot then found a row of the batch, not a parked one, and took it back:
// every key and value copied out of the cells, to be dropped. The row is
// parked first, then dropped in place. MEMDOORLLM_INKLING_DROP_ENDED=0
// takes it back as before.
func TestAnEndedReplyStillARowIsDroppedInPlaceForAnotherPrompt(t *testing.T) {
	e := slotsOf([][]int32{seq(0, 10), seq(100, 10)}, []int{10, 10})
	p := &parker{lent: true}
	e.slotDecoder = p
	e.setAside(0, seq(500, 10))
	if p.parks != 1 || p.dropped != 1 {
		t.Fatalf("parked %d times and dropped %d: want the row parked once, then dropped", p.parks, p.dropped)
	}
	if len(e.slots[0].IDs) != 0 || !e.slotBusy[0] {
		t.Errorf("slot 0 holds %d tokens, busy %v: want it empty and busy", len(e.slots[0].IDs), e.slotBusy[0])
	}
	p = &parker{parked: true}
	e.slotDecoder = p
	e.setAside(1, seq(600, 10))
	if p.parks != 0 || p.dropped != 1 {
		t.Errorf("a parked row: parked %d times and dropped %d, want dropped only", p.parks, p.dropped)
	}
}
