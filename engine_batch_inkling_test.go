package llm

import (
	"errors"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/inkling2"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// inklingEngine is an Engine on the tiny Inkling 2 model of inkling2's
// tests, on this build's backend (MEMDOORLLM_BACKEND=ggml with -tags ggml for
// ggml on a Mac), with no tokenizer: the slots are driven by their sessions.
func inklingEngine(t *testing.T) (*Engine, *inkling2.Model) {
	t.Helper()
	dir := filepath.Join("inkling2", "testdata", "tiny-f32")
	cfg, err := inkling2.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := newBackend()
	if c, ok := b.(interface{ Close() }); ok {
		t.Cleanup(c.Close)
	}
	// ggml-cuda's ssm_conv asserts a channel count that is a multiple of 128
	// (ssm-conv.cu: nr % threads == 0), and aborts the test binary; the tiny
	// model's 32 is not (#148). Inkling 2 Mini's width is.
	if c, ok := b.(interface{ IsCUDA() bool }); ok && c.IsCUDA() {
		t.Skip("ggml-cuda's ssm_conv wants a multiple of 128 channels; the tiny model has 32 (#148)")
	}
	m, err := inkling2.LoadModel(b, st, cfg)
	if err != nil {
		t.Skip(err)
	}
	pinAll(b)
	return &Engine{bk: b, ink2: m, ink: &chat.InklingMarks{}, session: m.NewSession()}, m
}

func withParallel(t *testing.T, n int) {
	old := parallel
	parallel = n
	t.Cleanup(func() { parallel = old })
}

// INKLING 2 DECODES ITS SLOTS TOGETHER.
//
// MEMDOORLLM_PARALLEL unset, Inkling 2 decodes one reply at a time, as before.
// At 3 it has three slots and its own batch decoder; slot 0 is the main
// session, unless that session reads pictures. Three replies begun on the
// slots and stepped by StepChats, each dropped from the batch when done as
// the server's loop drops it, are the replies of sessions decoding alone.
// MEMDOORLLM_FIXED_ROWS=1 holds no row on Inkling 2's per-conversation batch:
// the slots decode as without it unless the rows are pooled
// (TestOnFixedRowsInklingRepliesThatJoinAndLeaveAreTheRepliesAlone). The
// same with MEMDOORLLM_INKLING_ROWS=1, the rows pooled on a
// backend that pools them (ggml): each change of the replies takes them
// back from the batch (Engine.settleSlots); and with the steps recorded
// as well (MEMDOORLLM_GGML_REPLAY=cpu), where the backend records them: each
// set of replies records its step and runs it again, a reply alone too
// (#224).
func TestInklingDecodesItsSlotsTogether(t *testing.T) {
	for _, tc := range []struct{ rows, replay string }{{"", ""}, {"1", ""}, {"1", "cpu"}} {
		t.Run("MEMDOORLLM_INKLING_ROWS="+tc.rows+",MEMDOORLLM_GGML_REPLAY="+tc.replay, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_ROWS", tc.rows)
			t.Setenv("MEMDOORLLM_GGML_REPLAY", tc.replay)
			inklingSlotsTogether(t, tc.replay != "")
		})
	}
}

// inklingSlotsTogether is TestInklingDecodesItsSlotsTogether's check; with
// replay a step may be recorded and run again.
func inklingSlotsTogether(t *testing.T, replay bool) {
	e, m := inklingEngine(t)
	if got := e.Slots(); got != 1 {
		t.Fatalf("MEMDOORLLM_PARALLEL unset: %d slots, want 1", got)
	}
	withParallel(t, 3)
	if got := e.Slots(); got != 3 {
		t.Fatalf("MEMDOORLLM_PARALLEL=3: %d slots, want 3", got)
	}
	old := fixedRows
	fixedRows = true
	if got := e.fixedRowsOn(); got != m.PoolsRows() {
		t.Errorf("MEMDOORLLM_FIXED_ROWS=1: fixed rows on %v for Inkling 2, its rows pooled %v", got, m.PoolsRows())
	}
	fixedRows = old
	e.slotSessions()
	if _, ok := e.slotDecoder.(*inkling2.BatchDecoder); !ok {
		t.Fatalf("the slots decode with %T", e.slotDecoder)
	}
	if e.slots[0] != e.session {
		t.Error("slot 0 is not the main session")
	}

	prompts := []struct {
		ids []int32
		gen int
	}{
		{[]int32{5, 17, 3}, 4},
		{[]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 7},
		{[]int32{9, 40, 3, 99, 42, 7}, 10},
	}
	var live []Reply
	gens := make([]*qwen.Gen, len(prompts))
	ran := map[string]int{}
	for i, p := range prompts {
		g := e.slots[i].Begin(e.bk, p.ids, p.gen, qwen.SampleParams{})
		if g == nil {
			t.Fatalf("reply %d did not begin", i)
		}
		gens[i] = g
		live = append(live, &chatGen{slot: i, g: g})
	}
	for steps := 0; len(live) > 0; steps++ {
		if steps > 20 {
			t.Fatal("the replies do not end")
		}
		e.StepChats(live)
		got := e.slotDecoder.Ran()
		if got != "plain" && !(replay && (got == "record" || got == "replay")) {
			t.Errorf("a step of %d replies ran %q", len(live), got)
		}
		ran[got]++
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				live = append(live[:j], live[j+1:]...)
			}
		}
	}
	if _, ok := e.bk.(engine.RelRows); ok && replay && ran["replay"] == 0 {
		t.Errorf("the steps ran %v: none replayed", ran)
	}
	for i, p := range prompts {
		got := gens[i].Finish()
		want := m.NewBatchSession().Generate(e.bk, p.ids, p.gen, qwen.SampleParams{})
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("reply %d: together %v, alone %v", i, got, want)
		}
	}

	// A model that reads pictures, or whose main session speculates, keeps
	// that session out of the slots; no slot speculates.
	for name, set := range map[string]func(){
		"a vision tower": func() { e.vision = &visionState{} },
		"the draft head": func() { e.session.Speculator = noDrafts{} },
	} {
		e.slots, e.vision, e.session.Speculator = nil, nil, nil
		set()
		e.slotSessions()
		for i, s := range e.slots {
			if s == e.session || s.Speculator != nil {
				t.Errorf("with %s slot %d is the main session or speculates", name, i)
			}
		}
	}
}

// noDrafts is a speculator that proposes nothing.
type noDrafts struct{}

func (noDrafts) Propose(engine.Backend, int32, []qwen.LayerCache) []int32 { return nil }

// ON FIXED ROWS, INKLING 2'S REPLIES THAT JOIN AND LEAVE ARE THE REPLIES
// ALONE.
//
// MEMDOORLLM_FIXED_ROWS=1 with MEMDOORLLM_INKLING_ROWS=1 on a backend that pools
// rows (ggml: MEMDOORLLM_BACKEND=ggml with -tags ggml on a Mac), the step
// recorded (MEMDOORLLM_GGML_REPLAY=cpu): three slots, four replies begun one a
// step as the server begins them, of 3 to 14 tokens of prompt, past the
// tiny model's window of 8 and inside it; the first ends while the others
// decode and its slot takes the fourth. The rows are pooled once: each
// reply after the first joins its slot's row in place (Engine.beginSlot:
// qwen.Reclaim, BeginLate, qwen.Relend), a reply that ends leaves it
// (finishSlot settles nothing), and every step after the first is the
// recorded one run again. Each reply is the one a session generates alone,
// the attention read in f32.
func TestOnFixedRowsInklingRepliesThatJoinAndLeaveAreTheRepliesAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // one recording: the rows stepped by fours
	t.Setenv("MEMDOORLLM_ROWS_IN_USE", "0")        // every slot a row: one recording (rows in use grow 1, 2, 3, a recording each)
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	withParallel(t, 3)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	if !e.fixedRowsOn() {
		t.Fatal("fixed rows are off for Inkling 2 on pooled rows")
	}
	mlxComputeMu.Lock()
	e.slotSessions()
	mlxComputeMu.Unlock()
	prompts := []struct {
		ids  []int32
		gen  int
		slot int
	}{
		{[]int32{5, 17, 3}, 5, 0},
		{[]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 14, 1},
		{[]int32{9, 40, 3, 99, 42, 7, 1, 2, 3, 4, 5, 6, 7, 8}, 12, 2},
		{[]int32{8, 6, 4, 2, 1, 3}, 9, 0},
	}
	got := make([][]int32, len(prompts))
	var live []*chatGen
	next := 0
	ran := map[string]int{}
	for steps := 0; next < len(prompts) || len(live) > 0; steps++ {
		if steps > 100 {
			t.Fatal("the replies do not end")
		}
		if next < len(prompts) && !e.slotBusy[prompts[next].slot] {
			p := prompts[next]
			mlxComputeMu.Lock()
			e.beginning = p.slot // as BeginChat sets it: the rows count the slot joining
			g := e.beginSlot(p.slot, p.ids, p.gen, qwen.SampleParams{})
			e.beginning = -1
			mlxComputeMu.Unlock()
			if g == nil {
				t.Fatalf("reply %d did not begin", next)
			}
			live = append(live, &chatGen{slot: p.slot, g: g})
			next++
		}
		rs := make([]Reply, len(live))
		for i, c := range live {
			rs[i] = c
		}
		e.StepChats(rs)
		ran[e.slotDecoder.Ran()]++
		for i := len(live) - 1; i >= 0; i-- {
			if c := live[i]; c.Done() {
				for j, p := range prompts {
					if p.slot == c.slot && got[j] == nil && j < next {
						got[j] = e.finishSlot(c)
						break
					}
				}
				live = append(live[:i], live[i+1:]...)
			}
		}
	}
	t.Logf("steps %v", ran)
	if ran["record"] != 1 || ran["plain"] != 0 {
		t.Errorf("the steps ran %v, want one recording (a pool records its step) and the others replayed", ran)
	}
	for i, p := range prompts {
		want := m.NewBatchSession().Generate(e.bk, p.ids, p.gen, qwen.SampleParams{})
		if fmt.Sprint(got[i]) != fmt.Sprint(want) {
			t.Errorf("reply %d: on fixed rows %v, alone %v", i, got[i], want)
		}
	}
}

// A GROUP OF PROMPTS IS COUNTED ONCE.
//
// The server counts a group it begins among the prompts waiting
// (PromptsWaiting); a prompt begun is busy. 8 prompts begun on 12 slots,
// each read alone, are 8 rows at the first step. Counted as busy and as
// waiting they were more than 8, and so every slot: 40 rows' pools for 8
// conversations of 1,539 tokens failed every reply (Inkling 2 Mini, RTX
// 5090).
func TestOnFixedRowsAGroupOfPromptsIsCountedOnce(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_PROMPT_ROWS", "0")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	withParallel(t, 12)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	mlxComputeMu.Lock()
	e.slotSessions()
	qs := make([]encodedChat, 8)
	for i := range qs {
		ids := make([]int32, 9)
		for j := range ids {
			ids[j] = int32((j*(i+3) + 5) % 120)
		}
		qs[i] = encodedChat{ids: ids, maxTok: 4}
	}
	e.PromptsWaiting(len(qs))
	rs, errs := e.beginAll(qs, make([]error, len(qs)))
	mlxComputeMu.Unlock()
	var live []Reply
	for i, r := range rs {
		if errs[i] != nil || r == nil {
			t.Fatalf("request %d not begun: %v", i, errs[i])
		}
		live = append(live, r)
	}
	e.StepChats(live)
	if e.rowsHeld != 8 {
		t.Errorf("the first step over 8 replies stacked %d rows, want 8", e.rowsHeld)
	}
	if e.promptsWaiting != 0 {
		t.Errorf("%d prompts waiting once the group is begun, want 0", e.promptsWaiting)
	}
}

// ON FIXED ROWS A PROMPT WHOSE POOLS WOULD NOT FIT WAITS FOR THE STEP.
//
// Beside a conversation read and not pooled yet, a prompt whose caches and
// the first step's pools would not fit in the device's free memory is
// refused with ErrNoRoomUntilStep (an ErrNoRoom): the server begins it after
// the next step, not after a reply ends. With room it is read. Alone,
// nothing is held and nothing is checked.
func TestOnFixedRowsAPromptWhosePoolsWouldNotFitWaitsForTheStep(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	withParallel(t, 12)
	old, oldFree := fixedRows, stackFree
	fixedRows = true
	free := int64(1 << 20)
	stackFree = func(engine.Backend) int64 { return free }
	t.Cleanup(func() { fixedRows, stackFree = old, oldFree })
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.slotSessions()
	e.poolBudget = 1 << 40
	q := func(k int) encodedChat {
		ids := make([]int32, 9)
		for j := range ids {
			ids[j] = int32((j*(k+3) + 5) % 120)
		}
		return encodedChat{ids: ids, maxTok: 4}
	}
	if _, err := e.beginEncoded(q(0), nil); err != nil {
		t.Fatalf("the first prompt, alone: %v", err)
	}
	if _, err := e.beginEncoded(q(1), nil); !errors.Is(err, ErrNoRoomUntilStep) || !errors.Is(err, ErrNoRoom) {
		t.Errorf("a prompt with 1 MiB free: %v, want ErrNoRoomUntilStep", err)
	}
	free = 1 << 40
	if _, err := e.beginEncoded(q(2), nil); err != nil {
		t.Errorf("a prompt with room: %v", err)
	}
}

// PROMPTS READ TOGETHER WITH NO ROOM ARE READ AGAIN AFTER THE NEXT STEP.
//
// A group of prompts whose forward finds no room halves the prompt budget
// and each of its requests is ErrNoRoomUntilStep: the server reads them
// again after the next step, in smaller groups, not after a reply ends,
// and they are counted among the prompts waiting for that step. A prompt
// read alone that finds no room is ErrNoRoom alone.
func TestPromptsReadTogetherWithNoRoomAreReadAgainAfterTheNextStep(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_PROMPT_ROWS", "1")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	fail, ok := e.bk.(interface{ FailAllocs(int) })
	if !ok {
		t.Skip("the backend's layouts cannot be failed")
	}
	withParallel(t, 12)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old; fail.FailAllocs(0) })
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.slotSessions()
	q := func(k int) encodedChat {
		ids := make([]int32, 9)
		for j := range ids {
			ids[j] = int32((j*(k+3) + 5) % 120)
		}
		return encodedChat{ids: ids, maxTok: 4}
	}
	budget := e.promptBudget()
	fail.FailAllocs(1 << 20)
	qs := []encodedChat{q(0), q(1), q(2)}
	e.PromptsWaiting(len(qs))
	_, errs := e.beginAll(qs, make([]error, len(qs)))
	for i, err := range errs {
		if !errors.Is(err, ErrNoRoomUntilStep) {
			t.Errorf("prompt %d read together with no room: %v, want ErrNoRoomUntilStep", i, err)
		}
	}
	if e.promptsWaiting != len(qs) {
		t.Errorf("%d prompts waiting once the group went back to the queue, want %d", e.promptsWaiting, len(qs))
	}
	if e.promptBudget() >= budget {
		t.Errorf("the prompt budget %d after a group found no room, want less than %d", e.promptBudget(), budget)
	}
	if _, err := e.beginEncoded(q(3), nil); !errors.Is(err, ErrNoRoom) || errors.Is(err, ErrNoRoomUntilStep) {
		t.Errorf("a prompt read alone with no room: %v, want ErrNoRoom alone", err)
	}
}

// A NEW CONVERSATION PAST THE FEW ROWS TAKES AN IDLE ROW BELOW THEM WHEN EVERY SLOT WOULD NOT FIT.
//
// A prompt for a new conversation given slot 9 of 12, with slot 0 free and
// its idle conversation a row of the pools, takes slot 0 when every slot's
// pools would pass the budget: on slot 9 every step stacks every slot. With
// room for every slot, it stays where it was given, as before.
func TestANewConversationPastTheFewRowsTakesAnIdleRowBelowThem(t *testing.T) {
	e, m := inklingEngine(t)
	withParallel(t, 12)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	e.slotSessions()
	for i := 1; i < rowsFew; i++ {
		e.slotBusy[i] = true
	}
	e.slots[0].Caches = []qwen.LayerCache{&oneCache{lent: true}} // an idle conversation's row
	e.beginNeed = 1651
	e.poolBudget = m.PoolBytes(len(e.slots), 1651) - 1
	if got := e.firstFree(9); got != 0 {
		t.Errorf("every slot's pools past the budget: the prompt given slot 9 is on slot %d, want 0", got)
	}
	e.poolBudget = m.PoolBytes(len(e.slots), 1651)
	if got := e.firstFree(9); got != 9 {
		t.Errorf("room for every slot: the prompt given slot 9 is on slot %d, want 9", got)
	}
}

// PROMPTS BEGUN TOGETHER ARE THE PROMPTS BEGUN ONE AT A TIME.
//
// Three requests begun at once on fixed rows (Engine.BeginChats with
// MEMDOORLLM_INKLING_PROMPT_ROWS=1: their prompts, of 12, 7 and 10 tokens,
// read in one forward) and stepped to their end give the replies the same
// requests give begun one at a time and stepped the same way. A fourth,
// begun with them, finds every slot busy and is not begun. Again with a
// budget of 25 tokens a forward: the first two prompts are read together,
// the third alone.
func TestOnFixedRowsInklingPromptsBegunTogetherAreThePromptsBegunOneAtATime(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	withParallel(t, 3)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	mlxComputeMu.Lock()
	e.slotSessions()
	mlxComputeMu.Unlock()
	promptOf := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	qs := []encodedChat{
		{ids: promptOf(12, 7), maxTok: 9},
		{ids: promptOf(7, 8), maxTok: 14},
		{ids: promptOf(10, 9), maxTok: 11},
		{ids: promptOf(9, 5), maxTok: 4},
	}
	decode := func(together string, budget int) ([][]int32, []error, int) {
		t.Setenv("MEMDOORLLM_INKLING_PROMPT_ROWS", together)
		oldBudget := promptRowsTokens
		promptRowsTokens = budget
		defer func() { promptRowsTokens = oldBudget }()
		read := e.readTogether
		mlxComputeMu.Lock()
		var rs []Reply
		errs := make([]error, len(qs))
		if together == "1" {
			rs, errs = e.beginAll(qs, errs)
		} else {
			rs = make([]Reply, len(qs))
			for i, q := range qs {
				if rs[i], errs[i] = e.beginEncoded(q, nil); errs[i] != nil {
					for j := i + 1; j < len(qs); j++ {
						errs[j] = ErrNotBegun
					}
					break
				}
			}
		}
		mlxComputeMu.Unlock()
		got := make([][]int32, len(qs))
		var live []Reply
		at := map[Reply]int{}
		for i, r := range rs {
			if errs[i] == nil && r != nil {
				live = append(live, r)
				at[r] = i
			}
		}
		for steps := 0; len(live) > 0; steps++ {
			if steps > 100 {
				t.Fatal("the replies do not end")
			}
			e.StepChats(live)
			for i := len(live) - 1; i >= 0; i-- {
				if c := live[i].(*chatGen); c.Done() {
					got[at[live[i]]] = e.finishSlot(c)
					live = append(live[:i], live[i+1:]...)
				}
			}
		}
		return got, errs, e.readTogether - read
	}
	want, wantErrs, _ := decode("0", 2048)
	for _, c := range []struct {
		budget, together int
	}{{2048, 3}, {25, 2}} {
		got, errs, n := decode("1", c.budget)
		if n != c.together {
			t.Errorf("a budget of %d: %d prompts read together, want %d", c.budget, n, c.together)
		}
		for i := range qs {
			if !errors.Is(errs[i], ErrNoSlot) && !errors.Is(errs[i], ErrNotBegun) && errs[i] != nil {
				t.Errorf("a budget of %d: request %d: %v", c.budget, i, errs[i])
			}
			if (errs[i] == nil) != (wantErrs[i] == nil) {
				t.Errorf("a budget of %d: request %d: begun together %v, one at a time %v", c.budget, i, errs[i], wantErrs[i])
			}
			if fmt.Sprint(got[i]) != fmt.Sprint(want[i]) {
				t.Errorf("a budget of %d: reply %d: begun together %v\none at a time %v", c.budget, i, got[i], want[i])
			}
		}
	}
	if wantErrs[3] == nil {
		t.Error("the fourth request was begun beside three replies on three slots")
	}
}

// ON FIXED ROWS, A PROMPT PAST AN IDLE ROW TAKES THE FIRST SLOT.
//
// MEMDOORLLM_IDLE_ROWS_BACK=1, rows in use, the step recorded: a's reply
// ends on slot 0, its conversation a row of the pools. A prompt given slot
// 1 takes slot 0 (toFirstFree): a's row comes back to its own caches
// (qwen.Reclaim) and its conversation moves to slot 1. b's reply on slot
// 0 is the one a session generates alone, and a's follow-up on slot 1
// reads the state a's conversation kept: the reply alone to the whole
// conversation.
func TestOnFixedRowsAPromptPastAnIdleRowTakesTheFirstSlot(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_IDLE_ROWS_BACK", "1")
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "1")
	e, m := inklingEngine(t)
	if !m.PoolsRows() {
		t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
	}
	withParallel(t, 4)
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	mlxComputeMu.Lock()
	e.slotSessions()
	mlxComputeMu.Unlock()
	run := func(slot int, ids []int32, gen int) []int32 {
		mlxComputeMu.Lock()
		e.beginning = slot
		g := e.beginSlot(slot, ids, gen, qwen.SampleParams{})
		e.beginning = -1
		mlxComputeMu.Unlock()
		if g == nil {
			t.Fatalf("the reply on slot %d did not begin", slot)
		}
		c := &chatGen{slot: slot, g: g}
		for steps := 0; !c.Done(); steps++ {
			if steps > 40 {
				t.Fatal("the reply does not end")
			}
			e.StepChats([]Reply{c})
		}
		return e.finishSlot(c)
	}
	a, b := []int32{5, 17, 3, 9}, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	gotA := run(0, a, 6)
	if !e.slots[0].Lent() {
		t.Fatal("a's conversation is not a row of the pools: nothing to take back")
	}
	kept := append([]int32(nil), e.slots[0].IDs...)
	mlxComputeMu.Lock()
	slot := e.toFirstFree(1)
	mlxComputeMu.Unlock()
	if slot != 0 {
		t.Fatalf("a prompt given slot 1 stays on slot %d, slot 0 holding a's idle conversation", slot)
	}
	if fmt.Sprint(e.slots[1].IDs) != fmt.Sprint(kept) || e.slots[1].Lent() {
		t.Fatalf("slot 1 holds %v (a row %v), want a's conversation %v in its own caches", e.slots[1].IDs, e.slots[1].Lent(), kept)
	}
	gotB := run(0, b, 9)
	if want := m.NewBatchSession().Generate(e.bk, b, 9, qwen.SampleParams{}); fmt.Sprint(gotB) != fmt.Sprint(want) {
		t.Errorf("b's reply on slot 0: %v, alone %v", gotB, want)
	}
	more := append(append([]int32(nil), kept...), 7, 8, 2)
	gotA2 := run(1, more, 5)
	if want := m.NewBatchSession().Generate(e.bk, more, 5, qwen.SampleParams{}); fmt.Sprint(gotA2) != fmt.Sprint(want) {
		t.Errorf("a's follow-up on slot 1: %v, alone %v (a's reply was %v)", gotA2, want, gotA)
	}
}

// PROMPTS THAT GO ON, BEGUN TOGETHER, ARE THE PROMPTS BEGUN ONE AT A TIME.
//
// Three conversations answer a first prompt, then each gets its next: its
// first prompt but the last token, then tokens of its own (the reply comes
// back in the template's form, so the caches are cut back to the mark at
// the prompt's end). Read together after what the slots hold
// (leftToRead, qwen.BeginLateRows), the three give the replies they give
// read one at a time (MEMDOORLLM_INKLING_READ_ON=0).
func TestOnFixedRowsInklingPromptsThatGoOnBegunTogetherAreThePromptsBegunOneAtATime(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_PROMPT_ROWS", "1")
	oldMin := qwen.SetMarkMinTokens(4)
	t.Cleanup(func() { qwen.SetMarkMinTokens(oldMin) })
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	promptOf := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	first := [][]int32{promptOf(12, 7), promptOf(9, 8), promptOf(10, 9)}
	more := [][]int32{promptOf(6, 4), promptOf(3, 5), promptOf(5, 6)}
	turns := func(readOn string) ([][]int32, int) {
		t.Setenv("MEMDOORLLM_INKLING_READ_ON", readOn)
		e, m := inklingEngine(t)
		if !m.PoolsRows() {
			t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
		}
		withParallel(t, 3)
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		decode := func(qs []encodedChat) [][]int32 {
			mlxComputeMu.Lock()
			rs, errs := e.beginAll(qs, make([]error, len(qs)))
			mlxComputeMu.Unlock()
			got := make([][]int32, len(qs))
			var live []Reply
			at := map[Reply]int{}
			for i, r := range rs {
				if errs[i] != nil {
					t.Fatalf("request %d: %v", i, errs[i])
				}
				live = append(live, r)
				at[r] = i
			}
			for steps := 0; len(live) > 0; steps++ {
				if steps > 100 {
					t.Fatal("the replies do not end")
				}
				e.StepChats(live)
				for i := len(live) - 1; i >= 0; i-- {
					if c := live[i].(*chatGen); c.Done() {
						got[at[live[i]]] = e.finishSlot(c)
						live = append(live[:i], live[i+1:]...)
					}
				}
			}
			return got
		}
		var qs []encodedChat
		for _, p := range first {
			qs = append(qs, encodedChat{ids: p, maxTok: 5})
		}
		decode(qs)
		read := e.readTogether
		qs = nil
		for j, p := range first {
			next := append(append([]int32{}, p[:len(p)-1]...), more[j]...)
			qs = append(qs, encodedChat{ids: next, maxTok: 7})
		}
		return decode(qs), e.readTogether - read
	}
	want, alone := turns("0")
	got, together := turns("1")
	if alone != 0 || together != 3 {
		t.Errorf("%d prompts that go on were read together with it off and %d with it on, want 0 and 3", alone, together)
	}
	for i := range want {
		if len(got[i]) == 0 || fmt.Sprint(got[i]) != fmt.Sprint(want[i]) {
			t.Errorf("reply %d: begun together %v\none at a time %v", i, got[i], want[i])
		}
	}
}
