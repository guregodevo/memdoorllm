package llm

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
)

// batchEngine opens MEMDOORLLM_BATCH_MODEL (Qwen3.5-0.8B-MLX-4bit by default)
// with n slots, on the test's own OS thread, as the server's engine thread.
func batchEngine(t *testing.T, n int) *Engine {
	t.Helper()
	if envvar.Getenv("MEMDOORLLM_BATCH_E2E") != "1" {
		t.Skip("set MEMDOORLLM_BATCH_E2E=1 to run")
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	name := envvar.Getenv("MEMDOORLLM_BATCH_MODEL")
	if name == "" {
		name = "Qwen3.5-0.8B-MLX-4bit"
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+name, "snapshots/*"))
	if len(dirs) == 0 {
		t.Skip(name + " not installed")
	}
	if _, set := envvar.Lookup("MEMDOORLLM_GGML_GQA_ROWS"); fixedRows && !set && ggmlFastPath != nil {
		// On rows that stay in place a step runs over a held row too, and
		// the attention that reads each key once for the query heads that
		// share it (MEMDOORLLM_GGML_GQA_ROWS) is then a matmul of another
		// shape than the reply alone's: 4 of the tests that compare the two
		// token for token parted at a near tie on the 27B (RTX 5090,
		// 2026-12-07, main 0d544d1), none with it off from the start. 40
		// greedy replies of 64 tokens decoded 20 at once equal the replies
		// alone as often with it as on moving rows, 25 of 40 (finding
		// 155). The next engine opened with the env var unset turns it on
		// again.
		t.Setenv("MEMDOORLLM_GGML_GQA_ROWS", "0")
		ggmlFastPath("MEMDOORLLM_GGML_GQA_ROWS", false, 0)
	}
	old := parallel
	parallel = n
	t.Cleanup(func() { parallel = old })
	// Open works the streams out from the device when MEMDOORLLM_PARALLEL is
	// not set (resolveStreams, #162): set, it keeps n.
	t.Setenv("MEMDOORLLM_PARALLEL", strconv.Itoa(n))
	// The rows' mode is the test's: Open turns rows that stay in place on
	// by default (resolveFastPaths), and the test's settings are put back.
	fixed, gate, first, slice := fixedRows, engine.HoldByGate, engine.RowPrefix, prefillSlice
	e, err := Open(dirs[0])
	fixedRows, engine.HoldByGate, engine.RowPrefix, prefillSlice = fixed, gate, first, slice
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	if e.Slots() != n {
		t.Skipf("Slots() = %d: %s does not batch", e.Slots(), name)
	}
	return e
}

// decodeTogether begins every prompt's reply, then steps them all, each
// finished once done, the way the server's batch loop does.
func decodeTogether(t *testing.T, e *Engine, prompts [][]Message, opts Options) []string {
	t.Helper()
	out, _ := decodeTogetherIDs(t, e, prompts, opts)
	return out
}

// decodeTogetherIDs is decodeTogether, with each conversation's tokens once
// its reply is finished (finishWithIDs).
func decodeTogetherIDs(t *testing.T, e *Engine, prompts [][]Message, opts Options) ([]string, [][]int32) {
	t.Helper()
	out, ids := make([]string, len(prompts)), make([][]int32, len(prompts))
	var live []Reply
	var at []int
	for i, p := range prompts {
		r, err := e.BeginChat(p, opts, nil)
		if err != nil || r == nil {
			t.Fatalf("BeginChat %d: %v %v", i, r, err)
		}
		if r.Done() {
			out[i], ids[i] = finishWithIDs(e, r)
			continue
		}
		live, at = append(live, r), append(at, i)
	}
	for len(live) > 0 {
		e.StepChats(live)
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				out[at[j]], ids[at[j]] = finishWithIDs(e, live[j])
				live, at = slices.Delete(live, j, j+1), slices.Delete(at, j, j+1)
			}
		}
	}
	return out, ids
}

// finishWithIDs finishes a reply and gives its text and its conversation's
// tokens, prompt and reply, as its slot's session holds them.
func finishWithIDs(e *Engine, r Reply) (string, []int32) {
	text := e.FinishChat(r)
	return text, slices.Clone(e.slots[r.(*chatGen).slot].IDs)
}

// tieShare bounds a parting at a near tie: the share of the largest logit
// by which the two tokens may differ in one pass and still be the same
// greedy choice up to the GPU's rounding. Measured on an RTX 5090,
// Qwen3.5-0.8B-MLX-4bit (memdoorllm#213): every parting of a reply decoded
// together from the reply alone lay within 0.83% (the token one pass
// prefers was together's in three of five), where the model's clear
// choices are 10% to 45% apart.
const tieShare = 0.02

// partedAtATie reports whether one conversation's tokens decoded alone and
// together (prompt and reply) agree up to their first token that differs,
// and that token is a near tie: in one pass of the model over the tokens
// before it, the two lie within tieShare of the largest logit. It says
// where. A parting at a clear choice, where one reply ends first, or of
// conversations not read, is a wrong logit and not rounding: not accepted.
func partedAtATie(e *Engine, alone, together []int32) (string, bool) {
	if e.q35 == nil || len(alone) == 0 || len(together) == 0 {
		return "", false
	}
	k := 0
	for k < len(alone) && k < len(together) && alone[k] == together[k] {
		k++
	}
	if k == len(alone) || k == len(together) {
		return "", false
	}
	logits := e.q35.NewSession().Prefill(e.bk, slices.Clone(alone[:k]), nil)
	largest := float32(0)
	for _, x := range logits {
		largest = max(largest, float32(math.Abs(float64(x))))
	}
	a, b := logits[alone[k]], logits[together[k]]
	gap := math.Abs(float64(a - b))
	return fmt.Sprintf("parts at token %d, a near tie: alone %q %.3f, together %q %.3f, %.2f%% of the largest logit",
		k, e.tok.Decode(alone[k:k+1]), a, e.tok.Decode(together[k:k+1]), b, 100*gap/float64(largest)), gap <= tieShare*float64(largest)
}

func userPrompt(text string) []Message { return []Message{{Role: "user", Content: text}} }

// REPLIES DECODED TOGETHER ARE THE REPLIES DECODED ONE AT A TIME.
//
// Greedy decoding of three prompts of different lengths, one at a time with
// Chat, then together on three slots, each on a fresh session: the texts
// are equal.
func TestRepliesDecodedTogetherAreTheRepliesOneAtATime(t *testing.T) {
	e := batchEngine(t, 3)
	prompts := [][]Message{
		userPrompt("Name three prime numbers."),
		userPrompt("Write one sentence about the sea, and nothing else."),
		userPrompt("What is 12 times 12? Answer with the number and a short explanation of how you got it."),
	}
	opts := Options{Temp: 0, MaxTokens: 32}
	// Every reply on a fresh session, both ways: a prompt that reuses another
	// one's prefix is read in other chunks, which can move a greedy pick.
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
	}
	var alone []string
	for _, p := range prompts {
		fresh()
		alone = append(alone, e.Chat(p, opts))
	}
	fresh()
	together := decodeTogether(t, e, prompts, opts)
	for i := range prompts {
		t.Logf("prompt %d alone    %q", i, alone[i])
		t.Logf("prompt %d together %q", i, together[i])
		if together[i] != alone[i] {
			t.Errorf("prompt %d:\n alone    %q\n together %q", i, alone[i], together[i])
		}
	}
}

// SLOTS ARE REUSED AFTER THEIR BATCH ENDED.
//
// A batch of 4 decodes to its end, then a batch of 8 on the same engine:
// four slots reused, each prefilled alone while the others still held rows
// of the last batch's stacked state. Every reply has text. (Before Release,
// the first reused slot unpinned the stack under the others, and the second
// sliced freed memory.)
func TestSlotsAreReusedAfterTheirBatchEnded(t *testing.T) {
	e := batchEngine(t, 8)
	opts := Options{Temp: 0, MaxTokens: 8}
	for _, n := range []int{4, 8} {
		var prompts [][]Message
		for i := 0; i < n; i++ {
			prompts = append(prompts, userPrompt("Say the word number "+strconv.Itoa(i)+"."))
		}
		for i, r := range decodeTogether(t, e, prompts, opts) {
			if r == "" {
				t.Errorf("n=%d reply %d is empty", n, i)
			}
		}
	}
}

// BATCHED REPLY SPEED: n replies of MEMDOORLLM_BATCH_TOKENS tokens (128) decoded
// together, for each n in MEMDOORLLM_BATCH_SIZES ("1,4,8,16,32"). Logs the total
// decode rate; asserts nothing.
func TestBatchedReplySpeed(t *testing.T) {
	sizes := []int{1, 4, 8, 16, 32}
	if v := envvar.Getenv("MEMDOORLLM_BATCH_SIZES"); v != "" {
		sizes = nil
		for _, f := range strings.FieldsFunc(v, func(r rune) bool { return r == ',' || r == ' ' }) {
			if n, err := strconv.Atoi(f); err == nil {
				sizes = append(sizes, n)
			}
		}
	}
	tokens := 128
	if v, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_BATCH_TOKENS")); err == nil && v > 0 {
		tokens = v
	}
	max := 0
	for _, n := range sizes {
		max = maxInt(max, n)
	}
	e := batchEngine(t, max)
	for _, n := range sizes {
		var prompts [][]Message
		for i := 0; i < n; i++ {
			prompts = append(prompts, userPrompt("Count from "+strconv.Itoa(i)+" upward, one number per line, and do not stop."))
		}
		opts := Options{Temp: 0, MaxTokens: tokens}
		start := time.Now()
		rs := make([]Reply, n)
		for i, p := range prompts {
			rs[i], _ = e.BeginChat(p, opts, nil)
		}
		prefill := time.Since(start)
		steps, total := 0, 0
		live := slices.Clone(rs)
		for len(live) > 0 {
			e.StepChats(live)
			steps++
			for j := len(live) - 1; j >= 0; j-- {
				if live[j].Done() {
					total += len(live[j].(*chatGen).g.Finish())
					e.FinishChat(live[j])
					live = slices.Delete(live, j, j+1)
				}
			}
		}
		decode := time.Since(start) - prefill
		t.Logf("n=%d: %d tokens in %d steps, decode %.1fs = %.0f tok/s total, %.1f ms a step; prefill %.1fs",
			n, total, steps, decode.Seconds(), float64(total)/decode.Seconds(), decode.Seconds()*1000/float64(maxInt(steps, 1)), prefill.Seconds())
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ON FIXED ROWS, REPLIES THAT JOIN AND LEAVE ARE THE REPLIES DECODED ALONE.
//
// MEMDOORLLM_FIXED_ROWS: a reply joins the batch mid-way, another ends and its
// row is held, then a follow-up of the ended conversation joins on its
// slot, reading the state the held row kept. Greedy, each text equals the
// one Chat gives alone (the follow-up on the session that read the first
// turn). Logs how the steps ran: after the first stack, joins and leaves
// should not stack the rows again.
func TestOnFixedRowsRepliesThatJoinAndLeaveAreTheRepliesAlone(t *testing.T) {
	joinAndLeave(t, 24, true)
}

// ON ROWS IN PLACE, A CONVERSATION THAT BEGINS PAST THE ROWS STACKED GETS
// THE REPLY IT GETS WITH EVERY SLOT STACKED.
//
// MEMDOORLLM_FIXED_ROWS with MEMDOORLLM_HOLD_BY_GATE=1 MEMDOORLLM_ROW_PREFIX=1, 8
// slots: a step stacks the slots in use by fours (Engine.rowsInUse), not
// the 8. Six conversations begin one after another while the ones before
// decode: the first four decode in stacks of 4 rows, the fifth begins on
// slot 4 and every row is stacked again, in 8. Greedy, each text equals
// the one decoded with the 8 slots stacked from the start
// (MEMDOORLLM_ROWS_IN_USE=0). Not the reply alone: two of the six part
// from it at a near tie either way on an RTX 5090 ("colors" for
// "colours", a full stop for a comma; the 27B, 2026-12-07).
func TestOnRowsInPlaceAConversationPastTheRowsStackedGetsTheSameReply(t *testing.T) {
	gate, first, fixed, inUse := engine.HoldByGate, engine.RowPrefix, fixedRows, rowsInUse
	engine.HoldByGate, engine.RowPrefix, fixedRows = true, 1, true
	t.Cleanup(func() { engine.HoldByGate, engine.RowPrefix, fixedRows, rowsInUse = gate, first, fixed, inUse })
	e := batchEngine(t, 8)
	sameKernels(t)
	opts := Options{Temp: 0, MaxTokens: 24}
	prompts := [][]Message{
		userPrompt("Name three prime numbers."),
		userPrompt("Write one sentence about the sea, and nothing else."),
		userPrompt("What is 12 times 12? Answer in one sentence."),
		userPrompt("Name four colours."),
		userPrompt("Write one sentence about a lighthouse, and nothing else."),
		userPrompt("Name three rivers."),
	}
	together := func(inUse bool) (texts []string, rows []int) {
		rowsInUse = inUse
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		var live []Reply
		for _, m := range prompts {
			r, err := e.BeginChat(m, opts, nil)
			if err != nil || r == nil {
				t.Fatalf("BeginChat: %v %v", r, err)
			}
			live = append(live, r)
			for i := 0; i < 2; i++ {
				e.StepChats(live)
			}
			rows = append(rows, len(e.rowsInUse()))
		}
		for slices.ContainsFunc(live, func(r Reply) bool { return !r.Done() }) {
			e.StepChats(live)
		}
		for _, r := range live {
			texts = append(texts, e.FinishChat(r))
		}
		return texts, rows
	}
	every, _ := together(false)
	used, rows := together(true)
	if want := []int{4, 4, 4, 4, 8, 8}; !slices.Equal(rows, want) {
		t.Errorf("rows stacked as the conversations began: %v, want %v", rows, want)
	}
	for i := range prompts {
		t.Logf("%d every slot    %q", i, every[i])
		t.Logf("%d slots in use  %q", i, used[i])
		if used[i] == "" || used[i] != every[i] {
			t.Errorf("conversation %d:\n every slot   %q\n slots in use %q", i, every[i], used[i])
		}
	}
}

// ON FIXED ROWS, A ROW HELD BY ITS GATES IS THE REPLY DECODED ALONE.
//
// MEMDOORLLM_FIXED_ROWS with MEMDOORLLM_HOLD_BY_GATE=1: a held row's recurrent state
// is kept by a decay of 1 and a write of 0 in the scan, not by a blend of
// the old and new states after it. The fixed-row scenario: the follow-up
// of the ended conversation reads the state its held row kept, and each
// text equals the one Chat gives alone.
func TestOnFixedRowsARowHeldByItsGatesIsTheReplyAlone(t *testing.T) {
	was := engine.HoldByGate
	engine.HoldByGate = true
	t.Cleanup(func() { engine.HoldByGate = was })
	joinAndLeave(t, 24, true)
}

// ON FIXED ROWS, STEPS OVER THE FIRST ROWS GIVE THE REPLIES DECODED ALONE.
//
// MEMDOORLLM_FIXED_ROWS with MEMDOORLLM_HOLD_BY_GATE=1 and MEMDOORLLM_ROW_PREFIX=1: a
// step computes the slots up to the last one with a reply, on a recorded
// step of its own over the batch's stacks and pools. The fixed-row
// scenario: replies join and leave, the rows computed change from step to
// step, and each text equals the one Chat gives alone. When a's reply
// ends, b's rows move from slot 1 to slot 0 and a's conversation to slot
// 1, where its follow-up reads the state it kept. On a backend that
// writes a stack's first rows (ggml), more than one step is recorded.
func TestOnFixedRowsStepsOverTheFirstRowsGiveTheRepliesAlone(t *testing.T) {
	gate, first := engine.HoldByGate, engine.RowPrefix
	engine.HoldByGate, engine.RowPrefix = true, 1
	t.Cleanup(func() { engine.HoldByGate, engine.RowPrefix = gate, first })
	kinds := joinAndLeave(t, 24, true)
	if envvar.Getenv("MEMDOORLLM_BACKEND") == "ggml" && kinds["record"] < 2 {
		t.Errorf("steps %v: no step recorded over the first rows", kinds)
	}
}

// ON FIXED ROWS, A REPLY MOVED TO A FREE SLOT BEFORE IT IS THE REPLY ALONE.
//
// MEMDOORLLM_ROW_PREFIX=1: b's short reply begins on slot 0, a's joins on slot
// 1. When b's ends and is finished, a's rows move to slot 0 and b's
// conversation to slot 1, so the steps compute a's row and one held row,
// not three. a's reply goes on to its end; then b's follow-up joins on
// the slot its conversation moved to and reads the state it kept. Each
// text equals the one Chat gives alone; at least one reply was moved.
func TestOnFixedRowsAReplyMovedToAFreeSlotBeforeItIsTheReplyAlone(t *testing.T) {
	gate, first, fixed := engine.HoldByGate, engine.RowPrefix, fixedRows
	engine.HoldByGate, engine.RowPrefix, fixedRows = true, 1, true
	t.Cleanup(func() { engine.HoldByGate, engine.RowPrefix, fixedRows = gate, first, fixed })
	e := batchEngine(t, 3)
	sameKernels(t)
	short, long := Options{Temp: 0, MaxTokens: 8}, Options{Temp: 0, MaxTokens: 40}
	a := userPrompt("Name three prime numbers.")
	b := userPrompt("Write one sentence about the sea, and nothing else.")
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
	}
	followUp := func(reply string) []Message {
		return append(append([]Message{}, b...), Message{Role: "assistant", Content: reply}, Message{Role: "user", Content: "Now one about the sky."})
	}
	fresh()
	aloneB := e.Chat(b, short)
	aloneB2 := e.Chat(followUp(aloneB), short)
	fresh()
	aloneA := e.Chat(a, long)
	fresh()

	begin := func(m []Message, o Options) Reply {
		r, err := e.BeginChat(m, o, nil)
		if err != nil || r == nil {
			t.Fatalf("BeginChat: %v %v", r, err)
		}
		return r
	}
	kinds := map[string]int{}
	step := func(live ...Reply) {
		e.StepChats(live)
		kinds[e.slotDecoder.Ran()]++
	}
	rb := begin(b, short)
	step(rb)
	ra := begin(a, long)
	for !rb.Done() {
		step(rb, ra)
	}
	togetherB := e.FinishChat(rb)
	for i := 0; i < 6 && !ra.Done(); i++ {
		step(ra) // slot 0 is free: a's rows move there
	}
	if ra.(*chatGen).slot != 0 || e.slotPacks == 0 {
		t.Errorf("a's reply is on slot %d after %d moves, want slot 0 after one", ra.(*chatGen).slot, e.slotPacks)
	}
	rb2 := begin(followUp(togetherB), short)
	if got := rb2.(*chatGen).slot; got != 1 {
		t.Errorf("b's follow-up is on slot %d, its conversation moved to slot 1", got)
	}
	for !ra.Done() || !rb2.Done() {
		step(ra, rb2)
	}
	togetherA, togetherB2 := e.FinishChat(ra), e.FinishChat(rb2)
	t.Logf("steps: %v, %d moves", kinds, e.slotPacks)
	for _, c := range []struct{ name, alone, together string }{
		{"a", aloneA, togetherA}, {"b", aloneB, togetherB}, {"b's follow-up", aloneB2, togetherB2},
	} {
		t.Logf("%s alone    %q", c.name, c.alone)
		t.Logf("%s together %q", c.name, c.together)
		if c.alone != c.together {
			t.Errorf("%s:\n alone    %q\n together %q", c.name, c.alone, c.together)
		}
	}
}

// ON FIXED ROWS, A PROMPT READ IN SLICES WITH STEPS BETWEEN THEM GIVES THE
// REPLIES DECODED ALONE.
//
// MEMDOORLLM_PREFILL_SLICE=4 on fixed rows, held rows by their gates: a's reply
// decodes while b's prompt is read four tokens at a time, a step of a's
// reply between two slices; then a's follow-up is read the same way while
// b decodes. Each text equals the one Chat gives alone, and a's reply
// advanced while b's prompt was read.
func TestOnFixedRowsAPromptReadInSlicesWithStepsBetweenGivesTheRepliesAlone(t *testing.T) {
	gate, slice := engine.HoldByGate, prefillSlice
	engine.HoldByGate, prefillSlice = true, 4
	t.Cleanup(func() { engine.HoldByGate, prefillSlice = gate, slice })
	kinds := joinAndLeave(t, 24, true)
	t.Logf("steps %v", kinds)
}

// The same with MEMDOORLLM_ROW_PREFIX=1: the steps between two slices compute
// the slots in use.
func TestOnFixedRowsAPromptReadInSlicesOverTheSlotsInUseGivesTheRepliesAlone(t *testing.T) {
	gate, slice, first := engine.HoldByGate, prefillSlice, engine.RowPrefix
	engine.HoldByGate, prefillSlice, engine.RowPrefix = true, 4, 1
	t.Cleanup(func() { engine.HoldByGate, prefillSlice, engine.RowPrefix = gate, slice, first })
	kinds := joinAndLeave(t, 24, true)
	t.Logf("steps %v", kinds)
}

// ON FIXED ROWS, STEPS OVER THE FIRST ROWS OUTLAST A POOL MADE AGAIN.
//
// The scenario above with replies 600 tokens long in pools with 256 tokens
// of room past the longest row: the rows fill their pool, every row is
// stacked again, and the steps over the first rows are recorded again on
// the new stacks. Every reply has its text (the texts are not compared:
// see the test below).
func TestOnFixedRowsStepsOverTheFirstRowsOutlastAPoolMadeAgain(t *testing.T) {
	gate, first := engine.HoldByGate, engine.RowPrefix
	engine.HoldByGate, engine.RowPrefix = true, 1
	t.Cleanup(func() { engine.HoldByGate, engine.RowPrefix = gate, first })
	t.Setenv("MEMDOORLLM_POOL_SPARE", "256")
	joinAndLeave(t, 600, true)
}

// ON FIXED ROWS, A ROW THAT REACHES PAST ITS POOL IS GIVEN ROOM, THE ROWS
// LEFT IN THEIR STACKS.
//
// Replies 600 tokens long in pools with 256 tokens of room past the
// longest row (MEMDOORLLM_POOL_SPARE=256). A pool is made for the replies known
// then; a's follow-up, on a longer prompt, reaches past it. On a backend
// whose pools grow (ggml) the keys and values are copied to pools with
// room and the rows are not stacked again: one plain step, the first.
// Elsewhere the rows are taken back and stacked again, as before. Every
// reply has its text. The texts are not compared to the replies alone:
// past a few hundred tokens a near tie flips on the rounding of another
// batch size, on fixed rows and off them alike (2026-11-23).
func TestOnFixedRowsARowThatReachesPastItsPoolIsGivenRoom(t *testing.T) {
	t.Setenv("MEMDOORLLM_POOL_SPARE", "256")
	kinds := joinAndLeave(t, 600, true)
	t.Logf("steps %v", kinds)
	if envvar.Getenv("MEMDOORLLM_BACKEND") == "ggml" && kinds["plain"] != 1 {
		t.Errorf("steps %v: the rows were stacked again; want the pools given room", kinds)
	}
}

// MOVING ROWS, REPLIES THAT JOIN AND LEAVE ARE THE REPLIES DECODED ALONE.
//
// MEMDOORLLM_MOVE_ROWS=1: the rows stay in the batch's stacks while another
// slot is prefilled and when the batch changes; the next step builds its
// stacks from the old ones, and a reply that ends takes only its own row
// back. The fixed-row scenario, on stacks made again at every change:
// greedy, each text equals the one Chat gives alone.
func TestMovingRowsRepliesThatJoinAndLeaveAreTheRepliesAlone(t *testing.T) {
	moveRowsOn(t)
	joinAndLeave(t, 24, false)
}

// MOVING ROWS, THE FIRST STEP AFTER A JOIN IS RECORDED.
//
// The join-and-leave scenario: the rows that join are stacked and pooled
// before their first step (joinAhead), and that step is recorded. No step
// runs plain, and each text equals the one Chat gives alone.
func TestMovingRowsTheFirstStepAfterAJoinIsRecorded(t *testing.T) {
	moveRowsOn(t)
	kinds := joinAndLeave(t, 24, false)
	t.Logf("steps %v", kinds)
	if envvar.Getenv("MEMDOORLLM_BACKEND") == "ggml" && kinds["plain"] != 0 {
		t.Errorf("steps %v: a step ran plain; want the first step after each join recorded", kinds)
	}
}

// MOVING ROWS, A PROMPT READ IN SLICES WITH STEPS BETWEEN GIVES THE REPLIES
// ALONE.
//
// MEMDOORLLM_PREFILL_SLICE on moving rows: a prompt is read 4 tokens at a time
// and the reply decoding takes a step between two slices, on the batch's
// recorded step, kept while the other slot reads. The join-and-leave
// scenario: each text equals the one Chat gives alone, its prompt read in
// the same slices.
func TestMovingRowsAPromptReadInSlicesWithStepsBetweenGivesTheRepliesAlone(t *testing.T) {
	moveRowsOn(t)
	slice := prefillSlice
	prefillSlice = 4
	t.Cleanup(func() { prefillSlice = slice })
	joinAndLeave(t, 24, false)
}

// MOVING ROWS, A PROMPT THAT COMES BEFORE THE BATCH'S STEP IS RECORDED IS
// STILL READ IN SLICES.
//
// A reply has decoded one step, run plain, when a second prompt comes: the
// batch has no recorded step yet. Its next steps run first, until it is
// recorded, then the prompt is read 4 tokens at a time with steps between.
// Each text equals the one Chat gives alone, and the first reply got its
// tokens while the second prompt was read.
func TestMovingRowsAPromptBeforeTheStepIsRecordedIsReadInSlicesAfterItIs(t *testing.T) {
	moveRowsOn(t)
	// The first step after a join run plain, as with
	// MEMDOORLLM_RECORD_AT_JOIN=0: recorded at once, the batch has its step
	// when the second prompt comes.
	atJoin := qwen35.SetRecordAtJoin(false)
	t.Cleanup(func() { qwen35.SetRecordAtJoin(atJoin) })
	slice := prefillSlice
	prefillSlice = 4
	t.Cleanup(func() { prefillSlice = slice })
	e := batchEngine(t, 3)
	sameKernels(t)
	opts := Options{Temp: 0, MaxTokens: 24}
	a := userPrompt("Name three prime numbers.")
	b := userPrompt("Write one sentence about the sea, and nothing else.")
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		e.session.PrefillChunk = prefillSlice
	}
	fresh()
	aloneA := e.Chat(a, opts)
	fresh()
	aloneB := e.Chat(b, opts)
	fresh()
	ra, err := e.BeginChat(a, opts, nil)
	if err != nil || ra == nil {
		t.Fatalf("BeginChat a: %v %v", ra, err)
	}
	e.StepChats([]Reply{ra}) // one step, plain: nothing recorded
	before := ra.(*chatGen).g.Len()
	rb, err := e.BeginChat(b, opts, nil)
	if err != nil || rb == nil {
		t.Fatalf("BeginChat b: %v %v", rb, err)
	}
	if got := ra.(*chatGen).g.Len() - before; got < 4 {
		t.Errorf("the first reply got %d tokens while the second prompt was read, want the steps before and between its slices", got)
	}
	live := []Reply{ra, rb}
	out := map[Reply]string{}
	for len(live) > 0 {
		e.StepChats(live)
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				out[live[j]] = e.FinishChat(live[j])
				live = slices.Delete(live, j, j+1)
			}
		}
	}
	if out[ra] != aloneA || out[rb] != aloneB {
		t.Errorf("a %q, alone %q\nb %q, alone %q", out[ra], aloneA, out[rb], aloneB)
	}
}

// MOVING ROWS, A REPLY THAT ENDS WHILE A PROMPT IS READ IN SLICES IS
// FINISHED AFTER IT.
//
// A reply of 8 tokens decodes; a second prompt is read 4 tokens at a time,
// and the steps between its slices end the first reply. The engine takes
// its row back then (settleEndedBetween), and the server finishes it after
// the prompt. Both texts are the ones Chat gives alone.
func TestMovingRowsAReplyThatEndsWhileAPromptIsReadInSlicesIsFinishedAfterIt(t *testing.T) {
	moveRowsOn(t)
	slice := prefillSlice
	prefillSlice = 4
	t.Cleanup(func() { prefillSlice = slice })
	e := batchEngine(t, 3)
	sameKernels(t)
	short, long := Options{Temp: 0, MaxTokens: 8}, Options{Temp: 0, MaxTokens: 12}
	a := userPrompt("Name three prime numbers.")
	b := userPrompt("Write one sentence about the sea, and nothing else. Keep it under twenty words, and do not use the word blue.")
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		e.session.PrefillChunk = prefillSlice
	}
	fresh()
	aloneA := e.Chat(a, short)
	fresh()
	aloneB := e.Chat(b, long)
	fresh()
	ra, err := e.BeginChat(a, short, nil)
	if err != nil || ra == nil {
		t.Fatalf("BeginChat a: %v %v", ra, err)
	}
	for i := 0; i < 3; i++ { // plain, recorded, replayed: the steps between slices replay it
		e.StepChats([]Reply{ra})
	}
	rb, err := e.BeginChat(b, long, nil) // its slices' steps end a
	if err != nil || rb == nil {
		t.Fatalf("BeginChat b: %v %v", rb, err)
	}
	if !ra.Done() {
		t.Fatalf("the first reply did not end while the second prompt was read: the test wants a longer prompt")
	}
	togetherA := e.FinishChat(ra)
	live := []Reply{rb}
	for !rb.Done() {
		e.StepChats(live)
	}
	togetherB := e.FinishChat(rb)
	if togetherA != aloneA || togetherB != aloneB {
		t.Errorf("a %q, alone %q\nb %q, alone %q", togetherA, aloneA, togetherB, aloneB)
	}
}

// MOVING ROWS, THE OTHER REPLIES STEP ON BETWEEN A PROMPT'S SLICES WHEN ONE
// ENDS THERE (#369).
//
// Two replies decode, one of 8 tokens and one of 40; a third prompt is read
// 4 tokens at a time, and the steps between its slices end the short
// reply. Its row is taken back then, and the long reply goes on stepping
// for the rest of the prompt: before, no step ran once the short reply
// ended. Every text is the one Chat gives alone.
func TestMovingRowsTheOtherRepliesStepOnWhenOneEndsBetweenSlices(t *testing.T) {
	moveRowsOn(t)
	slice := prefillSlice
	prefillSlice = 4
	t.Cleanup(func() { prefillSlice = slice })
	e := batchEngine(t, 3)
	sameKernels(t)
	short, long := Options{Temp: 0, MaxTokens: 8}, Options{Temp: 0, MaxTokens: 40}
	a := userPrompt("Name three prime numbers.")
	c := userPrompt("Count from one to twenty in words.")
	b := userPrompt("Write one sentence about the sea, and nothing else. Keep it under twenty words, do not use the word blue, and do not mention any fish, boats or birds at all.")
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		e.session.PrefillChunk = prefillSlice
	}
	fresh()
	aloneA := e.Chat(a, short)
	fresh()
	aloneC := e.Chat(c, long)
	fresh()
	aloneB := e.Chat(b, short)
	fresh()
	ra, err := e.BeginChat(a, short, nil)
	if err != nil || ra == nil {
		t.Fatalf("BeginChat a: %v %v", ra, err)
	}
	rc, err := e.BeginChat(c, long, nil)
	if err != nil || rc == nil {
		t.Fatalf("BeginChat c: %v %v", rc, err)
	}
	for i := 0; i < 3; i++ { // plain, recorded, replayed: the steps between slices replay it
		e.StepChats([]Reply{ra, rc})
	}
	beforeA, beforeC := ra.(*chatGen).g.Len(), rc.(*chatGen).g.Len()
	rb, err := e.BeginChat(b, short, nil) // its slices' steps end a
	if err != nil || rb == nil {
		t.Fatalf("BeginChat b: %v %v", rb, err)
	}
	if !ra.Done() {
		t.Fatalf("the short reply did not end while the third prompt was read: the test wants a longer prompt")
	}
	gotA, gotC := ra.(*chatGen).g.Len()-beforeA, rc.(*chatGen).g.Len()-beforeC
	t.Logf("while the prompt was read: the short reply %d tokens, the long one %d", gotA, gotC)
	if !rc.Done() && gotC <= gotA+1 {
		t.Errorf("the long reply got %d tokens while the prompt was read, the short one %d: no step ran after it ended", gotC, gotA)
	}
	after := e.SlicesBetween()
	t.Logf("the prompt's slices: %v", after)
	if after["stepped"] == 0 || after["a reply ended and waits for the prompt"] > 0 {
		t.Errorf("the prompt's slices by what followed them: %v, want steps and none waiting for an ended reply", after)
	}
	out := map[Reply]string{ra: e.FinishChat(ra)}
	live := []Reply{rc, rb}
	for len(live) > 0 {
		e.StepChats(live)
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				out[live[j]] = e.FinishChat(live[j])
				live = slices.Delete(live, j, j+1)
			}
		}
	}
	if out[ra] != aloneA || out[rc] != aloneC || out[rb] != aloneB {
		t.Errorf("a %q, alone %q\nc %q, alone %q\nb %q, alone %q", out[ra], aloneA, out[rc], aloneC, out[rb], aloneB)
	}
}

// MOVING ROWS, A ROW THAT FILLS ITS POOL IS POOLED AGAIN.
//
// MEMDOORLLM_MOVE_ROWS=1, replies 600 tokens long in pools with 256 tokens of
// room past the longest row: the rows fill their pool and are pooled again
// from the old pool while they stay lent to it. Every reply has its text.
func TestMovingRowsARowThatFillsItsPoolIsPooledAgain(t *testing.T) {
	moveRowsOn(t)
	t.Setenv("MEMDOORLLM_POOL_SPARE", "256")
	joinAndLeave(t, 600, false)
}

// MOVING ROWS, REPLIES THAT ALL END ON ONE STEP ARE THE REPLIES ALONE.
//
// Four replies reach their token limit on the same step: every row comes
// back at once, layer by layer (finishSlot, everyReplyDone), not one reply
// at a time beside the others' stacks. Each text equals the one Chat gives
// alone, and so do the texts of a second batch on the same slots.
func TestMovingRowsRepliesThatAllEndOnOneStepAreTheRepliesAlone(t *testing.T) {
	moveRowsOn(t)
	sameKernels(t)
	e := batchEngine(t, 4)
	batches := [][][]Message{{
		userPrompt("Count from one to forty in words."),
		userPrompt("List twenty animals, one a line."),
		userPrompt("Write a long paragraph about the sea."),
		userPrompt("Recite the alphabet twice, a letter a line."),
	}, {
		userPrompt("List twenty colours, one a line."),
		userPrompt("Count from fifty down to ten in words."),
		userPrompt("Write a long paragraph about a mountain."),
		userPrompt("List twenty cities, one a line."),
	}}
	opts := Options{Temp: 0, MaxTokens: 12}
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
	}
	var alone [][]string
	var aloneIDs [][][]int32
	for _, prompts := range batches {
		var a []string
		var aIDs [][]int32
		for _, p := range prompts {
			fresh()
			a = append(a, e.Chat(p, opts))
			aIDs = append(aIDs, slices.Clone(e.session.IDs))
		}
		alone, aloneIDs = append(alone, a), append(aloneIDs, aIDs)
	}
	fresh()
	for b, prompts := range batches {
		together, ids := decodeTogetherIDs(t, e, prompts, opts)
		if !e.allReleased {
			t.Errorf("batch %d: the rows were not taken back at once", b)
		}
		for i := range prompts {
			if together[i] == alone[b][i] {
				continue
			}
			if why, ok := partedAtATie(e, aloneIDs[b][i], ids[i]); ok {
				t.Logf("batch %d prompt %d: %s", b, i, why)
			} else {
				t.Errorf("batch %d prompt %d:\n alone    %q\n together %q", b, i, alone[b][i], together[i])
			}
		}
	}
}

// ROOMY ROWS, REPLIES THAT JOIN AND LEAVE IN ANY ORDER ARE THE REPLIES ALONE.
//
// Six replies of different lengths begin at different steps: one joins a
// stack with a row to spare, one a stack with none (made again, larger),
// the first row leaves first and the rows after it move down, the last
// replies decode in a stack mostly empty (made again, smaller). Each text
// equals the one Chat gives alone.
func TestRoomyRowsRepliesThatJoinAndLeaveInAnyOrderAreTheRepliesAlone(t *testing.T) {
	moveRowsOn(t)
	was := engine.RoomyRows
	engine.RoomyRows = true
	t.Cleanup(func() { engine.RoomyRows = was })
	sameKernels(t)
	e := batchEngine(t, 6)
	if _, ok := e.bk.(engine.PrefixWriter); !ok {
		t.Skip("the backend's steps do not address a stack's first rows")
	}
	inPlace := qwen35.JoinsInPlace()
	t.Cleanup(func() {
		if qwen35.JoinsInPlace() == inPlace {
			t.Error("no conversation joined a stack in place")
		}
	})
	prompts := [][]Message{
		userPrompt("Name three prime numbers."),
		userPrompt("Write one sentence about the sea, and nothing else."),
		userPrompt("Count from one to twenty in words."),
		userPrompt("List ten animals, one a line."),
		userPrompt("What is 12 times 12? Answer with the number."),
		userPrompt("Recite the alphabet, a letter a line."),
	}
	tokens := []int{6, 30, 12, 24, 9, 18}
	beginAt := []int{0, 0, 3, 5, 10, 14}
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
	}
	alone := make([]string, len(prompts))
	for i, p := range prompts {
		fresh()
		alone[i] = e.Chat(p, Options{Temp: 0, MaxTokens: tokens[i]})
	}
	fresh()
	together := make([]string, len(prompts))
	var live []Reply
	var at []int
	for step, begun := 0, 0; begun < len(prompts) || len(live) > 0; step++ {
		for i := range prompts {
			if beginAt[i] != step {
				continue
			}
			r, err := e.BeginChat(prompts[i], Options{Temp: 0, MaxTokens: tokens[i]}, nil)
			if err != nil || r == nil {
				t.Fatalf("BeginChat %d: %v %v", i, r, err)
			}
			begun++
			live, at = append(live, r), append(at, i)
		}
		if len(live) > 0 {
			e.StepChats(live)
		}
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				together[at[j]] = e.FinishChat(live[j])
				live, at = slices.Delete(live, j, j+1), slices.Delete(at, j, j+1)
			}
		}
	}
	for i := range prompts {
		if together[i] != alone[i] {
			t.Errorf("prompt %d:\n alone    %q\n together %q", i, alone[i], together[i])
		}
	}
}

func moveRowsOn(t *testing.T) {
	// Fixed rows are on by default for Qwen3.5 from 2 streams on CUDA
	// (defaults.go), set when the engine opens: without this the moving-rows
	// tests ran on fixed rows there, and a follow-up packed to another slot
	// failed TestMovingRowsRepliesThatJoinAndLeaveAreTheRepliesAlone (#369).
	t.Setenv("MEMDOORLLM_FIXED_ROWS", "0")
	was, wasFixed := engine.MoveRows, fixedRows
	engine.MoveRows, fixedRows = true, false // an engine opened before set it
	t.Cleanup(func() { engine.MoveRows, fixedRows = was, wasFixed })
}

// joinAndLeave decodes the replies of the fixed-row and moving-row tests
// (fixed: on fixed rows) and returns how its steps ran; the texts must be
// the replies alone when maxTokens is short enough for no near tie to flip.
// sameKernels keeps ggml-cuda's quantized matmul one kernel family whatever
// the rows: the few-row MMQ (memdoorllm#169, 4 to 24 rows) off. These tests
// compare a reply decoded alone, one row on MMVQ, with the same reply
// decoded among others, token for token; the few-row kernel sums in
// another order, so a greedy reply parts from the one alone after a few
// tokens (5 tests on an RTX 5090 since #169, none with it off). A no-op on
// another backend.
func sameKernels(t *testing.T) {
	t.Helper()
	if ggmlFastPath == nil {
		return
	}
	ggmlFastPath("MEMDOORLLM_MMQ_FEW", false, 0)
	t.Cleanup(func() {
		if v, set := envvar.Lookup("MEMDOORLLM_MMQ_FEW"); !set || v == "1" {
			ggmlFastPath("MEMDOORLLM_MMQ_FEW", true, 1)
		}
	})
}

func joinAndLeave(t *testing.T, maxTokens int, fixed bool) map[string]int {
	old := fixedRows
	fixedRows = fixed
	t.Cleanup(func() { fixedRows = old })
	e := batchEngine(t, 3)
	sameKernels(t)
	opts := Options{Temp: 0, MaxTokens: maxTokens}
	a := userPrompt("Name three prime numbers.")
	b := userPrompt("Write one sentence about the sea, and nothing else.")
	if maxTokens > 100 {
		a = userPrompt("Name three prime numbers, then explain at length why each is prime.")
		b = userPrompt("Write a long story about the sea.")
	}
	fresh := func() {
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		// A prompt read in slices is compared with the same slices read
		// alone: on a GPU the slices' sums round otherwise than the whole
		// prompt's, and a near tie flips (RTX 5090, 2026-12-02).
		e.session.PrefillChunk = max(prefillSlice, 0)
	}
	followUp := func(reply string) []Message {
		return append(append([]Message{}, a...), Message{Role: "assistant", Content: reply}, Message{Role: "user", Content: "Now name three more."})
	}
	fresh()
	ids := map[string][]int32{}
	aloneA := e.Chat(a, opts)
	ids["a alone"] = slices.Clone(e.session.IDs)
	aloneA2 := e.Chat(followUp(aloneA), opts)
	ids["a's follow-up alone"] = slices.Clone(e.session.IDs)
	fresh()
	aloneB := e.Chat(b, opts)
	ids["b alone"] = slices.Clone(e.session.IDs)
	fresh()

	kinds := map[string]int{}
	begin := func(m []Message) Reply {
		r, err := e.BeginChat(m, opts, nil)
		if err != nil || r == nil {
			t.Fatalf("BeginChat: %v %v", r, err)
		}
		return r
	}
	step := func(live []Reply) {
		e.StepChats(live)
		kinds[e.slotDecoder.Ran()]++
	}
	ra := begin(a)
	for i := 0; i < 6; i++ {
		step([]Reply{ra})
	}
	rb := begin(b) // joins while a decodes
	live := []Reply{ra, rb}
	out := map[Reply]string{}
	for !ra.Done() {
		step(live)
		if !fixed && rb.Done() && slices.Contains(live, rb) {
			// Off fixed rows a reply is finished once it is done, as the
			// server does: the next step leaves its row out of the stacks.
			out[rb], ids["b together"] = finishWithIDs(e, rb)
			live = slices.DeleteFunc(live, func(r Reply) bool { return r == rb })
		}
	}
	togetherA, idsA := finishWithIDs(e, ra) // a's row is held from here
	ids["a together"] = idsA
	ra2 := begin(followUp(togetherA))
	if engine.RowPrefix == 0 && ra2.(*chatGen).slot != ra.(*chatGen).slot { // packed slots move a conversation
		t.Errorf("the follow-up is on slot %d, the first turn was on %d", ra2.(*chatGen).slot, ra.(*chatGen).slot)
	}
	live = []Reply{ra2}
	if _, done := out[rb]; !done {
		live = []Reply{rb, ra2}
	}
	for len(live) > 0 {
		step(live)
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				name := map[Reply]string{rb: "b together", ra2: "a's follow-up together"}[live[j]]
				out[live[j]], ids[name] = finishWithIDs(e, live[j])
				live = slices.Delete(live, j, j+1)
			}
		}
	}
	t.Logf("steps: %v", kinds)
	for _, c := range []struct{ name, alone, together string }{
		{"a", aloneA, togetherA}, {"b", aloneB, out[rb]}, {"a's follow-up", aloneA2, out[ra2]},
	} {
		t.Logf("%s alone    %q", c.name, c.alone)
		t.Logf("%s together %q", c.name, c.together)
		if c.together == "" {
			t.Errorf("%s: no text", c.name)
		}
		if maxTokens <= 100 && c.alone != c.together {
			if why, ok := partedAtATie(e, ids[c.name+" alone"], ids[c.name+" together"]); ok {
				t.Logf("%s: %s", c.name, why)
				continue
			}
			t.Errorf("%s:\n alone    %q\n together %q", c.name, c.alone, c.together)
		}
	}
	return kinds
}

// A CONVERSATION MOVED OFF THE DEVICE FOR ROOM LEAVES THE REPLIES DECODING
// AS THEY WERE, AND GOES ON AS IF IT HAD STAYED.
//
// A conversation waits on its slot for its next call. A reply decodes and a
// second prompt is read beside it; the second time, the backend's layouts
// fail as on a full device while that prompt is read. The backend is given
// the waiting conversation, the least recently used, and goes on: both
// replies are the replies of the first time. On a backend that copies to
// host memory the conversation is there, its slot still its own, and its
// next turn is the turn it gives when it never left the device. With no host
// memory to take (MEMDOORLLM_PARK_MB=0) it is dropped, its slot empty, and
// its next turn is read from its first token and is the same turn.
func TestAConversationGivenUpForRoomLeavesTheRepliesDecodingAsTheyWere(t *testing.T) {
	e := batchEngine(t, 4)
	fail, ok := e.bk.(interface{ FailAllocs(int) })
	if !ok {
		t.Skip("the backend's layouts cannot be failed")
	}
	if _, ok := e.bk.(engine.RoomMaker); !ok {
		t.Skip("the backend asks nobody for room")
	}
	_, parks := e.bk.(engine.HostNower)
	opts := Options{Temp: 0, MaxTokens: 24}
	waiting := userPrompt("Name three colours of the rainbow, in one line.")
	a := userPrompt("Count from 1 to 30, one number per line.")
	b := userPrompt("List the days of the week, one per line.")
	// run returns the waiting conversation's reply, the two replies decoded
	// beside it, its next turn, and how many conversations were on the
	// device and in host memory when the two replies ended.
	run := func(failing bool) (w, ra, rb, next string, onDevice, inHost int) {
		e.ResetSessions()
		w = decodeTogether(t, e, [][]Message{waiting}, opts)[0]
		ga, err := e.BeginChat(a, opts, nil)
		if err != nil || ga == nil {
			t.Fatalf("BeginChat a: %v %v", ga, err)
		}
		for i := 0; i < 3; i++ {
			e.StepChats([]Reply{ga})
		}
		if failing {
			fail.FailAllocs(2) // the layout, and the layout after the reclaim
		}
		gb, err := e.BeginChat(b, opts, nil)
		fail.FailAllocs(0)
		if err != nil || gb == nil {
			t.Fatalf("BeginChat b (failing: %v): %v %v", failing, gb, err)
		}
		live := []Reply{ga, gb}
		out := map[Reply]string{}
		for len(live) > 0 {
			e.StepChats(live)
			for j := len(live) - 1; j >= 0; j-- {
				if live[j].Done() {
					out[live[j]] = e.FinishChat(live[j])
					live = slices.Delete(live, j, j+1)
				}
			}
		}
		for _, s := range e.slots {
			switch {
			case s == nil || s.Caches == nil:
			case s.Parked():
				inHost++
			default:
				onDevice++
			}
		}
		turn := append(append([]Message{}, waiting...), Message{Role: "assistant", Content: w}, Message{Role: "user", Content: "Now name three more, in one line."})
		next = decodeTogether(t, e, [][]Message{turn}, opts)[0]
		return w, out[ga], out[gb], next, onDevice, inHost
	}
	w0, a0, b0, next0, onDevice, inHost := run(false)
	if onDevice != 3 || inHost != 0 {
		t.Fatalf("with room: %d conversations on the device, %d in host memory, want 3 and 0", onDevice, inHost)
	}
	same := func(name string, w, ra, rb, next string) {
		t.Helper()
		if w != w0 || ra != a0 || rb != b0 {
			t.Errorf("%s, the replies:\n waiting %q / %q\n a %q / %q\n b %q / %q", name, w0, w, a0, ra, b0, rb)
		}
		if next != next0 {
			t.Errorf("%s, the waiting conversation's next turn: %q, want %q", name, next, next0)
		}
	}
	if parks && parkBudget > 0 {
		w, ra, rb, next, onDevice, inHost := run(true)
		if onDevice != 2 || inHost != 1 {
			t.Errorf("moved to host memory: %d conversations on the device, %d in host memory, want 2 and 1", onDevice, inHost)
		}
		same("moved to host memory", w, ra, rb, next)
	}
	was := parkBudget
	parkBudget = 0
	defer func() { parkBudget = was }()
	w, ra, rb, next, onDevice, inHost := run(true)
	if onDevice != 2 || inHost != 0 {
		t.Errorf("dropped: %d conversations on the device, %d in host memory, want 2 and 0", onDevice, inHost)
	}
	same("dropped", w, ra, rb, next)
}

// THE CONVERSATION A PROMPT STARTED FROM STAYS ON THE DEVICE WHILE THAT
// PROMPT IS READ.
//
// Three conversations share a system prompt. The first two read it, the
// first takes another turn, so the second, marked where the two part, is
// the least recently used. The third starts from the second's mark, its
// keys and values slices of the second's, and the backend's layouts fail as
// on a full device while its prompt is read. The backend was given the
// second, the least recently used waiting conversation, and freed what the
// third's prompt had recorded and not computed: on an RTX 5090, 8 agents of
// the 27B, "CUDA error: an illegal memory access" and the server gone
// (2026-12-05). It is given the first instead: the second is still on the
// device, and the third's reply is the one it gives with room.
func TestTheConversationAPromptStartedFromStaysOnTheDeviceWhileThePromptIsRead(t *testing.T) {
	e := batchEngine(t, 4)
	fail, ok := e.bk.(interface{ FailAllocs(int) })
	if !ok {
		t.Skip("the backend's layouts cannot be failed")
	}
	if _, ok := e.bk.(engine.RoomMaker); !ok {
		t.Skip("the backend asks nobody for room")
	}
	if _, ok := e.bk.(engine.HostKeeper); !ok {
		t.Skip("the backend keeps no mark in host memory")
	}
	system := strings.Repeat("You are a careful assistant. Answer briefly, in one short line, and never explain. ", 30)
	conv := func(user string) []Message {
		return []Message{{Role: "system", Content: system}, {Role: "user", Content: user}}
	}
	opts := Options{Temp: 0, MaxTokens: 16}
	was := forkPrefix
	forkPrefix = true
	t.Cleanup(func() { forkPrefix = was })
	run := func(failing bool) (third string, forked int, second *qwen.Session) {
		e.ResetSessions()
		e.forked = 0
		first := conv("Name three prime numbers.")
		a := decodeTogether(t, e, [][]Message{first}, opts)[0]
		held := map[*qwen.Session]bool{}
		for _, s := range e.slots {
			held[s] = s != nil && s.Caches != nil
		}
		decodeTogether(t, e, [][]Message{conv("Name three colours of the rainbow.")}, opts)
		for _, s := range e.slots {
			if s != nil && s.Caches != nil && !held[s] {
				second = s
			}
		}
		decodeTogether(t, e, [][]Message{append(first, Message{Role: "assistant", Content: a}, Message{Role: "user", Content: "Name three more."})}, opts)
		if failing {
			fail.FailAllocs(2) // the layout, and the layout after the reclaim
		}
		r, err := e.BeginChat(conv("Name three days of the week."), opts, nil)
		fail.FailAllocs(0)
		if err != nil || r == nil {
			t.Fatalf("BeginChat of the third (failing: %v): %v %v", failing, r, err)
		}
		live := []Reply{r}
		for !r.Done() {
			e.StepChats(live)
		}
		return e.FinishChat(r), e.forked, second
	}
	want, forked, _ := run(false)
	if forked != 1 {
		t.Fatalf("with room: %d conversations started from another, want 1 (the third, from the second)", forked)
	}
	got, forked, second := run(true)
	if forked != 1 {
		t.Fatalf("with no room: %d conversations started from another, want 1", forked)
	}
	if second == nil || second.Caches == nil || second.Parked() {
		t.Errorf("the conversation the third started from was given up while the third's prompt was read")
	}
	if got != want {
		t.Errorf("the third's reply with no room: %q, want %q", got, want)
	}
}

// A CONVERSATION THAT BEGINS WITH THE SYSTEM PROMPT ANOTHER READ STARTS
// FROM IT.
//
// Three conversations share a system prompt of a few hundred tokens. The
// first reads it. The second reads it too, and is marked where it parts from
// the first. The third starts from the second's mark, its keys and values
// copied, and reads only what follows: its reply and its next turn are the
// ones it gives when it reads the whole prompt itself (MEMDOORLLM_FORK_PREFIX=0),
// and so are the others'. Once with each conversation waiting on its slot
// when the next begins, once with the second still decoding in its batch
// when the third starts from it.
func TestAConversationStartsFromTheSystemPromptAnotherConversationRead(t *testing.T) {
	e := batchEngine(t, 4)
	if _, ok := e.bk.(engine.HostKeeper); !ok {
		t.Skip("the backend keeps no mark in host memory")
	}
	system := strings.Repeat("You are a careful assistant. Answer briefly, in one short line, and never explain. ", 30)
	conv := func(user string) []Message {
		return []Message{{Role: "system", Content: system}, {Role: "user", Content: user}}
	}
	users := []string{"Name three prime numbers.", "Name three colours of the rainbow.", "Name three days of the week."}
	opts := Options{Temp: 0, MaxTokens: 16}
	run := func(fork, together bool) (out []string, forked int) {
		was := forkPrefix
		forkPrefix = fork
		defer func() { forkPrefix = was }()
		e.ResetSessions()
		e.forked = 0
		if together {
			var live []Reply
			replies := map[Reply]int{}
			out = make([]string, len(users))
			for i, u := range users {
				r, err := e.BeginChat(conv(u), opts, nil)
				if err != nil || r == nil {
					t.Fatalf("BeginChat %d: %v %v", i, r, err)
				}
				replies[r] = i
				live = append(live, r)
				e.StepChats(live) // the ones begun decode a step before the next begins
			}
			for len(live) > 0 {
				for j := len(live) - 1; j >= 0; j-- {
					if live[j].Done() {
						out[replies[live[j]]] = e.FinishChat(live[j])
						live = slices.Delete(live, j, j+1)
					}
				}
				if len(live) > 0 {
					e.StepChats(live)
				}
			}
		} else {
			for _, u := range users {
				out = append(out, decodeTogether(t, e, [][]Message{conv(u)}, opts)[0])
			}
		}
		next := append(conv(users[2]), Message{Role: "assistant", Content: out[2]}, Message{Role: "user", Content: "Name three more."})
		out = append(out, decodeTogether(t, e, [][]Message{next}, opts)[0])
		return out, e.forked
	}
	for _, together := range []bool{false, true} {
		name := "one after another"
		if together {
			name = "the second still decoding"
		}
		want, n := run(false, together)
		if n != 0 {
			t.Fatalf("%s, turned off: %d conversations started from another", name, n)
		}
		got, n := run(true, together)
		if n != 1 {
			t.Errorf("%s: %d conversations started from another's system prompt, want 1 (the third, from the second)", name, n)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("%s, reply %d: %q, want %q", name, i, got[i], want[i])
			}
		}
		t.Logf("%s: %q", name, got)
	}
}
