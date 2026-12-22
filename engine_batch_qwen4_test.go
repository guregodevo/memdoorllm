package llm

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// qwen4Engine is an Engine on the tiny Qwen4 model of qwen35's tests, on
// this build's backend, with no tokenizer: the slots are driven by their
// sessions. The model is its description's, as Open loads it.
func qwen4Engine(t *testing.T) *Engine {
	t.Helper()
	dir := filepath.Join("qwen35", "testdata", "qwen4", "tiny-f32")
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	d, err := blocks.InferDir(dir)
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
	m, err := qwen35.LoadDescribed(b, st, cfg, d)
	if err != nil {
		t.Skip(err)
	}
	pinAll(b)
	return &Engine{bk: b, q35: m, session: m.NewSession()}
}

// QWEN4 READS THE PROMPTS WAITING IN ONE FORWARD, AND ASKS FOR ITS ROOM.
//
// With MEMDOORLLM_PROMPT_ROWS=1 the prompts BeginChats is given are set
// aside and read in one forward (qwen35.Model.PrefillRows), each reply's
// first token its next step's. Four requests on three slots: three are
// read together, the fourth finds no slot. The replies are the ones the
// prompts read one at a time give.
//
// The forward's memory is asked of the device before it is taken
// (promptRoom, AGENTS.md rule 19): with room for one prompt's tokens and
// not two, no prompt is set aside with another, each is read alone, and
// the replies are the same. With MEMDOORLLM_PREFILL_ALL=2 two begin and the
// others wait for the next step (startsBeforeStep).
func TestQwen4ReadsThePromptsWaitingInOneForwardAndAsksForItsRoom(t *testing.T) {
	// The runs compared keep one JIT plan: a site tuned between them (its
	// first run's steps) changes the kernel and the tiny model's near ties
	// with it (a box with no plans on disk, 2026-12-18).
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	e := qwen4Engine(t)
	withParallel(t, 3)
	oldLate := beginLate
	beginLate = true
	oldFree := stackFree
	t.Cleanup(func() { beginLate, stackFree = oldLate, oldFree })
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
		{ids: promptOf(12, 7), maxTok: 3},
		{ids: promptOf(7, 8), maxTok: 6},
		{ids: promptOf(10, 9), maxTok: 5},
		{ids: promptOf(9, 5), maxTok: 4},
	}
	decode := func(together string) ([][]int32, []error, int) {
		t.Setenv("MEMDOORLLM_PROMPT_ROWS", together)
		read := e.readTogether
		mlxComputeMu.Lock()
		rs, errs := e.beginAll(qs, make([]error, len(qs)))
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
	want, wantErrs, n := decode("0")
	if n != 0 {
		t.Fatalf("with the flag off %d prompts were read together", n)
	}
	check := func(name string, got [][]int32, errs []error) {
		t.Helper()
		for i := range qs {
			if (errs[i] == nil) != (wantErrs[i] == nil) {
				t.Errorf("%s, request %d: error %v, read one at a time %v", name, i, errs[i], wantErrs[i])
			} else if !slices.Equal(got[i], want[i]) {
				t.Errorf("%s, request %d: reply %v, read one at a time %v", name, i, got[i], want[i])
			}
		}
	}
	got, errs, n := decode("1")
	if n != 3 {
		t.Errorf("%d prompts read together, want 3", n)
	}
	check("read together", got, errs)

	// Room for the working reserve and 13 tokens: any one prompt, no two.
	stackFree = func(engine.Backend) int64 { return int64(workingBytes) + e.q35.PromptBytes(13) }
	got, errs, n = decode("1")
	if n != 0 {
		t.Errorf("with no room for two prompts, %d were read together", n)
	}
	check("no room for two", got, errs)

	// MEMDOORLLM_PREFILL_ALL=2: two requests begin before a step, the
	// others are sent back to wait for it, as the server begins two a
	// round when it reads prompts one at a time.
	stackFree = oldFree
	t.Setenv("MEMDOORLLM_PREFILL_ALL", "2")
	got, errs, n = decode("1")
	if n != 2 {
		t.Errorf("two begun before a step: %d read together, want 2", n)
	}
	for i := range qs {
		if i < 2 {
			if !slices.Equal(got[i], want[i]) {
				t.Errorf("two begun before a step, request %d: reply %v, read one at a time %v", i, got[i], want[i])
			}
		} else if !errors.Is(errs[i], ErrNoRoomUntilStep) {
			t.Errorf("two begun before a step, request %d: %v, want ErrNoRoomUntilStep", i, errs[i])
		}
	}
}

// QWEN4 READS TOGETHER THE TURNS THAT GO ON WITH THEIR CONVERSATIONS.
//
// Agents send each turn as the conversation so far and a few tokens more:
// with MEMDOORLLM_PROMPT_ROWS=1 such turns waiting together are read in one
// forward, each after what its slot holds (leftToRead, qwen.BeginLateRows),
// its row taken out of the batch's stacks first as beginSlot takes it. Three
// conversations begun, then a turn on each of 3 to 5 new tokens, all
// within the tiny model's indexer budget of 16 (past it PrefillRows reads
// nothing): read together, the replies of both rounds are the ones read
// one at a time give, on engines of their own.
func TestQwen4ReadsTogetherTheTurnsThatGoOn(t *testing.T) {
	withParallel(t, 3)
	oldLate, oldMin := beginLate, qwen.SetMarkMinTokens(4)
	beginLate = true
	t.Cleanup(func() { beginLate = oldLate; qwen.SetMarkMinTokens(oldMin) })
	promptOf := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	first := []encodedChat{
		{ids: promptOf(6, 7), maxTok: 3},
		{ids: promptOf(4, 8), maxTok: 4},
		{ids: promptOf(5, 9), maxTok: 3},
	}
	run := func(together string) (replies [2][][]int32, read [2]int) {
		t.Setenv("MEMDOORLLM_PROMPT_ROWS", together)
		e := qwen4Engine(t)
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		qs := first
		for round := range 2 {
			before := e.readTogether
			mlxComputeMu.Lock()
			rs, errs := e.beginAll(qs, make([]error, len(qs)))
			mlxComputeMu.Unlock()
			got := make([][]int32, len(qs))
			var live []Reply
			at := map[Reply]int{}
			for i, r := range rs {
				if errs[i] != nil {
					t.Fatalf("%s, round %d, request %d: %v", together, round, i, errs[i])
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
			replies[round], read[round] = got, e.readTogether-before
			// The next turn: the conversation so far, a few tokens more.
			next := make([]encodedChat, len(qs))
			for i, q := range qs {
				ids := append(slices.Clone(q.ids), got[i]...)
				next[i] = encodedChat{ids: append(ids, promptOf(3+i, 11+i)...), maxTok: 3}
			}
			qs = next
		}
		return replies, read
	}
	want, alone := run("0")
	got, together := run("1")
	if alone != [2]int{} || together != [2]int{3, 3} {
		t.Errorf("prompts read together by round: %v off, %v on; want none, and 3 and 3", alone, together)
	}
	for round := range 2 {
		for i := range want[round] {
			if !slices.Equal(got[round][i], want[round][i]) {
				t.Errorf("round %d, conversation %d: together %v, one at a time %v", round, i, got[round][i], want[round][i])
			}
		}
	}
}

// ON FIXED ROWS QWEN4'S REPLIES JOIN AND LEAVE THEIR ROWS IN PLACE.
//
// MEMDOORLLM_FIXED_ROWS, 3 slots: every slot keeps a row of the batch's
// stacks and pools, a reply that begins is written into its row and the
// recorded step stays (qwen.Relend). Qwen4's conversation holds a cache
// with nothing on the device, its tokens read (histCache, qwen.HostOnly),
// which no stack has a row of: once it made every join fail, every row was
// taken back and stacked again for each prompt (restackSlots), and each
// step then ran plain. Three conversations begin; as each ends, the next
// turn of one of them or a new conversation takes its slot while the
// others decode. No row is stacked again, and each reply is the one moving
// rows give (engine.MoveRows, each joining row copied out and in).
func TestQwen4OnFixedRowsRepliesJoinAndLeaveInPlace(t *testing.T) {
	withParallel(t, 3)
	oldLate, oldFixed, oldMove := beginLate, fixedRows, engine.MoveRows
	t.Cleanup(func() { beginLate, fixedRows, engine.MoveRows = oldLate, oldFixed, oldMove })
	promptOf := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	pools := false
	run := func(fixed bool) ([][]int32, int) {
		beginLate, fixedRows, engine.MoveRows = true, fixed, !fixed
		e := qwen4Engine(t)
		_, pools = e.bk.(engine.KVPooler)
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		// Every conversation stays under the tiny model's indexer budget of
		// 16 tokens: past it a step computes each row alone (rowsAlone),
		// its rows taken back.
		queue := []encodedChat{
			{ids: promptOf(4, 7), maxTok: 3}, {ids: promptOf(3, 8), maxTok: 5}, {ids: promptOf(5, 9), maxTok: 7},
			{ids: promptOf(4, 11), maxTok: 5}, {ids: promptOf(5, 13), maxTok: 4},
		}
		var got [][]int32
		var live []Reply
		begin := func() {
			for len(queue) > 0 && len(live) < 3 {
				mlxComputeMu.Lock()
				r, err := e.beginEncoded(queue[0], nil)
				mlxComputeMu.Unlock()
				if err != nil {
					t.Fatalf("fixed %v: begin: %v", fixed, err)
				}
				queue = queue[1:]
				live = append(live, r)
			}
		}
		begin()
		first := true
		for steps := 0; len(live) > 0; steps++ {
			if steps > 200 {
				t.Fatal("the replies do not end")
			}
			e.StepChats(live)
			for i := len(live) - 1; i >= 0; i-- {
				c := live[i].(*chatGen)
				if !c.Done() {
					continue
				}
				toks := e.finishSlot(c)
				got = append(got, toks)
				live = append(live[:i], live[i+1:]...)
				if first {
					// The first to end goes on: its turn, a few tokens more.
					first = false
					ids := append(append(slices.Clone(e.slots[c.slot].IDs), toks...), promptOf(2, 17)...)
					queue = append([]encodedChat{{ids: ids, maxTok: 4}}, queue...)
				}
			}
			begin()
		}
		return got, e.restacks
	}
	want, _ := run(false)
	got, restacks := run(true)
	// The three prompts begun before the first step find no row stacked to
	// join: the first step stacks them. Past those, none, on a backend whose
	// pools take a row (ggml); on MLX every join stacks the rows again.
	if pools && restacks != 3 {
		t.Errorf("on fixed rows every row was stacked again %d times; want 3, for the prompts before the first step", restacks)
	}
	if len(got) != len(want) {
		t.Fatalf("%d replies on fixed rows, %d on moving rows", len(got), len(want))
	}
	for i := range want {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("reply %d: %v on fixed rows, %v on moving rows", i, got[i], want[i])
		}
	}
}

// A CHUNK SIZE'S KL IS THE PROMPT READ IN ITS CHUNKS AGAINST THE DEFAULT'S
// (ANALYZE, rule 9): the default against itself and a chunk as long as the
// prompt (read whole) are 0, and every KL and the floor are numbers.
func TestQwen4AChunkSizesKLIsMeasuredAgainstAFloor(t *testing.T) {
	e := qwen4Engine(t)
	e.sm = e.q35
	ids := make([]int32, 96)
	for i := range ids {
		ids[i] = int32(1 + (i*7)%50)
	}
	kl, floor := e.chunkKL(ids, "0", []string{"0", "16", "32", "4096"}, [2]int{24, 40})
	t.Logf("KL %v, floor %.6f", kl, floor)
	if kl["0"] != 0 || kl["4096"] != 0 {
		t.Errorf("the default and a chunk past the prompt read it whole: %v", kl)
	}
	for v, k := range kl {
		if math.IsNaN(k) || k < -1e-9 {
			t.Errorf("KL of %s: %v", v, k)
		}
	}
	if math.IsNaN(floor) || floor < -1e-9 {
		t.Errorf("floor: %v", floor)
	}
}

// A REPLY'S STATES ARE COUNTED WHEN IT DECODES, NOT FOR THE MOST STREAMS
// THERE MAY BE: with a budget measured (stateTokens), a reply begins while
// the tokens held, its own and the states of the replies decoding and its
// own fit. Replies of 10 tokens, a budget of 40, states of 5 tokens: the
// second fits (20 + 2 x 5), the third does not (30 + 3 x 5) and waits;
// with the states in the budget already (0), the third fits.
func TestQwen4ARepliesStatesAreCountedAsItBegins(t *testing.T) {
	withParallel(t, 3)
	oldBudget, oldState := tokenBudget, stateTokens
	t.Cleanup(func() { tokenBudget, stateTokens = oldBudget, oldState })
	for _, c := range []struct {
		state int
		third bool
	}{{5, false}, {0, true}} {
		tokenBudget, stateTokens = 40, c.state
		e := qwen4Engine(t)
		mlxComputeMu.Lock()
		e.slotSessions()
		var errs []error
		for k := range 3 {
			ids := make([]int32, 5)
			for i := range ids {
				ids[i] = int32(1 + (i*7+k*13)%100)
			}
			_, err := e.beginEncoded(encodedChat{ids: ids, maxTok: 5}, nil)
			errs = append(errs, err)
		}
		mlxComputeMu.Unlock()
		if errs[0] != nil || errs[1] != nil {
			t.Fatalf("states of %d: the first two: %v", c.state, errs[:2])
		}
		if third := errs[2] == nil; third != c.third || (!third && !errors.Is(errs[2], ErrNoRoom)) {
			t.Errorf("states of %d: the third began %v (%v), want %v", c.state, third, errs[2], c.third)
		}
	}
}

// QWEN4 READS THE PROMPTS WAITING IN ROUNDS, AS LLAMA.CPP'S SERVER DOES.
//
// With MEMDOORLLM_PROMPT_ROUNDS=1 a call of BeginChats reads at most the
// budget's tokens, shared equally by its prompts: a prompt with more left
// reads its share and comes back with ErrReadOn, and the next call, after a
// step of the replies begun, reads on from where it stopped, with the
// prompts still waiting. Three prompts of 12, 7 and 10 tokens on a budget
// of 6: rounds of 2 tokens each until each is read, its reply then begun.
// The replies are the ones each prompt read alone in the same slices gives
// (a budget of 2, one prompt a call): reading in slices is not reading
// whole, on any backend (MEMDOORLLM_PREFILL_SLICE's KL), and what the
// rounds add is the slices of several prompts in one forward.
func TestQwen4ReadsThePromptsWaitingInRounds(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	withParallel(t, 3)
	oldLate, oldBudget := beginLate, promptRowsTokens
	beginLate = true
	t.Cleanup(func() { beginLate, promptRowsTokens = oldLate, oldBudget })
	promptOf := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	qs := []encodedChat{
		{ids: promptOf(12, 7), maxTok: 3},
		{ids: promptOf(7, 8), maxTok: 6},
		{ids: promptOf(10, 9), maxTok: 5},
	}
	if os.Getenv("MEMDOORLLM_GGML_INDEX_MASK") == "1" {
		// Past the tiny model's indexer budget of 16, the keys picked on the
		// device (qwen35.PromptKeysOnDevice): prompts read in rows past it.
		qs = []encodedChat{
			{ids: promptOf(30, 7), maxTok: 3},
			{ids: promptOf(21, 8), maxTok: 6},
			{ids: promptOf(26, 9), maxTok: 5},
		}
	}
	decode := func(budget int, alone bool) (got [][]int32, calls, readOn int) {
		t.Setenv("MEMDOORLLM_PROMPT_ROUNDS", "1")
		promptRowsTokens = budget
		e := qwen4Engine(t) // each run on caches of its own: nothing read by the other is reused
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		got = make([][]int32, len(qs))
		var live []Reply
		at := map[Reply]int{}
		pending := []int{0, 1, 2}
		for steps := 0; len(live) > 0 || len(pending) > 0; steps++ {
			if steps > 400 {
				t.Fatal("the replies do not end")
			}
			if len(pending) > 0 {
				var batch []encodedChat
				for _, i := range pending {
					batch = append(batch, qs[i])
				}
				if alone {
					batch = batch[:1]
				}
				mlxComputeMu.Lock()
				rs, errs := e.beginAll(batch, make([]error, len(batch)))
				mlxComputeMu.Unlock()
				calls++
				var still []int
				for k, i := range pending[:len(batch)] {
					switch {
					case errors.Is(errs[k], ErrReadOn):
						still = append(still, i)
						readOn++
					case errs[k] != nil:
						t.Fatalf("budget %d, request %d: %v", budget, i, errs[k])
					case rs[k] != nil:
						live = append(live, rs[k])
						at[rs[k]] = i
					}
				}
				pending = append(still, pending[len(batch):]...)
			}
			if len(live) == 0 {
				continue
			}
			e.StepChats(live)
			for i := len(live) - 1; i >= 0; i-- {
				if c := live[i].(*chatGen); c.Done() {
					got[at[live[i]]] = e.finishSlot(c)
					live = append(live[:i], live[i+1:]...)
				}
			}
		}
		return got, calls, readOn
	}
	want, _, _ := decode(2, true)
	got, calls, readOn := decode(6, false)
	t.Logf("rounds: %d calls, %d prompts read in part", calls, readOn)
	if readOn == 0 || calls < 3 {
		t.Errorf("rounds of 6 tokens: %d calls, %d read in part; want the prompts read in parts", calls, readOn)
	}
	for i := range qs {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("request %d: read in rounds %v, read alone in the same slices %v", i, got[i], want[i])
		}
	}
}
