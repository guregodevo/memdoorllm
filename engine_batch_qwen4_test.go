package llm

import (
	"errors"
	"math"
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
// onCPU runs a test of how the engine reads prompts on ggml's CPU backend,
// where prompts read together give the bits of each read alone. On a GPU
// the rows read together take other matmul kernels (AGENTS.md rule 15) and
// the tiny model's replies part at near ties after a few tokens (#512):
// that rounding is held by qwen35's TestGGMLPromptsReadTogetherAreThePromptsReadAlone.
func onCPU(t *testing.T) {
	t.Helper()
	t.Setenv("MEMDOORLLM_GGML_DEVICE", "cpu")
}

func qwen4Engine(t *testing.T) *Engine {
	t.Helper()
	return describedEngine(t, filepath.Join("qwen35", "testdata", "qwen4", "tiny-f32"))
}

// describedEngine is qwen4Engine for the tiny model in dir.
func describedEngine(t *testing.T, dir string) *Engine {
	t.Helper()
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
	onCPU(t)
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
	onCPU(t)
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

// A PROMPT LONGER THAN THE DEVICE HOLDS ALONE IS REFUSED BEFORE IT IS READ.
//
// A budget of 40 tokens and 5 a reply's states: alone, a prompt of 30
// begins, one of 36 is refused with ErrTooLong, read no further than its
// encoding, as a 64k prompt on a 24 GB card was read 42,752 tokens before
// it found no room (finding 443).
func TestQwen4APromptLongerThanTheDeviceHoldsAloneIsRefusedBeforeItIsRead(t *testing.T) {
	withParallel(t, 2)
	oldBudget, oldState := tokenBudget, stateTokens
	t.Cleanup(func() { tokenBudget, stateTokens = oldBudget, oldState })
	tokenBudget, stateTokens = 40, 5
	for _, c := range []struct {
		n  int
		ok bool
	}{{30, true}, {36, false}} {
		e := qwen4Engine(t)
		mlxComputeMu.Lock()
		e.slotSessions()
		ids := make([]int32, c.n)
		for i := range ids {
			ids[i] = int32(1 + i*7%100)
		}
		_, err := e.beginEncoded(encodedChat{ids: ids, maxTok: 2}, nil)
		mlxComputeMu.Unlock()
		if (err == nil) != c.ok || (!c.ok && !errors.Is(err, ErrTooLong)) {
			t.Errorf("a prompt of %d tokens alone: %v, want begun %v", c.n, err, c.ok)
		}
	}
}

// A REPLY THAT ENDS WITH NO ROOM TO KEEP ITS CONVERSATION IS WHOLE.
//
// Three replies on moving rows, the shortest ending first beside two that
// decode, the last ending alone. With a device that has no room for a row's
// copy, each conversation is dropped as its reply ends and nothing is
// copied; the replies are those of a device with room, and a prompt that
// goes on from the dropped conversation gets the same reply too.
func TestQwen4AReplyThatEndsWithNoRoomToKeepItsConversationIsWhole(t *testing.T) {
	withParallel(t, 3)
	oldMove, oldFixed, oldFree, oldBytes := engine.MoveRows, fixedRows, stackFree, rowTokenBytes
	t.Cleanup(func() { engine.MoveRows, fixedRows, stackFree, rowTokenBytes = oldMove, oldFixed, oldFree, oldBytes })
	engine.MoveRows, fixedRows, rowTokenBytes = true, false, 1000
	prompt := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	run := func(free int64) (got [][]int32, kept int) {
		stackFree = func(engine.Backend) int64 { return free }
		e := qwen4Engine(t)
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		begin := func(ids []int32, n int) Reply {
			mlxComputeMu.Lock()
			defer mlxComputeMu.Unlock()
			r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: n}, nil)
			if err != nil {
				t.Fatalf("%d bytes free: begin: %v", free, err)
			}
			return r
		}
		live := []Reply{begin(prompt(4, 7), 3), begin(prompt(3, 8), 6), begin(prompt(5, 9), 9)}
		var next []int32
		for steps := 0; len(live) > 0; steps++ {
			if steps > 100 {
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
				if s := e.slots[c.slot]; s.Caches != nil {
					kept++
				} else if s.IDs != nil {
					t.Errorf("%d bytes free: a dropped conversation still names %d tokens", free, len(s.IDs))
				}
				if next == nil {
					next = append(append(prompt(4, 7), toks...), 5, 6)
				}
				live = append(live[:i], live[i+1:]...)
			}
		}
		live = []Reply{begin(next, 3)}
		for !live[0].Done() {
			e.StepChats(live)
		}
		return append(got, e.finishSlot(live[0].(*chatGen))), kept
	}
	want, all := run(1 << 40)
	if _, small := run(rowCopySpare + 1<<20); small != 3 {
		t.Errorf("conversations of a few KB kept with 65 MiB free: %d; want 3", small)
	}
	got, none := run(1)
	if all != 3 || none != 0 {
		t.Errorf("conversations kept: %d with room and %d without; want 3 and 0", all, none)
	}
	if len(got) != len(want) {
		t.Fatalf("%d replies without room, %d with", len(got), len(want))
	}
	for i := range want {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("reply %d: %v without room, %v with", i, got[i], want[i])
		}
	}
}

// REPLIES THAT FILL THE STORE ARE PAUSED AND GO ON.
//
// Three replies whose tokens together pass the store of cells: the one that
// began last gives its cells back, is read again once there is room, and
// the replies are whole: those never paused are the ones a store with room for
// all gives, and the one paused goes on as the model goes on from a prompt of
// the same tokens (read in one forward, they round otherwise than decoded).
// Each asks for more than what is left beside the others, as a reply with no
// max_tokens does, and all begin at once. A reply cancelled while it is
// paused ends there, and at the end no reply is paused and the store is the
// waiting conversations' alone.
func TestQwen4RepliesThatFillTheStoreArePausedAndGoOn(t *testing.T) {
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	withParallel(t, 3)
	oldMove, oldFixed, oldLate := engine.MoveRows, fixedRows, beginLate
	oldBudget, oldState, oldHeld := tokenBudget, stateTokens, cellsHeld
	t.Cleanup(func() {
		engine.MoveRows, fixedRows, beginLate = oldMove, oldFixed, oldLate
		tokenBudget, stateTokens, cellsHeld = oldBudget, oldState, oldHeld
	})
	engine.MoveRows, fixedRows, beginLate = true, false, true
	prompt := func(n, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32((i*seed + 3) % 120)
		}
		return ids
	}
	// run decodes the three with a store of blocks blocks; the reply cancel
	// (-1 for none) is cancelled the first time it is paused.
	// With most past blocks the store grows, up to that, on a device that has
	// just the room.
	oldFree, oldLeast, oldGrow := cellsFree, cellsLeast, cellsGrow
	t.Cleanup(func() { cellsFree, cellsLeast, cellsGrow = oldFree, oldLeast, oldGrow })
	cellsLeast, cellsGrow = engine.CellBlock, engine.CellBlock
	var last *Engine
	run := func(blocks, cancel, most int) (got [][]int32, pauses, at2 int) {
		tokenBudget, stateTokens, cellsHeld = 0, 0, false
		e := qwen4Engine(t)
		if !e.q35.SetPooledKeys(e.bk, true) || !e.q35.SetCells(e.bk, blocks*engine.CellBlock) {
			t.Skip("this backend keeps no store of cells")
		}
		pinAll(e.bk)
		tokenBudget, cellsHeld, e.inCells = (blocks-3)*engine.CellBlock, true, true
		last = e
		if most > blocks {
			tokenBudget = (most - 1) * engine.CellBlock
			e.elastic = &elasticCells{most: most * engine.CellBlock, room: func(int, bool) int64 { return 0 }}
			cellsFree = func(engine.Backend, int64) int64 {
				n, _ := e.q35.Cells()
				return int64(most*engine.CellBlock-n) * e.q35.CellBytes()
			}
		}
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		got = make([][]int32, 3)
		cancelled, heard := false, 0
		var live []Reply
		at := map[Reply]int{}
		for i, c := range []struct{ prompt, reply int }{{250, 140}, {245, 145}, {240, 150}} {
			q := encodedChat{ids: prompt(c.prompt, 7+i), maxTok: c.reply}
			q.opts.OnPaused = func() { heard++ }
			if i == cancel {
				q.p.Cancel = func() bool { return cancelled }
			}
			mlxComputeMu.Lock()
			r, err := e.beginEncoded(q, nil)
			mlxComputeMu.Unlock()
			if err != nil {
				t.Fatalf("%d blocks: reply %d does not begin: %v", blocks, i, err)
			}
			live = append(live, r)
			at[r] = i
		}
		for steps, was := 0, 0; len(live) > 0; steps++ {
			if steps > 3000 {
				t.Fatalf("%d blocks: the replies do not end", blocks)
			}
			e.StepChats(live)
			if n := len(e.paused); n > was {
				pauses += n - was
				at2 = e.paused[0].g.Len()
			}
			was = len(e.paused)
			if len(e.paused) == len(live) {
				t.Fatalf("%d blocks: every reply is paused", blocks)
			}
			if cancel >= 0 && len(e.paused) > 0 && at[e.paused[0]] == cancel {
				cancelled = true
			}
			for i := len(live) - 1; i >= 0; i-- {
				if c := live[i].(*chatGen); c.Done() {
					got[at[live[i]]] = e.finishSlot(c)
					live = append(live[:i], live[i+1:]...)
				}
			}
		}
		if cancel < 0 && (heard > 0) != (pauses > 0) {
			t.Errorf("%d blocks: %d pauses, the paused replies were told %d times", blocks, pauses, heard)
		}
		if len(e.paused) > 0 {
			t.Errorf("%d blocks: %d replies left paused", blocks, len(e.paused))
		}
		for i, s := range e.slots {
			s.Reset(e.bk)
			e.slotFirst[i] = 0
		}
		if n, free := e.q35.Cells(); free != n/engine.CellBlock {
			t.Errorf("%d blocks: %d of %d are held by no conversation", blocks, n/engine.CellBlock-free, n/engine.CellBlock)
		}
		return got, pauses, at2
	}
	want, none, _ := run(20, -1, 0)
	if none != 0 {
		t.Fatalf("%d pauses with room for every reply", none)
	}
	grown, none, _ := run(3, -1, 20)
	if n, _ := last.q35.Cells(); none != 0 || n < 12*engine.CellBlock || n > 14*engine.CellBlock {
		t.Errorf("a store of 3 blocks grew to %d tokens for replies of 12 blocks, with %d pauses", n, none)
	}
	for i := range want {
		if !slices.Equal(grown[i], want[i]) {
			t.Errorf("reply %d in a store that grew under it is not the one with room", i)
		}
	}
	got, n, k := run(9, -1, 0)
	if n != 1 {
		t.Fatalf("%d pauses in a store a block smaller than the replies, want 1", n)
	}
	for i := range 2 {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("reply %d, never paused, is not the one with room", i)
		}
	}
	if len(got[2]) != len(want[2]) || !slices.Equal(got[2][:k], want[2][:k]) {
		t.Fatalf("the reply paused at %d tokens has %d of %d, or lost what it had", k, len(got[2]), len(want[2]))
	}
	e := qwen4Engine(t)
	if !e.q35.SetPooledKeys(e.bk, true) || !e.q35.SetCells(e.bk, 20*engine.CellBlock) {
		t.Fatal("no store")
	}
	pinAll(e.bk)
	mlxComputeMu.Lock()
	e.slotSessions()
	r, err := e.beginEncoded(encodedChat{ids: append(prompt(240, 9), got[2][:k]...), maxTok: len(got[2]) - k}, nil)
	mlxComputeMu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	for !r.Done() {
		e.StepChats([]Reply{r})
	}
	if on := e.finishSlot(r.(*chatGen)); !slices.Equal(on, got[2][k:]) {
		t.Errorf("the reply paused at %d tokens does not go on as from a prompt of them:\n%v\n%v", k, got[2][k:], on)
	}
	short, _, _ := run(9, 2, 0)
	if len(short[2]) >= len(want[2]) || !slices.Equal(short[2], want[2][:len(short[2])]) {
		t.Errorf("a reply cancelled while paused has %d tokens of %d", len(short[2]), len(want[2]))
	}
	for i := range 2 {
		if !slices.Equal(short[i], want[i]) {
			t.Errorf("reply %d is not its own beside one cancelled", i)
		}
	}
}

// THE STORE GIVES ROOM BACK FOR ANOTHER REPLY'S STATES.
//
// One conversation decodes in a store grown to all the device has. A second
// prompt finds no room for its states: the store shrinks to what is held,
// its blocks moved, and both replies are those of a store that never changed.
// With no block to give, the conversation that waits is dropped for it.
func TestQwen4TheStoreShrinksForAnotherReply(t *testing.T) {
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	withParallel(t, 3)
	oldMove, oldFixed, oldLate := engine.MoveRows, fixedRows, beginLate
	oldBudget, oldState, oldHeld := tokenBudget, stateTokens, cellsHeld
	oldFree, oldLeast, oldGrow := cellsFree, cellsLeast, cellsGrow
	t.Cleanup(func() {
		engine.MoveRows, fixedRows, beginLate = oldMove, oldFixed, oldLate
		tokenBudget, stateTokens, cellsHeld = oldBudget, oldState, oldHeld
		cellsFree, cellsLeast, cellsGrow = oldFree, oldLeast, oldGrow
	})
	engine.MoveRows, fixedRows, beginLate = true, false, true
	cellsLeast, cellsGrow = engine.CellBlock, engine.CellBlock
	const device, state = 16, 3 // in blocks of the store
	run := func(elastic bool) (got [][]int32, sizes []int) {
		e := qwen4Engine(t)
		if !e.q35.SetPooledKeys(e.bk, true) || !e.q35.SetCells(e.bk, device*engine.CellBlock) {
			t.Skip("this backend keeps no store of cells")
		}
		pinAll(e.bk)
		tokenBudget, stateTokens, cellsHeld, e.inCells = 0, 0, true, true
		block := engine.CellBlock * e.q35.CellBytes()
		if elastic {
			e.elastic = &elasticCells{start: (device - 2*state) * engine.CellBlock, most: device * engine.CellBlock, state: state * block, room: func(int, bool) int64 { return 0 }}
			cellsFree = func(engine.Backend, int64) int64 {
				n, _ := e.q35.Cells()
				held := 0
				for _, s := range e.slots {
					if s != nil && s.Caches != nil && s.IDs != nil {
						held++
					}
				}
				return (device + state - int64(n/engine.CellBlock+held*state)) * block
			}
		}
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		begin := func(n, seed, reply int) Reply {
			ids := make([]int32, n)
			for i := range ids {
				ids[i] = int32((i*seed + 3) % 120)
			}
			mlxComputeMu.Lock()
			defer mlxComputeMu.Unlock()
			r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: reply}, nil)
			if err != nil {
				t.Fatalf("a prompt of %d tokens: %v", n, err)
			}
			size, _ := e.q35.Cells()
			sizes = append(sizes, size/engine.CellBlock)
			return r
		}
		end := func(rs ...Reply) {
			for steps := 0; len(rs) > 0 && steps < 500; steps++ {
				e.StepChats(rs)
				for i := 0; i < len(rs); i++ {
					if rs[i].Done() {
						got = append(got, e.finishSlot(rs[i].(*chatGen)))
						rs = slices.Delete(rs, i, i+1)
						i--
					}
				}
			}
		}
		// The first prompt lies in the store's first blocks, the second past
		// them; the first gone, the second is what must move.
		first := begin(400, 7, 2)
		long := begin(300, 11, 60)
		end(first)
		e.StepChats([]Reply{long})
		end(long, begin(200, 13, 20), begin(150, 17, 30))
		return got, sizes
	}
	want, _ := run(false)
	got, sizes := run(true)
	if small := slices.Min(sizes); small >= device {
		t.Errorf("the store stayed at %v blocks", sizes)
	}
	if len(got) != len(want) {
		t.Fatalf("%d replies, want %d", len(got), len(want))
	}
	for i := range want {
		if !slices.Equal(got[i], want[i]) {
			t.Errorf("reply %d, stores of %v blocks: %v, want %v", i, sizes, got[i], want[i])
		}
	}
}

// A CONVERSATION THAT STARTS FROM ANOTHER'S PREFIX IS READ IN THE STORE.
//
// The third prompt starts from the prefix the second is marked at, while the
// first decodes. It holds no keys and values outside the store before its
// first step, whatever its reply may come to, and every reply is the one of
// prompts read whole. With MEMDOORLLM_SHARE_BLOCKS=1 the replies are the same,
// the third and the fourth prompt each take 4 blocks fewer (512 of the 600
// tokens), and a store with no room for a copy of them holds all four.
func TestQwen4AConversationFromASharedPrefixIsReadInTheStore(t *testing.T) {
	checkSharedPrefixInTheStore(t, qwen4Engine)
}

// checkSharedPrefixInTheStore is that test on the model open gives.
func checkSharedPrefixInTheStore(t *testing.T, open func(*testing.T) *Engine) {
	t.Helper()
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	withParallel(t, 4)
	oldMove, oldFixed, oldLate, oldFork := engine.MoveRows, fixedRows, beginLate, forkPrefix
	oldBudget, oldState, oldHeld, oldShare := tokenBudget, stateTokens, cellsHeld, qwen35.ShareBlocks
	t.Cleanup(func() {
		engine.MoveRows, fixedRows, beginLate, forkPrefix = oldMove, oldFixed, oldLate, oldFork
		tokenBudget, stateTokens, cellsHeld, qwen35.ShareBlocks = oldBudget, oldState, oldHeld, oldShare
	})
	engine.MoveRows, fixedRows, beginLate = true, false, true
	run := func(fork, share bool, blocks int) (got [4][]int32, forked, free int) {
		forkPrefix, qwen35.ShareBlocks = fork, share
		e := open(t)
		e.q35.SetPooledKeys(e.bk, true) // an indexed layer's; SetCells refuses without
		if !e.q35.SetCells(e.bk, blocks*engine.CellBlock) {
			t.Skip("this backend keeps no store of cells")
		}
		pinAll(e.bk)
		tokenBudget, stateTokens, cellsHeld, e.inCells = 0, 0, true, true
		mlxComputeMu.Lock()
		e.slotSessions()
		mlxComputeMu.Unlock()
		var rs []Reply
		at := []int{}
		begin := func(i, shared, n, seed, maxTok int) {
			ids := make([]int32, shared+n)
			for j := range ids {
				ids[j] = int32((j*7 + 5) % 120)
				if j >= shared {
					ids[j] = int32((j*seed + 3) % 120)
				}
			}
			mlxComputeMu.Lock()
			defer mlxComputeMu.Unlock()
			r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: maxTok}, nil)
			if err != nil {
				t.Fatalf("prompt %d: %v", i, err)
			}
			if held := e.bk.(engine.HeldReader).HeldBy()["caches"]; held != 0 {
				t.Errorf("fork %v, prompt %d: %d bytes of keys and values outside the store", fork, i, held)
			}
			rs, at = append(rs, r), append(at, i)
		}
		step := func(n int) {
			for ; n > 0 && len(rs) > 0; n-- {
				e.StepChats(rs)
				for i := 0; i < len(rs); i++ {
					if rs[i].Done() {
						got[at[i]] = e.finishSlot(rs[i].(*chatGen))
						rs, at = slices.Delete(rs, i, i+1), slices.Delete(at, i, i+1)
						i--
					}
				}
			}
		}
		begin(0, 0, 100, 13, 60)
		step(3)
		begin(1, 600, 80, 11, 6)
		step(3)
		begin(2, 600, 90, 17, 40)
		step(3)
		begin(3, 600, 70, 19, 1500)
		_, free = e.q35.Cells()
		step(30)
		for i, r := range rs {
			got[at[i]] = e.finishSlot(r.(*chatGen))
		}
		return got, e.forked, free
	}
	want, none, _ := run(false, false, 40)
	if none != 0 {
		t.Fatalf("%d conversations started from another's prefix, want none", none)
	}
	same := func(how string, got [4][]int32) {
		t.Helper()
		for i := range want {
			if len(want[i]) == 0 || !slices.Equal(got[i], want[i]) {
				t.Errorf("%s: reply %d: %v, want %v", how, i, got[i], want[i])
			}
		}
	}
	got, forked, copied := run(true, false, 40)
	same("copied", got)
	got, sharing, shared := run(true, true, 40)
	same("shared", got)
	if forked == 0 || sharing != forked {
		t.Fatalf("%d and %d conversations started from another's prefix, want as many, and some", forked, sharing)
	}
	if saved := shared - copied; saved != 4*forked {
		t.Errorf("%d blocks fewer held for %d conversations from a prefix of 600 tokens, want 4 each", saved, forked)
	}
	// One block more than the four take when the blocks are shared.
	tight := 40 - shared + 3
	got, sharing, _ = run(true, true, tight)
	same("shared, in a store that has no room for copies", got)
	if sharing != forked {
		t.Errorf("a store of %d blocks: %d conversations started from another's prefix, want %d", tight, sharing, forked)
	}
}

// AFTER A FAILURE THE STORE IS THE ONE IT BEGAN WITH, EMPTY.
//
// The server drops every conversation when the engine fails under a request
// (serve.engineFailed). A store that had grown over the whole device stayed
// as it was, and failed the next request as it did the last (#552).
func TestAStoreIsMadeAgainAfterAFailure(t *testing.T) {
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	withParallel(t, 2)
	oldMove, oldFixed, oldLate := engine.MoveRows, fixedRows, beginLate
	oldBudget, oldState, oldHeld := tokenBudget, stateTokens, cellsHeld
	t.Cleanup(func() {
		engine.MoveRows, fixedRows, beginLate = oldMove, oldFixed, oldLate
		tokenBudget, stateTokens, cellsHeld = oldBudget, oldState, oldHeld
	})
	engine.MoveRows, fixedRows, beginLate = true, false, true
	e := qwen4Engine(t)
	if !e.q35.SetPooledKeys(e.bk, true) || !e.q35.SetCells(e.bk, 8*engine.CellBlock) {
		t.Skip("this backend keeps no store of cells")
	}
	pinAll(e.bk)
	tokenBudget, stateTokens, cellsHeld, e.inCells = 0, 0, true, true
	mlxComputeMu.Lock()
	e.slotSessions()
	mlxComputeMu.Unlock()
	reply := func() []int32 {
		ids := make([]int32, 300)
		for i := range ids {
			ids[i] = int32((i*7 + 3) % 120)
		}
		mlxComputeMu.Lock()
		r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: 12}, nil)
		mlxComputeMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		for steps := 0; !r.Done() && steps < 50; steps++ {
			e.StepChats([]Reply{r})
		}
		return e.finishSlot(r.(*chatGen))
	}
	want := reply()
	if len(want) == 0 || !e.q35.ResizeCells(e.bk, 20*engine.CellBlock) {
		t.Fatalf("a reply of %d tokens, and the store grown", len(want))
	}
	e.elastic = &elasticCells{start: 6 * engine.CellBlock, most: 20 * engine.CellBlock, room: func(int, bool) int64 { return 0 }}
	oldFree := cellsFree
	cellsFree = func(engine.Backend, int64) int64 { return 1 << 30 }
	t.Cleanup(func() { cellsFree = oldFree })
	e.ResetSessions()
	if n, free := e.q35.Cells(); n != 6*engine.CellBlock || free != 6 {
		t.Errorf("a store of %d tokens with %d blocks free, want %d and 6", n, free, 6*engine.CellBlock)
	}
	if got := reply(); !slices.Equal(got, want) {
		t.Errorf("the reply after a failure %v, want %v", got, want)
	}
}
