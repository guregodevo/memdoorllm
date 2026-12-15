//go:build ggml

package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// fixedCase is a reply of the fixed-row tests: on its slot, from the step
// it joins at, or when the reply before it on the slot ends. A next turn
// (after >= 0, turn) reads the reply before it, its prompt and its reply,
// then more.
type fixedCase struct {
	slot   int
	prompt []int32
	gen    int
	join   int
	after  int // the case before it on the slot, -1 for none
	turn   bool
	unsure bool // the caches are not told the reply's length (qwen.LengthHinter)
	p      qwen.SampleParams
}

// decodeOnFixedRows decodes the cases greedily on fixed rows as the
// engine does (MEMDOORLLM_FIXED_ROWS=1): one row a slot through qwen.StepRows,
// a reply begun with BeginLate after its slot's row is taken back
// (qwen.Reclaim) and written into the row again (qwen.Relend), every row
// taken back when it cannot be, at most one reply begun a step, as the
// server's loop. Each reply is checked against the one its slot's
// conversation generates alone: a fresh session's, or for a next turn the
// session that generated the turn before. It returns how the steps ran, with
// "pooled" the batches the rows were lent to and "relend failed" the
// replies that did not join a row in place.
func decodeOnFixedRows(t *testing.T, b *ggml.Backend, m *Model, slots int, cases []fixedCase) map[string]int {
	t.Helper()
	ran, prompts, replies := runOnFixedRows(t, b, m, slots, cases)
	alone := make([]*qwen.Session, slots)
	for i, fc := range cases {
		if alone[fc.slot] == nil || !fc.turn {
			alone[fc.slot] = m.NewBatchSession()
		}
		want := alone[fc.slot].Generate(b, prompts[i], fc.gen, fc.p)
		if fmt.Sprint(replies[i]) != fmt.Sprint(want) {
			gap, ok := partsAtANearTie(b, m, prompts[i], replies[i], want)
			if !ok {
				t.Errorf("reply %d (slot %d, %d tokens of prompt): on fixed rows %v\nalone %v", i, fc.slot, len(prompts[i]), replies[i], want)
				continue
			}
			t.Logf("reply %d (slot %d): parts from the reply alone at a near tie, logits %.3g apart", i, fc.slot, gap)
		}
	}
	return ran
}

// runOnFixedRows decodes the cases on fixed rows (decodeOnFixedRows) and
// returns how the steps ran, each case's prompt and its reply.
func runOnFixedRows(t *testing.T, b *ggml.Backend, m *Model, slots int, cases []fixedCase) (map[string]int, [][]int32, [][]int32) {
	t.Helper()
	sessions := make([]*qwen.Session, slots)
	for i := range sessions {
		sessions[i] = m.NewBatchSession()
	}
	d := m.NewBatchDecoder()
	gens := make([]*qwen.Gen, slots)
	on := make([]int, slots) // the case on each slot
	prompts := make([][]int32, len(cases))
	replies := make([][]int32, len(cases))
	done := make([]bool, len(cases))
	started := make([]bool, len(cases))
	ran := map[string]int{}
	var pool *rowBatch
	for step := 0; ; step++ {
		if step > 1000 {
			t.Fatal("the replies do not end")
		}
		for i, fc := range cases {
			if started[i] || fc.join > step || gens[fc.slot] != nil || (fc.after >= 0 && !done[fc.after]) {
				continue
			}
			prompts[i] = fc.prompt
			if fc.turn {
				prompts[i] = append(append(append([]int32{}, prompts[fc.after]...), replies[fc.after]...), fc.prompt...)
			}
			qwen.Reclaim(b, sessions, fc.slot)
			held := 0 // a prompt the slot holds all but its last token of begins as Begin does
			for held < min(len(sessions[fc.slot].IDs), len(prompts[i])) && sessions[fc.slot].IDs[held] == prompts[i][held] {
				held++
			}
			g := sessions[fc.slot].BeginLate(b, prompts[i], fc.gen, fc.p)
			if g == nil {
				t.Fatalf("reply %d did not begin", i)
			}
			for _, c := range sessions[fc.slot].Caches {
				if s := c.(*VisitCache).last; s != nil && held <= len(prompts[i])-2 {
					t.Fatalf("reply %d: the late begin kept its prompt's forward of %d tokens whole (qwen.dropSpans)", i, s.n)
				}
			}
			if fc.unsure {
				for _, c := range sessions[fc.slot].Caches {
					c.(*VisitCache).WillReach(0)
				}
			}
			if !qwen.Relend(b, sessions, fc.slot) {
				d.Settle()
				qwen.Release(b, sessions)
				b.Sweep()
				ran["relend failed"]++
			}
			gens[fc.slot], on[fc.slot], started[i] = g, i, true
			break // one a step, as the server begins them
		}
		live := false
		for _, g := range gens {
			live = live || g != nil
		}
		if !live {
			all := true
			for i := range cases {
				all = all && done[i]
			}
			if all {
				break
			}
			continue
		}
		qwen.StepRows(b, d, sessions, gens)
		ran[d.Ran()]++
		if d.rows != nil && d.rows != pool {
			pool = d.rows
			ran["pooled"]++
			for _, vr := range pool.visits {
				if vr.window > 0 {
					ran[fmt.Sprintf("ring of %d", vr.room)]++
					break
				}
			}
		}
		for s, g := range gens {
			if g != nil && g.Done() {
				replies[on[s]], done[on[s]] = g.Finish(), true
				gens[s] = nil
			}
		}
	}
	d.Settle()
	qwen.Release(b, sessions)
	return ran, prompts, replies
}

// partsAtANearTie reports whether a reply on fixed rows (got) and the reply
// alone (want) agree up to their first token that differs, and that token is
// a near tie: in the one-pass logits of the reply alone at that step, the two
// tokens lie within nearTie of the largest logit. It returns the gap. A
// parting at a clear choice, or where one reply ends first, is a wrong logit
// and not rounding: it is not accepted.
func partsAtANearTie(b *ggml.Backend, m *Model, prompt, got, want []int32) (float64, bool) {
	k := 0
	for k < len(got) && k < len(want) && got[k] == want[k] {
		k++
	}
	if k == len(got) || k == len(want) {
		return 0, false
	}
	full := append(append([]int32{}, prompt...), want[:k]...)
	n := len(full)
	vocab := m.Cfg.UnpaddedVocab
	logits := b.Floats(m.logits(m.hidden(b.FromInt32(full, n), n, 0, m.newCaches(), nil)))
	row := logits[(n-1)*vocab : n*vocab]
	scale := 0.0
	for _, x := range row {
		scale = math.Max(scale, math.Abs(float64(x)))
	}
	gap := math.Abs(float64(row[want[k]]) - float64(row[got[k]]))
	return gap, gap <= nearTie*scale
}

// ON FIXED ROWS, REPLIES THAT JOIN AND LEAVE ARE THE REPLIES ALONE.
//
// Four slots decode seven replies on fixed rows (MEMDOORLLM_INKLING_ROWS=1,
// the rows held as MEMDOORLLM_FIXED_ROWS holds them): prompts of 3 to 21
// tokens, inside the sliding window of 8 and past it, joining at
// different steps and ending at different steps; three slots take a
// second reply when their first ends, one of them the next turn of its
// conversation (its prompt, its reply, then more), the others prompts of
// their own, one shorter than the slot's first. The rows are pooled once
// and the step recorded once (MEMDOORLLM_GGML_REPLAY=cpu): every reply after
// the first joins its row in place, every reply that ends leaves it, and
// the 50 steps of the longest reply take the sliding visits' rings of 32
// slots round. Without the recording, every step is computed as usual on
// the one pool. Each reply is the one its conversation generates alone,
// the attention read in f32 (TestGGMLRepliesDecodedTogetherAreTheRepliesDecodedAlone).
// The next turn is compared with its session's next turn alone, read on
// from the caches: a fresh session reading the whole prompt in one pass
// parts from both at its sixth token, a near tie of the tiny model's
// random weights (measured).
func TestGGMLOnFixedRowsRepliesThatJoinAndLeaveAreTheRepliesAlone(t *testing.T) {
	for _, replay := range []string{"cpu", ""} {
		t.Run("MEMDOORLLM_GGML_REPLAY="+replay, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
			t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // one recording: the rows stepped by fours
			t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
			t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
			b := ggml.New()
			defer b.Close()
			m, want := loadTiny(t, b, "f32", false)
			b.PinAll()
			ids := wantTokens(t, want)
			cases := []fixedCase{
				{slot: 0, prompt: ids[:3], gen: 6, after: -1},
				{slot: 1, prompt: ids[:12], gen: 15, join: 1, after: -1},
				{slot: 2, prompt: promptOf(21, 5), gen: 50, join: 3, after: -1},
				{slot: 3, prompt: promptOf(9, 2), gen: 10, join: 5, after: -1},
				{slot: 1, prompt: []int32{7, 9}, gen: 12, after: 1, turn: true},
				{slot: 3, prompt: promptOf(14, 3), gen: 20, after: 3},
				{slot: 0, prompt: promptOf(5, 4), gen: 8, after: 0},
			}
			ran := decodeOnFixedRows(t, b, m, 4, cases)
			t.Logf("%v", ran)
			if ran["pooled"] != 1 || ran["relend failed"] != 1 {
				t.Errorf("the steps ran %v, want one pool, and every reply but the first joined in place", ran)
			}
			if replay != "" && (ran["record"] != 1 || ran["plain"] != 0) {
				t.Errorf("the steps ran %v, want one recorded and the others replayed", ran)
			}
			if replay == "" && (ran["record"] != 0 || ran["replay"] != 0) {
				t.Errorf("the steps ran %v, want every one computed as usual", ran)
			}
		})
	}
}

// ON FIXED ROWS, A FULL VISIT'S RING THAT FILLS IS POOLED AGAIN.
//
// On fixed rows a full visit's pool is a ring of its longest row and the
// spare. With MEMDOORLLM_POOL_SPARE=4, replies of 240 and 251 tokens of prompt
// on two of three slots: the first pools the rows, a ring of 256 slots;
// the second joins a step later, its keys ending at slot 240 and starting
// before slot 0, at the ring's end. Six steps on, the ring would write
// over its first key: every row is taken back and pooled again. A third
// reply of 600 tokens does not fit the new ring, of 512 slots, and stacks every row again.
// The replies are the ones fresh sessions generate alone.
func TestGGMLOnFixedRowsAFullRingThatFillsIsPooledAgain(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // its recordings counted: the rows stepped by fours
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_POOL_SPARE", "4")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	cases := []fixedCase{
		{slot: 0, prompt: promptOf(240, 7), gen: 30, after: -1, unsure: true},
		{slot: 1, prompt: promptOf(251, 8), gen: 30, join: 1, after: -1, unsure: true},
		{slot: 2, prompt: promptOf(600, 9), gen: 10, join: 12, after: -1, unsure: true},
	}
	ran := decodeOnFixedRows(t, b, m, 3, cases)
	t.Logf("%v", ran)
	if ran["pooled"] < 3 || ran["relend failed"] != 2 || ran["record"] != ran["pooled"] {
		t.Errorf("the steps ran %v, want a pool again when the ring fills and when a reply does not fit, each recorded", ran)
	}
}

// The same replies, their caches told how long each gets: the rings hold
// every reply to its end and are made again only for the reply that
// does not fit.
func TestGGMLOnFixedRowsARingHoldsTheRepliesToTheirEnd(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // its recordings counted: the rows stepped by fours
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_POOL_SPARE", "4")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	cases := []fixedCase{
		{slot: 0, prompt: promptOf(240, 7), gen: 30, after: -1},
		{slot: 1, prompt: promptOf(251, 8), gen: 30, join: 1, after: -1},
		{slot: 2, prompt: promptOf(600, 9), gen: 10, join: 12, after: -1},
	}
	ran := decodeOnFixedRows(t, b, m, 3, cases)
	t.Logf("%v", ran)
	if ran["pooled"] != 2 || ran["relend failed"] != 2 || ran["record"] != 2 {
		t.Errorf("the steps ran %v, want one pool at the start and one for the reply that does not fit, each recorded once", ran)
	}
}

// A sliding visit's ring on fixed rows has room for what its rows reach by
// the ends of their replies when that is less than the window
// (MEMDOORLLM_INKLING_RING_FIT): the replies are the replies alone, a
// reply that fits joins in place, and one that would pass the ring is
// pooled again with a larger one.
func TestGGMLOnFixedRowsASlidingRingHasRoomForItsRepliesOnly(t *testing.T) {
	for _, fit := range []string{"0", "1"} {
		t.Run("fit "+fit, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
			t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
			t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
			t.Setenv("MEMDOORLLM_POOL_SPARE", "4")
			t.Setenv("MEMDOORLLM_INKLING_RING_FIT", fit)
			b := ggml.New()
			defer b.Close()
			m, _ := loadTinyWindow(t, b, "f32", false, 128)
			b.PinAll()
			cases := []fixedCase{
				{slot: 0, prompt: promptOf(20, 7), gen: 12, after: -1},
				{slot: 1, prompt: promptOf(15, 8), gen: 12, join: 1, after: -1},
				{slot: 2, prompt: promptOf(18, 9), gen: 6, join: 3, after: -1},
				{slot: 2, prompt: promptOf(60, 10), gen: 10, after: 2},
			}
			ran := decodeOnFixedRows(t, b, m, 3, cases)
			t.Logf("%v", ran)
			if fit == "0" {
				if ran["ring of 128"] != ran["pooled"] {
					t.Errorf("the steps ran %v, want every ring of the window", ran)
				}
				return
			}
			if ran["ring of 64"] != 1 || ran["ring of 96"] != 1 || ran["pooled"] != 2 {
				t.Errorf("the steps ran %v, want a ring of 64 for the first replies (33 slots) and one of 96 when the long reply does not fit", ran)
			}
		})
	}
}

// ON FIXED ROWS, A ROW TAKEN BACK LEAVES THE OTHERS IN PLACE.
//
// Three replies decode on fixed rows, the step recorded; the second's
// conversation is taken back by a use of its own (a mark, as a prompt
// read alone makes): its row holds no conversation from then on, the
// other two rows stay in the pool, and the next step is the recorded one
// run again. Its caches are the length it had.
func TestGGMLOnFixedRowsARowTakenBackLeavesTheOthersInPlace(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	sessions := []*qwen.Session{m.NewBatchSession(), m.NewBatchSession(), m.NewBatchSession()}
	gens := make([]*qwen.Gen, 3)
	for j, p := range [][]int32{ids[:3], ids[:12], promptOf(9, 2)} {
		if gens[j] = sessions[j].Begin(b, p, 20, qwen.SampleParams{}); gens[j] == nil {
			t.Fatalf("reply %d did not begin", j)
		}
	}
	d := m.NewBatchDecoder()
	for i := 0; i < 4; i++ {
		qwen.StepRows(b, d, sessions, gens)
	}
	rb := d.rows
	if rb == nil || !rb.fixed || d.Last != "replay" {
		t.Fatalf("the steps ran %q on %+v, want replayed on fixed rows", d.Last, rb)
	}
	n := sessions[1].Caches[0].Len()
	sessions[1].Caches[0].(*VisitCache).Mark()
	for v, c := range sessions[1].Caches {
		if c.(*VisitCache).lent != nil || c.Len() != n {
			t.Fatalf("visit %d: lent %v, %d tokens, want taken back at %d", v, c.(*VisitCache).lent != nil, c.Len(), n)
		}
	}
	if rb.gone || rb.rows[1] != nil || rb.rows[0] == nil || rb.rows[2] == nil {
		t.Fatalf("the batch gone %v, rows held %v %v %v, want only row 1 taken back", rb.gone, rb.rows[0] != nil, rb.rows[1] != nil, rb.rows[2] != nil)
	}
	gens[1] = nil
	qwen.StepRows(b, d, sessions, gens)
	if d.Last != "replay" || d.rows != rb {
		t.Errorf("the step after ran %q, want the recorded step run again on the same pool", d.Last)
	}
	if got := sessions[1].Caches[0].Len(); got != n {
		t.Errorf("the row taken back holds %d tokens after a step, want %d", got, n)
	}
}

// ON FIXED ROWS, A REPLY TAKEN BACK WITH NO ROOM KEEPS ITS CONVERSATION.
//
// A row taken back while its reply decodes (every row is, when a prompt
// cannot join the batch) is the reply's caches given back, whatever the
// device's room: dropped, the reply decoded on without its prompt, out of
// step with the batch, which was pooled and recorded again at every step
// (16 agents of Inkling 2 Mini after a burst of 40, RTX 5090: 700 ms a
// step). The reply after it is the reply alone.
func TestGGMLOnFixedRowsAReplyTakenBackWithNoRoomKeepsItsConversation(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	wantReply := m.NewBatchSession().Generate(b, ids[:12], 20, qwen.SampleParams{})
	sessions := []*qwen.Session{m.NewBatchSession(), m.NewBatchSession(), m.NewBatchSession()}
	gens := make([]*qwen.Gen, 3)
	for j, p := range [][]int32{ids[:3], ids[:12], promptOf(9, 2)} {
		if gens[j] = sessions[j].Begin(b, p, 20, qwen.SampleParams{}); gens[j] == nil {
			t.Fatalf("reply %d did not begin", j)
		}
	}
	d := m.NewBatchDecoder()
	for i := 0; i < 4; i++ {
		qwen.StepRows(b, d, sessions, gens)
	}
	if d.rows == nil || !d.rows.fixed {
		t.Fatalf("the steps ran %q, want fixed rows", d.Last)
	}
	old := deviceFree
	deviceFree = func(engine.Backend) int64 { return 0 }
	n := sessions[1].Caches[0].Len()
	qwen.Reclaim(b, sessions, 1)
	deviceFree = old
	if got := sessions[1].Caches[0].Len(); got != n {
		t.Fatalf("the reply taken back holds %d tokens, want %d", got, n)
	}
	for !gens[1].Done() {
		qwen.StepRows(b, d, sessions, gens)
	}
	if got := gens[1].Finish(); fmt.Sprint(got) != fmt.Sprint(wantReply) {
		t.Errorf("the reply taken back went on to %v, want %v", got, wantReply)
	}
}

// A device with no room for a row given back: the rows of the replies
// that end are dropped, not copied out of the pool, and the replies after
// them are still the replies alone.
func TestGGMLOnFixedRowsARowWithNoRoomToGiveBackIsDropped(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0") // its recordings counted: the rows stepped by fours
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	old := deviceFree
	deviceFree = func(engine.Backend) int64 { return 0 }
	defer func() { deviceFree = old }()
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	cases := []fixedCase{
		{slot: 0, prompt: promptOf(240, 7), gen: 12, after: -1},
		{slot: 1, prompt: promptOf(251, 13), gen: 20, join: 1, after: -1},
		{slot: 2, prompt: promptOf(260, 9), gen: 16, join: 2, after: -1},
		{slot: 0, prompt: promptOf(270, 11), gen: 10, join: 14, after: 0},
	}
	ran := decodeOnFixedRows(t, b, m, 3, cases)
	t.Logf("%v", ran)
	for _, s := range []string{"pooled", "record"} {
		if ran[s] != 1 {
			t.Errorf("the steps ran %v, want one pool and one recording", ran)
		}
	}
}

// ON FIXED ROWS, REPLIES DRAWN FROM CANDIDATES ARE THE REPLIES ALONE.
//
// A replayed step reads each row's candidates and their probabilities
// among every token, both taken on the device (MEMDOORLLM_GGML_TOPK,
// MEMDOORLLM_GGML_TOPK_PROBS), and not every logit: Inkling 2's own
// sampling has no top-k, and 40 rows of 201,024 logits drawn on the host
// were 12 ms of a 59 ms step (RTX 5090). Greedy replies here, which take
// the top candidate: three conversations joining a step apart, each the
// reply a fresh session generates alone from every logit.
func TestGGMLOnFixedRowsRepliesFromCandidatesAreTheRepliesAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", true, 16)
	ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", true, 1)
	defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", false, 0)
	defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", false, 0)
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	before, probs := ggml.CandidateSteps(), ggml.ProbSteps()
	ran := decodeOnFixedRows(t, b, m, 3, []fixedCase{
		{slot: 0, prompt: ids[:12], gen: 14, after: -1},
		{slot: 1, prompt: ids[:9], gen: 12, join: 1, after: -1},
		{slot: 2, prompt: ids[:15], gen: 10, join: 2, after: -1},
	})
	t.Logf("%v", ran)
	if got := ggml.CandidateSteps() - before; got < 8 {
		t.Errorf("%d steps read candidates (the steps ran %v), want most of them", got, ran)
	}
	if got := ggml.ProbSteps() - probs; got != 0 {
		t.Errorf("%d runs computed probabilities that greedy replies do not read", got)
	}
}

// ON FIXED ROWS, REPLIES DRAWN AT A TEMPERATURE FROM CANDIDATES ARE THE REPLIES FROM EVERY LOGIT.
//
// A reply drawn at a temperature with no top-k (Inkling 2's own sampling)
// draws from its row's candidates and their probabilities among every
// token, computed after the run that needs them from its logits
// (MEMDOORLLM_GGML_TOPK_PROBS): the softmax over every logit was 0.11 ms of
// every 40-row step, needed or not (RTX 5090, finding 362). Three replies
// at temperatures 0.7, 1 and 1.3, seeded, each the reply the same rows draw
// from every logit on the host. Not the reply alone: at a temperature the
// batched logits' rounding moves a draw (the step before computed the
// probabilities in its graph and parted the same way).
func TestGGMLOnFixedRowsRepliesDrawnAtATemperatureFromCandidatesAreTheRepliesFromEveryLogit(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	cases := []fixedCase{
		{slot: 0, prompt: ids[:12], gen: 14, after: -1, p: qwen.SampleParams{Temp: 0.7, Seed: 1}},
		{slot: 1, prompt: ids[:9], gen: 12, join: 1, after: -1, p: qwen.SampleParams{Temp: 1, Seed: 2}},
		{slot: 2, prompt: ids[:15], gen: 10, join: 2, after: -1, p: qwen.SampleParams{Temp: 1.3, Seed: 3}},
	}
	_, _, all := runOnFixedRows(t, b, m, 3, cases)
	ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", true, 16)
	ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", true, 1)
	defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", false, 0)
	defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", false, 0)
	before := ggml.ProbSteps()
	ran, _, got := runOnFixedRows(t, b, m, 3, cases)
	t.Logf("%v", ran)
	for i := range cases {
		if fmt.Sprint(got[i]) != fmt.Sprint(all[i]) {
			t.Errorf("reply %d: from candidates %v\nfrom every logit %v", i, got[i], all[i])
		}
	}
	if n := ggml.ProbSteps() - before; n < 8 {
		t.Errorf("%d runs computed their candidates' probabilities (the steps ran %v), want most of them", n, ran)
	}
}

// ON FIXED ROWS, A STEP COMPUTES THE FIRST ROWS WHEN THE LAST HOLD NO REPLY.
//
// Past a few replies every slot is a row of the pools, and 12 replies
// among 40 slots were a step of 40.9 ms where 12 rows take 28.0 (RTX
// 5090): the rows up to the last reply, by fours, run a recorded step of
// their own over the same pools and windows (BatchDecoder.StepFirst, the
// Qwen3.5 family's block). Twelve slots here: three replies in the first
// four, then a reply in slot 6 while they decode (every row of eight
// computed, the first eight), then one in slot 1 again after its reply
// ended; each is the reply a fresh session generates alone, from every
// logit and from candidates.
func TestGGMLOnFixedRowsAStepComputesTheFirstRows(t *testing.T) {
	for _, cands := range []bool{false, true} {
		t.Run(fmt.Sprint("candidates ", cands), func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
			t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
			t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
			if cands {
				ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", true, 16)
				ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", true, 1)
				defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK", false, 0)
				defer ggml.SetFastPath("MEMDOORLLM_GGML_TOPK_PROBS", false, 0)
			}
			b := ggml.New()
			defer b.Close()
			m, want := loadTiny(t, b, "f32", false)
			b.PinAll()
			ids := wantTokens(t, want)
			before := FirstRowSteps
			ran := decodeOnFixedRows(t, b, m, 12, []fixedCase{
				{slot: 0, prompt: ids[:12], gen: 30, after: -1},
				{slot: 1, prompt: ids[:9], gen: 8, join: 1, after: -1},
				{slot: 2, prompt: ids[:15], gen: 10, join: 2, after: -1},
				{slot: 6, prompt: ids[:10], gen: 6, join: 6, after: -1},
				{slot: 1, prompt: ids[:7], gen: 9, join: 16, after: 1},
			})
			t.Logf("%v, %d steps recorded over first rows", ran, FirstRowSteps-before)
			if got := FirstRowSteps - before; got < 2 {
				t.Errorf("%d steps were recorded over first rows, want one for four rows and one for eight", got)
			}
			if ran["replay"] < 20 {
				t.Errorf("the steps ran %v, want most of them replayed", ran)
			}
		})
	}
}

// ON FIXED ROWS, ONE ROW ALONE IS RECORDED ONCE AND REPLAYED.
//
// The engine stacks the rows that hold replies (Engine.rowsInUse): one
// stream decodes on one row. A batch of one row is pooled as any other
// and its step replayed: before, one row was never pooled, the forward
// took the row back in the middle of the recording and every token
// recorded its step again or ran it as usual (Inkling 2 Mini, RTX 5090:
// 35.8 ms a token against 14.6). The reply is the one a fresh session
// generates alone.
func TestGGMLOnFixedRowsOneRowAloneIsRecordedOnceAndReplayed(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	ran := decodeOnFixedRows(t, b, m, 1, []fixedCase{{slot: 0, prompt: ids[:12], gen: 30, after: -1}})
	t.Logf("%v", ran)
	if ran["plain"] != 0 || ran["record"] != 1 || ran["replay"] < 25 {
		t.Errorf("the steps ran %v, want the step recorded once and replayed", ran)
	}
}
