//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A BATCHED STEP ON GGML GIVES EACH CONVERSATION THE LOGITS OF ITS STEP
// ALONE.
//
// TestABatchedStepGivesTheLogitsOfAStepAlone on the ggml backend (the CPU
// device here, CUDA on a GPU host): from the second step on, each
// conversation's token goes through the backend's own attention over its
// caches read in place and its own convolution windows, and the batch's
// tokens through one quantized matmul a projection. With the attention's
// query and caches read in f16, as on a GPU, and in f32. Held to 2e-3 of
// the largest logit, as a chunk is held to one pass; on the CPU device the
// two are the same to the bit (measured). With MEMDOORLLM_INKLING_ROWS=1 the
// rows are pooled (rowBatch): one attention and one convolution a visit
// for all of them, the same bits in f16, over 70 steps: a sliding visit's
// pool is a ring of 32 slots, which the rows go round twice. In f32 the
// ring puts a row's keys in other places of the sums than its step alone
// reads them in, and the tiny model's random weights grow the rounding to
// 2.8% of the largest logit, as a recorded step's reads did (finding 10
// of docs/performance.md): pooled rows are checked in f16, as a GPU reads.
func TestGGMLABatchedStepGivesTheLogitsOfAStepAlone(t *testing.T) {
	for _, rows := range []string{"", "1"} {
		for _, f32 := range []string{"0", "1"} {
			if rows == "1" && f32 == "1" {
				continue
			}
			steps := 6
			if rows == "1" {
				steps = 70
			}
			t.Run("MEMDOORLLM_INKLING_ROWS="+rows+",MEMDOORLLM_GGML_REL_F32="+f32, func(t *testing.T) {
				t.Setenv("MEMDOORLLM_INKLING_ROWS", rows)
				t.Setenv("MEMDOORLLM_GGML_REL_F32", f32)
				b := ggml.New()
				defer b.Close()
				m, want := loadTiny(t, b, "f32", false)
				b.PinAll()
				checkBatchSteps(t, b, m, wantTokens(t, want), steps, 2e-3)
			})
		}
	}
}

// REPLIES DECODED TOGETHER ON GGML ARE THE REPLIES DECODED ALONE.
//
// TestRepliesDecodedTogetherAreTheRepliesDecodedAlone on the ggml backend,
// the attention read in f32: in f16 a next turn read from a mark and the
// same turn read in one pass part by more than the logits' tolerance on the
// tiny model's random weights, batched or not (TestGGMLStepsFollowOnePass).
// With the rows pooled too (MEMDOORLLM_INKLING_ROWS=1): a session used alone
// after the batch (the next turn's prompt) takes its rows back, and the
// other rows with them.
func TestGGMLRepliesDecodedTogetherAreTheRepliesDecodedAlone(t *testing.T) {
	for _, rows := range []string{"", "1"} {
		t.Run("MEMDOORLLM_INKLING_ROWS="+rows, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_ROWS", rows)
			t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
			b := ggml.New()
			t.Cleanup(b.Close)
			m, want := loadTiny(t, b, "f32", false)
			b.PinAll()
			checkBatchGreedy(t, b, m, wantTokens(t, want), 2e-3)
		})
	}
}

// replayCase is a conversation of the recorded-step tests: its prompt, the
// tokens it generates, and the step of the batch it joins at.
type replayCase struct {
	prompt []int32
	gen    int
	join   int
}

// decodeTogether decodes the cases greedily through qwen.StepBatch on one
// batch decoder, each joining at its step and leaving when its reply ends,
// then checks every reply against the one its session generates alone. It
// returns how the steps ran.
func decodeTogether(t *testing.T, b *ggml.Backend, m *Model, cases []replayCase) map[string]int {
	t.Helper()
	d := m.NewBatchDecoder()
	gens := make([]*qwen.Gen, len(cases))
	ran := map[string]int{} // and "pooled": the batches the rows were lent to
	var pool *rowBatch
	for step := 0; ; step++ {
		var live []*qwen.Gen
		pending := false
		for j, rc := range cases {
			if gens[j] == nil && rc.join == step {
				if gens[j] = m.NewBatchSession().Begin(b, rc.prompt, rc.gen, qwen.SampleParams{}); gens[j] == nil {
					t.Fatalf("conversation %d did not begin", j)
				}
			}
			if gens[j] == nil {
				pending = true
			} else if !gens[j].Done() {
				live = append(live, gens[j])
			}
		}
		if len(live) == 0 && !pending {
			break
		}
		if step > 1000 {
			t.Fatal("the replies do not end")
		}
		if len(live) == 0 {
			continue
		}
		qwen.StepBatch(b, d, live)
		if len(live) > 1 {
			ran[d.Ran()]++
			if d.rows != nil && d.rows != pool {
				pool = d.rows
				ran["pooled"]++
			}
		}
	}
	d.Drop()
	for j, rc := range cases {
		got := gens[j].Finish()
		want := m.NewBatchSession().Generate(b, rc.prompt, rc.gen, qwen.SampleParams{})
		if fmt.Sprint(got) == fmt.Sprint(want) {
			continue
		}
		gap, ok := partsAtANearTie(b, m, rc.prompt, got, want)
		if !ok {
			t.Errorf("conversation %d: together %v\nalone %v", j, got, want)
			continue
		}
		t.Logf("conversation %d: parts from the reply alone at a near tie, logits %.3g apart", j, gap)
	}
	return ran
}

// promptOf is n tokens of the tiny model's vocabulary, from seed.
func promptOf(n, seed int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32((seed*31 + i*17 + i*i) % 119)
	}
	return p
}

// A RECORDED BATCHED STEP RUN AGAIN GIVES EACH CONVERSATION THE LOGITS OF
// ITS STEP ALONE.
//
// TestGGMLABatchedStepGivesTheLogitsOfAStepAlone on pooled rows
// (MEMDOORLLM_INKLING_ROWS=1) with the batched step recorded at the first step and run again for the 69 after it, the sliding visits' rings gone round twice
// (MEMDOORLLM_GGML_REPLAY=cpu), the caches read in f16 as on a GPU: the logits
// are those of each conversation's step alone, to the bit on the CPU
// device (measured).
func TestGGMLARecordedBatchedStepGivesTheLogitsOfAStepAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	checkBatchStepsRan(t, b, m, wantTokens(t, want), 70, 2e-3, func(step int) string {
		if step == 0 {
			return "record"
		}
		return "replay"
	})
}

// A RECORDED BATCHED STEP RUN AGAIN GIVES EACH CONVERSATION THE TOKENS IT
// GENERATES ALONE.
//
// Four conversations of different lengths decode 40 tokens together on
// pooled rows (MEMDOORLLM_INKLING_ROWS=1) with the batched step recorded once and run again (MEMDOORLLM_GGML_REPLAY=cpu):
// one inside the sliding window of 8 at first, the others past it, every
// one past it later. The step is recorded at the first of the 39 batched
// steps and replayed for the 38 others, and each reply is the one its
// session generates alone, itself replayed. The attention reads in f32, as
// TestGGMLRepliesDecodedTogetherAreTheRepliesDecodedAlone: in f16 the
// third conversation parts from its reply alone at its tenth token, the
// same with #75's step of one attention per conversation (measured), a
// near tie of the tiny model's random weights that the batch's projections
// of four rows round to the other side.
func TestGGMLARecordedBatchedStepGivesTheTokensAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	cases := []replayCase{
		{prompt: ids[:3], gen: 40},
		{prompt: ids[:12], gen: 40},
		{prompt: append([]int32{9, 40, 3}, ids[10:15]...), gen: 40},
		{prompt: promptOf(21, 5), gen: 40},
	}
	ran := decodeTogether(t, b, m, cases)
	if ran["record"] != 1 || ran["replay"] != 38 || ran["plain"] != 0 || ran["pooled"] != 1 {
		t.Errorf("the steps ran %v, want 1 recorded and 38 replayed", ran)
	}
}

// A CHANGE OF ROWS RECORDS THE STEP AGAIN.
//
// On pooled rows (MEMDOORLLM_INKLING_ROWS=1), the steps recorded: replies of
// 6, 15 and 30 tokens begin together, one of 20 joins at the fifth step
// and one of 12 at the eighth. Each reply that ends and each
// that joins changes the rows: the rows go back to their caches, the new
// ones are pooled and the step is recorded again, and every reply is the
// one its session generates alone.
func TestGGMLAChangeOfRowsRecordsTheStepAgain(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	cases := []replayCase{
		{prompt: ids[:3], gen: 6},
		{prompt: ids[:12], gen: 15},
		{prompt: promptOf(9, 2), gen: 30},
		{prompt: promptOf(14, 3), gen: 20, join: 5},
		{prompt: promptOf(5, 4), gen: 12, join: 8},
	}
	ran := decodeTogether(t, b, m, cases)
	if ran["record"] != ran["pooled"] || ran["pooled"] < 5 || ran["replay"] == 0 {
		t.Errorf("the steps ran %v, want a batch and a recording at each change of rows, and replays between", ran)
	}
	t.Logf("%v", ran)
}

// A STEP PAST A BUCKET, OR PAST ITS POOL'S ROOM, STAYS RIGHT.
//
// Two conversations of 240 and 251 tokens decode 30 more together on
// pooled rows (MEMDOORLLM_INKLING_ROWS=1), the step recorded: their
// next tokens pass slot 256, the end of the slots the step reads, and the
// step is recorded again there. With MEMDOORLLM_POOL_SPARE=4 the pools end at
// slot 256 too, and the batch is pooled again there: the rows back to
// their caches, then into new pools. The replies are the ones their
// sessions generate alone.
func TestGGMLAStepPastABucketStaysRight(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	for _, spare := range []string{"", "4"} {
		t.Run("MEMDOORLLM_POOL_SPARE="+spare, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_POOL_SPARE", spare)
			b := ggml.New()
			defer b.Close()
			m, _ := loadTiny(t, b, "f32", false)
			b.PinAll()
			cases := []replayCase{
				{prompt: promptOf(240, 7), gen: 30},
				{prompt: promptOf(251, 8), gen: 30},
			}
			ran := decodeTogether(t, b, m, cases)
			pools := 1
			if spare == "4" {
				pools = 2
			}
			if ran["record"] != 2 || ran["replay"] != 27 || ran["pooled"] != pools {
				t.Errorf("the steps ran %v, want 2 recorded, 27 replayed and %d pools", ran, pools)
			}
		})
	}
}

// A RING TAKEN BACK HOLDS THE WINDOW.
//
// On pooled rows (MEMDOORLLM_INKLING_ROWS=1), the step recorded, two replies
// of 29 and 50 tokens: the first ends 28 steps after the rows were
// pooled, when the sliding visits' rings of 32 slots have gone round once
// and the last 7 keys of each row lie at the ring's end and its start.
// The rows go back to caches of their own, those 7 keys in order, and the
// second reply goes on alone: both replies are the ones their sessions
// generate alone.
func TestGGMLARingTakenBackHoldsTheWindow(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	cases := []replayCase{
		{prompt: promptOf(12, 9), gen: 29},
		{prompt: promptOf(9, 10), gen: 50},
	}
	ran := decodeTogether(t, b, m, cases)
	if ran["pooled"] != 1 {
		t.Errorf("the steps ran %v, want one batch", ran)
	}
}
