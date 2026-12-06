//go:build darwin && arm64 && cgo

package inkling2

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// A BATCHED STEP GIVES EACH CONVERSATION THE LOGITS OF ITS STEP ALONE.
//
// Three conversations of the f32 model, at positions 2, 11 and 7, read
// their prompts one at a time and then decode six tokens together in
// batched steps: the experts, the projections and the mixes read the three
// tokens at once, the attention and the convolutions each conversation's
// own caches. Each step's logits are those of the conversation's step
// alone, to 1e-5 of the largest logit.
func TestABatchedStepGivesTheLogitsOfAStepAlone(t *testing.T) {
	b, m, want := tiny(t, "f32")
	checkBatchSteps(t, b, m, wantTokens(t, want), 6, 1e-5)
}

// REPLIES DECODED TOGETHER ARE THE REPLIES DECODED ALONE.
//
// Three sessions begin their replies one after the other and decode them
// through the shared batch loop, the batch shrinking as each reply ends:
// greedy, each reply is the one its session generates alone. The caches
// can then go back to the same marks, and a next turn reads on from the
// prompt's mark as a fresh session reads it.
func TestRepliesDecodedTogetherAreTheRepliesDecodedAlone(t *testing.T) {
	b, m, want := tiny(t, "f32")
	checkBatchGreedy(t, b, m, wantTokens(t, want), 2e-4)
}

// A SESSION THAT DECODES IN A BATCH HAS NO DRAFT HEAD.
//
// With the draft head loaded, NewSession speculates and its caches end with
// the draft's; NewBatchSession's are the visits' alone, which a batched
// step reads. A batch of sessions with the draft's cache is refused: a
// step of several conversations does not feed it.
func TestABatchSessionHasNoDraftHead(t *testing.T) {
	b, m, want := tiny(t, "f32")
	raw, err := os.ReadFile(filepath.Join("testdata", "tiny-draft", "mtp_config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg DraftConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if err := m.LoadDraft(filepath.Join("testdata", "tiny-draft"), cfg); err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	visits := m.Cfg.Visits()
	if s := m.NewSession(); s.Speculator == nil || s.NLayers != visits+1 {
		t.Fatalf("NewSession: speculates %v, %d caches", s.Speculator != nil, s.NLayers)
	}
	if s := m.NewBatchSession(); s.Speculator != nil || s.NLayers != visits {
		t.Fatalf("NewBatchSession: speculates %v, %d caches, want %d", s.Speculator != nil, s.NLayers, visits)
	}
	ids := wantTokens(t, want)
	checkBatchGreedy(t, b, m, ids, 2e-4)

	s := m.NewSession()
	s.Prefill(b, ids[:4], nil)
	defer func() {
		if recover() == nil {
			t.Error("a batch of sessions with the draft's cache was stepped")
		}
	}()
	m.NewBatchDecoder().Step(b, []int32{ids[4]}, []int{4}, [][]qwen.LayerCache{s.Caches})
}
