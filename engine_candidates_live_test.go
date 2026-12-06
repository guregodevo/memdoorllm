//go:build ggml

package llm

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// SAMPLED REPLIES ARE THE SAME FROM EACH ROW'S CANDIDATES.
//
// Three prompts sampled together (temperature 1, top-k 20, top-p 0.95, a
// seed, the engine's repetition penalty), once reading every logit and once
// each row's 128 most likely tokens (MEMDOORLLM_GGML_TOPK=128) on the replayed
// steps: the texts are the same.
func TestSampledRepliesAreTheSameFromEachRowsCandidates(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	e := batchEngine(t, 3)
	prompts := [][]Message{
		userPrompt("Name three prime numbers."),
		userPrompt("Write one sentence about the sea, and nothing else."),
		userPrompt("What is 12 times 12? Answer with the number and a short explanation of how you got it."),
	}
	opts := Options{Temp: 1, TopK: 20, TopP: 0.95, Seed: 7, MaxTokens: 48}
	run := func(n int) []string {
		was := ggml.TopKCandidates
		ggml.TopKCandidates = n
		defer func() { ggml.TopKCandidates = was }()
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		return decodeTogether(t, e, prompts, opts)
	}
	every := run(0)
	cands := run(128)
	for i := range prompts {
		t.Logf("prompt %d every logit %q", i, every[i])
		t.Logf("prompt %d candidates  %q", i, cands[i])
		if every[i] != cands[i] {
			t.Errorf("prompt %d:\n every logit %q\n candidates  %q", i, every[i], cands[i])
		}
	}
}

// ON FIXED ROWS, SAMPLED REPLIES ARE THE SAME FROM EACH ROW'S CANDIDATES.
//
// The prompts and sampling above on fixed rows, held rows kept by their
// gates, in four slots so that one is held throughout: once reading every
// logit, once each row's 128 most likely tokens on the replayed steps
// (qwen35.BatchDecoder.StepRowsCandidates), and that again over the slots
// in use (MEMDOORLLM_ROW_PREFIX=1). The texts are the same.
func TestOnFixedRowsSampledRepliesAreTheSameFromEachRowsCandidates(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	fixed, gate, first := fixedRows, engine.HoldByGate, engine.RowPrefix
	fixedRows, engine.HoldByGate = true, true
	t.Cleanup(func() { fixedRows, engine.HoldByGate, engine.RowPrefix = fixed, gate, first })
	e := batchEngine(t, 4)
	sameKernels(t)
	prompts := [][]Message{
		userPrompt("Name three prime numbers."),
		userPrompt("Write one sentence about the sea, and nothing else."),
		userPrompt("What is 12 times 12? Answer with the number and a short explanation of how you got it."),
	}
	opts := Options{Temp: 1, TopK: 20, TopP: 0.95, Seed: 7, MaxTokens: 48}
	run := func(n, prefix int) []string {
		was := ggml.TopKCandidates
		ggml.TopKCandidates, engine.RowPrefix = n, prefix
		defer func() { ggml.TopKCandidates = was }()
		if e.slotDecoder != nil {
			e.slotDecoder.Settle()
		}
		e.session, e.slots = e.q35.NewSession(), nil
		return decodeTogether(t, e, prompts, opts)
	}
	every := run(0, 0)
	for name, cands := range map[string][]string{"candidates": run(128, 0), "candidates over the slots in use": run(128, 1)} {
		for i := range prompts {
			t.Logf("prompt %d every logit %q", i, every[i])
			t.Logf("prompt %d %s %q", i, name, cands[i])
			if every[i] != cands[i] {
				t.Errorf("prompt %d, %s:\n every logit %q\n candidates  %q", i, name, every[i], cands[i])
			}
		}
	}
}
