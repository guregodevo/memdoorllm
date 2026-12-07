//go:build ggml

package qwen35

import (
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// PROMPT LOOKUP GIVES THE REPLY OF PLAIN DECODING, on ggml.
//
// A prompt that repeats a sequence is continued by the model, so the lookup
// finds its matches in it. Greedy and sampled replies (a fixed seed) are
// decoded with and without lookup, and must be the same tokens. On the CPU
// they are the bits of plain decoding; on a GPU a multi-token forward
// rounds otherwise from a one-token one, so a reply may part from the plain
// one at a near tie: there the test logs where, and fails only when no draft
// was kept (a lookup that never worked). MEMDOORLLM_GGML_DEVICE=cpu is the
// strict run.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=cpu go test -tags ggml ./qwen35 -run PromptLookup -v
func TestPromptLookupGivesTheRepliesOfPlainDecodingOnGGML(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	// The model's own greedy text, repeated: a copy it is sure of, where a
	// rounding of the logits does not change the token.
	seed := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	unit := append(append([]int32(nil), seed...), m.NewSession().Generate(b, seed, 40, qwen.SampleParams{Temp: 0})...)
	var prompt []int32
	for i := 0; i < 4; i++ {
		prompt = append(prompt, unit...)
	}
	prompt = append(prompt, unit[:5]...)
	for name, p := range map[string]qwen.SampleParams{
		"greedy":  {Temp: 0, Seed: 1},
		"sampled": {Temp: 0.8, TopP: 0.95, Seed: 7},
	} {
		plain := m.NewSession().Generate(b, prompt, 96, p)
		s := m.NewSession()
		s.ForwardAll, s.LookupN, s.LookupK = m.forwardAllT, 3, 16
		got := s.Generate(b, prompt, 96, p)
		t.Logf("%s: %d tokens, %d proposed, %d kept", name, len(got), s.Drafted, s.Accepted)
		if !slices.Equal(got, plain) {
			at := 0
			for at < len(got) && at < len(plain) && got[at] == plain[at] {
				at++
			}
			msg := "%s: the reply parts from plain decoding at token %d of %d (%d, %d)"
			if envvar.Getenv("MEMDOORLLM_GGML_DEVICE") == "gpu" {
				t.Logf(msg, name, at, len(plain), got[min(at, len(got)-1)], plain[min(at, len(plain)-1)])
			} else {
				t.Errorf(msg, name, at, len(plain), got[min(at, len(got)-1)], plain[min(at, len(plain)-1)])
			}
		}
		if s.Accepted == 0 {
			t.Errorf("%s: no proposed token was kept", name)
		}
	}
}
