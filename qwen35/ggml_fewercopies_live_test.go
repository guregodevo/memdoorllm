//go:build ggml

package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// A PROMPT READ WITH FEWER COPIES GIVES THE SAME LOGITS (MEMDOORLLM_GGML_FEWER_COPIES=1),
// on ggml, with the projections fused (MEMDOORLLM_FUSE_PROJ=1).
//
// Prompts of 2, 5 and 300 tokens are prefilled in chunks of 64, then 6
// tokens decoded fed the same tokens, with the copies and without: the delta
// net convolves its prompt from the fused projection where it lies, and the
// tail it keeps for the next step is the same. Every logit is the same bits.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_FUSE_PROJ=1 go test -tags ggml ./qwen35 -run FewerCopies -v
func TestAPromptReadWithFewerCopiesGivesTheSameLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer ggml.SetFewerCopies(ggml.SetFewerCopies(false))
	run := func(fewer bool, p []int32, force []int32) [][]float32 {
		ggml.SetFewerCopies(fewer)
		s := m.NewSession()
		s.PrefillChunk = 64
		l := s.Prefill(b, p, nil)
		out := [][]float32{l}
		off := len(p)
		for _, tok := range force {
			l = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
			out = append(out, l)
			off++
		}
		return out
	}
	for _, n := range []int{2, 5, 300} {
		p := make([]int32, n)
		for i := range p {
			p[i] = int32(1000 + (i*7919)%30000)
		}
		force := []int32{13, 198, 11, 279, 1879, 315}
		want, got := run(false, p, force), run(true, p, force)
		for s := range want {
			for j := range want[s] {
				if want[s][j] != got[s][j] {
					t.Fatalf("prompt of %d tokens, step %d: logit %d is %v with fewer copies, %v without", n, s, j, got[s][j], want[s][j])
				}
			}
		}
		t.Logf("prompt of %d tokens: %d steps, every logit the same", n, len(want))
	}
}
