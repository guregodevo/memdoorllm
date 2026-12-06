//go:build ggml

package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// A BATCHED STEP WHOSE RoPE READS THE ROWS WHERE THEY LIE GIVES THE SAME
// LOGITS (MEMDOORLLM_ROW_ROPE), on ggml.
//
// Three conversations of different lengths decode four tokens in one batch,
// with q, k and v permuted to RoPE's layout and back and with RoPE reading
// them where the projection left them. The values RoPE and the pool read are
// the same in both, so every logit is the same bits.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run RoPEReadsTheRows -v
func TestABatchedStepWhoseRoPEReadsTheRowsWhereTheyLieGivesTheSameLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer SetRowRoPE(SetRowRoPE(false))
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	steps := [][]int32{{264, 30, 279}, {1879, 11, 315}, {13, 198, 11}, {279, 1879, 315}}
	run := func(on bool) [][]float32 {
		SetRowRoPE(on)
		caches := make([][]qwen.LayerCache, len(prompts))
		offsets := make([]int, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			s.Prefill(b, p, nil)
			caches[j], offsets[j] = s.Caches, len(p)
			for _, c := range s.Caches {
				b.Pin(c.Tensors()...)
			}
		}
		var out [][]float32
		for _, ids := range steps {
			out = append(out, b.Floats(m.ForwardBatch(b, ids, offsets, caches)))
			for j := range offsets {
				offsets[j]++
			}
		}
		return out
	}
	want, got := run(false), run(true)
	for s := range want {
		for i := range want[s] {
			if want[s][i] != got[s][i] {
				t.Fatalf("step %d: logit %d is %v with RoPE on the rows where they lie, %v with the permuted copies", s, i, got[s][i], want[s][i])
			}
		}
		t.Logf("step %d: %d logits, every one the same", s, len(want[s]))
	}
}
