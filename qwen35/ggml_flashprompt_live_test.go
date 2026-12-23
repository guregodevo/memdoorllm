//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// A PROMPT'S ATTENTION IN THE FLASH KERNEL GIVES THE NEXT TOKEN OF THE THREE
// OPS (MEMDOORLLM_GGML_FLASH_PROMPT=1), on ggml.
//
// Three prompts of 300 to 1,100 tokens, each in a new session, read whole and
// in chunks of 256 (a chunk after the first attends over the cache, its
// values copied back from their transposed layout), with the three ops and
// with the flash kernel:
// the logits after the last token, their KL divergence, the largest
// difference, the top token. Skipped on the CPU, which has no such path.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run FlashKernel -v
func TestAPromptsAttentionInTheFlashKernelGivesTheNextTokenOfTheThreeOps(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	if !b.IsCUDA() {
		t.Skip("the flash path for a fresh prompt is CUDA's")
	}
	base := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	read := func(ids []int32, chunk int, flash bool) []float32 {
		defer ggml.SetFreshFlash(ggml.SetFreshFlash(flash))
		s := m.NewSession()
		s.PrefillChunk = chunk
		return append([]float32(nil), s.Prefill(b, ids, nil)...)
	}
	softmax := func(x []float32) []float64 {
		mx := float64(x[0])
		for _, v := range x {
			mx = math.Max(mx, float64(v))
		}
		p, sum := make([]float64, len(x)), 0.0
		for i, v := range x {
			p[i] = math.Exp(float64(v) - mx)
			sum += p[i]
		}
		for i := range p {
			p[i] /= sum
		}
		return p
	}
	top := func(x []float32) int {
		best := 0
		for i, v := range x {
			if v > x[best] {
				best = i
			}
		}
		return best
	}
	for _, n := range []int{300, 700, 1100} {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = base[(i*7+i/len(base))%len(base)] + int32(i%5)
		}
		for _, chunk := range []int{n + 1, 256} {
			ops, fl := read(ids, chunk, false), read(ids, chunk, true)
			po, pf := softmax(ops), softmax(fl)
			kl, worst := 0.0, 0.0
			for i := range ops {
				if po[i] > 0 && pf[i] > 0 {
					kl += po[i] * math.Log(po[i]/pf[i])
				}
				worst = math.Max(worst, math.Abs(float64(ops[i]-fl[i])))
			}
			t.Logf("%d tokens in chunks of %d: KL %.2g nats, largest logit difference %.3g, top token %d against %d (p %.3f)", n, chunk, kl, worst, top(fl), top(ops), po[top(ops)])
			if kl > 0.02 {
				t.Errorf("%d tokens: KL %.3g nats from the three ops", n, kl)
			}
			if top(fl) != top(ops) && po[top(ops)]-po[top(fl)] > 0.05 {
				t.Errorf("%d tokens: top token %d, the three ops' %d", n, top(fl), top(ops))
			}
		}
	}
}

// A PROMPT PAST THE INDEXERS' BUDGET, ITS ATTENTION MASKED BY THEIR PICK IN THE
// FLASH KERNEL, GIVES THE NEXT TOKEN OF THE THREE OPS WITHIN THEIR FLOOR.
//
// Qwen4's prompts of 3,000 and 6,000 tokens (budget 2,048), read in chunks
// of 512 with the three ops and with the flash kernel (SDPAMasked): the
// next token's KL, against the KL of the three ops' chunks of 384 and 768
// against each other. Skipped on the CPU and for a model with no indexer.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_BATCH_MODEL=Qwen4-35B-A3B-4bit-text MEMDOORLLM_GGML_INDEX_MASK=1 \
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run MaskedInTheFlashKernel -v
func TestAPromptPastTheBudgetMaskedInTheFlashKernelGivesTheNextTokenOfTheThreeOps(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	if !b.IsCUDA() {
		t.Skip("the flash path for a prompt is CUDA's")
	}
	if m.KeysBudget() == 0 {
		t.Skip("no indexer")
	}
	base := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	read := func(ids []int32, chunk int, flash bool) []float64 {
		defer ggml.SetFreshFlash(ggml.SetFreshFlash(flash))
		s := m.NewSession()
		s.PrefillChunk = chunk
		x := s.Prefill(b, ids, nil)
		mx := float64(x[0])
		for _, v := range x {
			mx = math.Max(mx, float64(v))
		}
		p, sum := make([]float64, len(x)), 0.0
		for i, v := range x {
			p[i] = math.Exp(float64(v) - mx)
			sum += p[i]
		}
		for i := range p {
			p[i] /= sum
		}
		return p
	}
	kl := func(p, q []float64) float64 {
		d := 0.0
		for i := range p {
			if p[i] > 0 && q[i] > 0 {
				d += p[i] * math.Log(p[i]/q[i])
			}
		}
		return d
	}
	for _, n := range []int{3000, 6000} {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = base[(i*7+i/len(base))%len(base)] + int32(i%5)
		}
		ops, fl := read(ids, 512, false), read(ids, 512, true)
		floor := kl(read(ids, 384, false), read(ids, 768, false))
		d := kl(ops, fl)
		t.Logf("%d tokens in chunks of 512: KL %.2g nats against the three ops, floor %.2g (chunks of 384 against 768)", n, d, floor)
		if d > max(2*floor, 1e-3) {
			t.Errorf("%d tokens: KL %.3g nats, the floor %.3g", n, d, floor)
		}
	}
}
