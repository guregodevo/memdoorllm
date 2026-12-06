//go:build ggml

package qwen35

import (
	"math"
	"testing"
)

// A PROMPT READ IN SLICES GIVES THE NEXT TOKEN OF THE PROMPT READ WHOLE, on
// ggml.
//
// Three prompts of 300 to 700 tokens are read whole, then in slices of 256
// and of 64 tokens (Session.PrefillChunk, as MEMDOORLLM_PREFILL_SLICE reads
// them). The logits after the last token are compared: the same most
// likely token, and the KL divergence of the next-token distributions,
// logged with the largest logit difference. On the CPU the slices are the
// whole prompt's bits; on a GPU the sums round otherwise.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run ReadInSlices -v
//	MEMDOORLLM_BATCH_MODEL=Qwen3.8-27B-4bit for the 27B.
func TestAPromptReadInSlicesGivesTheNextTokenOfThePromptReadWhole(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	base := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	softmax := func(x []float32) []float64 {
		mx := float64(x[0])
		for _, v := range x {
			mx = math.Max(mx, float64(v))
		}
		p := make([]float64, len(x))
		sum := 0.0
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
	for _, n := range []int{300, 500, 700} {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = base[(i*7+i/len(base))%len(base)] + int32(i%5)
		}
		read := func(chunk int) []float32 {
			s := m.NewSession()
			s.PrefillChunk = chunk
			return append([]float32(nil), s.Prefill(b, ids, nil)...)
		}
		whole := read(n + 1)
		pw := softmax(whole)
		for _, chunk := range []int{256, 64} {
			got := read(chunk)
			pg := softmax(got)
			kl, worst, largest := 0.0, 0.0, 0.0
			for i := range whole {
				if pw[i] > 0 && pg[i] > 0 {
					kl += pw[i] * math.Log(pw[i]/pg[i])
				}
				worst = math.Max(worst, math.Abs(float64(whole[i]-got[i])))
				largest = math.Max(largest, math.Abs(float64(whole[i])))
			}
			t.Logf("%d tokens in slices of %d: KL %.2g nats, largest logit difference %.3g of %.3g, top token %d against %d (p %.3f)",
				n, chunk, kl, worst, largest, top(got), top(whole), pw[top(whole)])
			if kl > 0.05 {
				t.Errorf("%d tokens in slices of %d: KL %.3g nats from the prompt read whole", n, chunk, kl)
			}
			if top(got) != top(whole) && pw[top(whole)]-pw[top(got)] > 0.05 {
				t.Errorf("%d tokens in slices of %d: top token %d, the whole prompt's %d (p %.3f against %.3f)", n, chunk, top(got), top(whole), pw[top(got)], pw[top(whole)])
			}
		}
	}
}
