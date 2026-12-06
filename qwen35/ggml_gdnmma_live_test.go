//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// A PROMPT THROUGH LLAMA.CPP'S CHUNKED GATED DELTA NET GIVES THE KERNEL'S NEXT
// TOKEN (MEMDOORLLM_GGML_GDN_MMA=1, scripts/ggml-patches/gdn-mma.py), on ggml.
//
// Prompts of 300 to 1,100 tokens, each in a new session, read whole and in
// chunks of 256: the next token's KL divergence to the kernel as it was
// within 0.02 nats, the same top token unless the two were within 0.05 of
// each other; the recurrent states logged. The kernel on its own is ggml's
// TestTheChunkedGatedDeltaNetGivesWhatTheKernelGave.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run ChunkedGatedDeltaNet -v
func TestAPromptThroughTheChunkedGatedDeltaNetGivesTheKernelsNextToken(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	if !b.GDNMMA() {
		t.Skip("no gdn-mma patch in this ggml")
	}
	base := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	run := func(ids []int32, chunk int, on bool) ([]float32, [][]float32) {
		defer ggml.SetGDNMMA(ggml.SetGDNMMA(on))
		s := m.NewSession()
		s.PrefillChunk = chunk
		logits := append([]float32(nil), s.Prefill(b, ids, nil)...)
		var states [][]float32
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok && lc.State != nil {
				states = append(states, b.Floats(lc.State))
			}
		}
		return logits, states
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
			offL, offS := run(ids, chunk, false)
			onL, onS := run(ids, chunk, true)
			po, pn := softmax(offL), softmax(onL)
			kl := 0.0
			for i := range po {
				if po[i] > 0 && pn[i] > 0 {
					kl += po[i] * math.Log(po[i]/pn[i])
				}
			}
			worst, largest := 0.0, 0.0
			for l := range offS {
				for i := range offS[l] {
					largest = math.Max(largest, math.Abs(float64(offS[l][i])))
					worst = math.Max(worst, math.Abs(float64(offS[l][i]-onS[l][i])))
				}
			}
			t.Logf("%d tokens in chunks of %d: KL %.2g nats, top token %d against %d; %d layers' states within %.3g of %.3g",
				n, chunk, kl, top(onL), top(offL), len(offS), worst, largest)
			if worst == 0 {
				t.Errorf("%d tokens in chunks of %d: the same states: the chunked kernel did not run", n, chunk)
			}
			if kl > 0.02 || (top(onL) != top(offL) && po[top(offL)]-po[top(onL)] > 0.05) {
				t.Errorf("%d tokens in chunks of %d: KL %.3g nats, top token %d against %d", n, chunk, kl, top(onL), top(offL))
			}
		}
	}
}
