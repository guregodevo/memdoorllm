//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A PROMPT THROUGH VLLM'S PREFILL CONV GIVES THE NEXT TOKEN, THE TAILS AND THE
// STATES OF THE SEPARATE OPS (MEMDOORLLM_GGML_GDN_PROMPT=1, scripts/ggml-patches/
// gdn-prompt.py), on ggml.
//
// Prompts of 300 to 1,100 tokens, each in a new session, read whole and in
// chunks of 256 (a chunk after the first reads the stored tail): the next
// token's KL divergence to the separate ops and the same top token; the first
// recurrent layer's tail afterwards the same bits (the last 3 inputs of the
// embeddings' projection); the later layers' tails and states logged, their
// inputs moved by the rounding of the layers before. The op on its own is
// ggml's TestThePromptOpIsTheConvSiLUGatesAndScanOfTheSeparateOps.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run PrefillConv -v
func TestAPromptThroughVLLMsPrefillConvGivesTheSeparateOpsNextTokenTailsAndStates(t *testing.T) {
	fused := qwen.FuseProjections
	qwen.FuseProjections = true // the op reads the layer's fused projection
	t.Cleanup(func() { qwen.FuseProjections = fused })
	b, m := ggmlModel(t)
	defer b.Close()
	if !b.GDNPrompts() {
		t.Skip("no gdn-prompt patch in this ggml")
	}
	base := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	type read struct {
		logits        []float32
		tails, states [][]float32
	}
	run := func(ids []int32, chunk int, on bool) read {
		defer ggml.SetGDNPrompt(ggml.SetGDNPrompt(on))
		before := ggml.GDNFused()
		s := m.NewSession()
		s.PrefillChunk = chunk
		r := read{logits: append([]float32(nil), s.Prefill(b, ids, nil)...)}
		if on && ggml.GDNFused() == before {
			t.Fatal("the prompt op was not built")
		}
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok && lc.Conv != nil && lc.State != nil {
				r.tails = append(r.tails, b.Floats(lc.Conv))
				r.states = append(r.states, b.Floats(lc.State))
			}
		}
		return r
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
			ops, on := run(ids, chunk, false), run(ids, chunk, true)
			po, pn := softmax(ops.logits), softmax(on.logits)
			kl := 0.0
			for i := range po {
				if po[i] > 0 && pn[i] > 0 {
					kl += po[i] * math.Log(po[i]/pn[i])
				}
			}
			if len(ops.tails) == 0 || len(ops.tails) != len(on.tails) {
				t.Fatalf("%d tokens in chunks of %d: %d recurrent layers' tails with the op, %d without", n, chunk, len(on.tails), len(ops.tails))
			}
			tailsDiffer, stateWorst, stateLargest := 0, 0.0, 0.0
			for i := range ops.tails[0] {
				if math.Float32bits(ops.tails[0][i]) != math.Float32bits(on.tails[0][i]) {
					tailsDiffer++
				}
			}
			for l := range ops.tails {
				for i := range ops.states[l] {
					stateLargest = math.Max(stateLargest, math.Abs(float64(ops.states[l][i])))
					stateWorst = math.Max(stateWorst, math.Abs(float64(ops.states[l][i]-on.states[l][i])))
				}
			}
			t.Logf("%d tokens in chunks of %d: KL %.2g nats, top token %d against %d; the first of %d layers' tails, %d values differ; states within %.3g of %.3g",
				n, chunk, kl, top(on.logits), top(ops.logits), len(ops.tails), tailsDiffer, stateWorst, stateLargest)
			if kl > 0.02 || (top(on.logits) != top(ops.logits) && po[top(ops.logits)]-po[top(on.logits)] > 0.05) {
				t.Errorf("%d tokens in chunks of %d: KL %.3g nats, top token %d against %d", n, chunk, kl, top(on.logits), top(ops.logits))
			}
			if tailsDiffer > 0 {
				t.Errorf("%d tokens in chunks of %d: %d of the first layer's tail values differ", n, chunk, tailsDiffer)
			}
		}
	}
}
