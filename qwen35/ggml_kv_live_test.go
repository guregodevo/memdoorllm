//go:build ggml

package qwen35

import (
	"math"
	"testing"
)

// THE NEXT TOKEN OVER Q8_0 CACHES IS THE NEXT TOKEN OVER F16 ONES, on ggml.
//
// Three prompts decode 32 tokens greedily with MEMDOORLLM_KV unset (f16
// caches), then again with MEMDOORLLM_KV=q8_0 fed the f16 reply's tokens, and
// then on their own. Fed the same tokens, the next-token distributions are
// within a mean KL of 0.01 nats a token and pick the same top token at all
// steps but one. The greedy replies on their own are counted, not held: a
// near tie parts them, as it parts two kernels (with MEMDOORLLM_GGML_FLASH=1
// two of the three part by token 7).
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run Q8 -v
func TestTheNextTokenOverQ8CachesIsTheNextTokenOverF16OnesOnGGML(t *testing.T) {
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	const steps = 32
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	decode := func(kv string, force [][]int32) ([][]int32, [][][]float32) {
		t.Setenv("MEMDOORLLM_KV", kv)
		b, m := ggmlModel(t)
		defer b.Close()
		toks := make([][]int32, len(prompts))
		logits := make([][][]float32, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			l := s.Prefill(b, p, nil)
			off := len(p)
			for n := 0; n < steps; n++ {
				logits[j] = append(logits[j], l)
				tok := argmax(l)
				if force != nil {
					tok = force[j][n]
				}
				toks[j] = append(toks[j], tok)
				l = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
				off++
			}
		}
		return toks, logits
	}
	f16, f16Logits := decode("", nil)
	_, forced := decode("q8_0", f16)
	q8, _ := decode("q8_0", nil)
	for j := range prompts {
		worst, largest, kl, agree := 0.0, 0.0, 0.0, 0
		for n := range forced[j] {
			a, b := f16Logits[j][n], forced[j][n]
			for i := range a {
				worst = math.Max(worst, math.Abs(float64(b[i]-a[i])))
				largest = math.Max(largest, math.Abs(float64(a[i])))
			}
			kl += klDiv(a, b)
			if argmax(a) == argmax(b) {
				agree++
			}
		}
		kl /= float64(steps)
		same := 0
		for same < steps && q8[j][same] == f16[j][same] {
			same++
		}
		t.Logf("prompt %d: mean KL(f16 || q8_0) %.2e nats a token; top token the same at %d of %d steps; logits off by %.3f at most (largest %.1f); %d of %d greedy tokens the same",
			j, kl, agree, steps, worst, largest, same, steps)
		if kl > 1e-2 || math.IsNaN(kl) {
			t.Errorf("prompt %d: mean KL %.3g nats a token over q8_0 caches, more than 0.01", j, kl)
		}
		if agree < steps-1 {
			t.Errorf("prompt %d: the top token over q8_0 caches is another at %d of %d steps", j, steps-agree, steps)
		}
	}
}

// klDiv is KL(softmax(p) || softmax(q)) in nats.
func klDiv(p, q []float32) float64 {
	lse := func(v []float32) float64 {
		m := math.Inf(-1)
		for _, x := range v {
			m = math.Max(m, float64(x))
		}
		s := 0.0
		for _, x := range v {
			s += math.Exp(float64(x) - m)
		}
		return m + math.Log(s)
	}
	lp, lq := lse(p), lse(q)
	kl := 0.0
	for i := range p {
		a := float64(p[i]) - lp
		kl += math.Exp(a) * (a - (float64(q[i]) - lq))
	}
	return kl
}
