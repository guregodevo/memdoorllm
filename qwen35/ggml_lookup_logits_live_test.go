//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// The logits a reply with prompt lookup is sampled from are the logits of
// plain decoding along the same tokens, to the rounding of a forward of
// several tokens (a state cut back wrongly would be far off, from the first
// rolled back run on).
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run LookupLogits -v
func TestPromptLookupLogitsAreThoseOfPlainDecodingAlongTheSameTokens(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	seed := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13, 9707, 11, 1879, 30, 279}
	unit := append(append([]int32(nil), seed...), m.NewSession().Generate(b, seed, 40, qwen.SampleParams{Temp: 0})...)
	var prompt []int32
	for i := 0; i < 4; i++ {
		prompt = append(prompt, unit...)
	}
	prompt = append(prompt, unit[:5]...)
	var withLookup [][]float32
	s := m.NewSession()
	s.ForwardAll, s.LookupN, s.LookupK = m.forwardAllT, 3, 8
	s.OnLogits = func(l []float32) { withLookup = append(withLookup, append([]float32(nil), l...)) }
	got := s.Generate(b, prompt, 96, qwen.SampleParams{Temp: 0, Seed: 1})
	var plain [][]float32
	f := m.NewSession()
	f.Force = got
	f.OnLogits = func(l []float32) { plain = append(plain, append([]float32(nil), l...)) }
	f.Generate(b, prompt, len(got), qwen.SampleParams{Temp: 0, Seed: 1})
	// The reference: the same tokens read one by one on the plain forward,
	// with no recorded step and no block.
	var ref [][]float32
	r := m.NewSession()
	r.Prefill(b, prompt, nil)
	for i := 0; i+1 < len(got); i++ {
		ref = append(ref, append([]float32(nil), b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{got[i]}, 1), 1, len(prompt)+i, r.Caches))...))
	}
	against := func(name string, xs [][]float32) {
		worst, bad := 0.0, 0
		for i := 0; i < min(len(xs), len(ref)); i++ {
			d := 0.0
			for j := range xs[i] {
				d = math.Max(d, math.Abs(float64(xs[i][j]-ref[i][j])))
			}
			worst = math.Max(worst, d)
			if d > 3 {
				bad++
			}
		}
		t.Logf("%s against the reference: largest logit difference %.3g, %d positions off by more than 3", name, worst, bad)
	}
	against("with lookup", withLookup)
	against("plain (the session's own loop)", plain)
	argmax := func(v []float32) int {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	n := min(len(withLookup), len(plain))
	var worst, sum float64
	diff := 0
	for i := 0; i < n; i++ {
		d := 0.0
		for j := range withLookup[i] {
			d = math.Max(d, math.Abs(float64(withLookup[i][j]-plain[i][j])))
		}
		worst, sum = math.Max(worst, d), sum+d
		if argmax(withLookup[i]) != argmax(plain[i]) {
			diff++
			t.Logf("position %d: top token %d with lookup, %d plain (logit difference %.3g)", i, argmax(withLookup[i]), argmax(plain[i]), d)
		}
	}
	t.Logf("%d positions (%d proposed, %d kept): largest logit difference %.3g, mean of the largest %.3g, %d top tokens differ", n, s.Drafted, s.Accepted, worst, sum/float64(n), diff)
	if diff > 0 || worst > 4 {
		t.Errorf("the logits with lookup are not plain decoding's: %d top tokens differ, largest difference %.3g", diff, worst)
	}
	if s.Accepted == 0 {
		t.Error("no proposed token was kept")
	}
}
