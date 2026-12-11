package qwen

import (
	"math"
	"math/rand"
	"testing"
)

// A row's draw from 256 candidates, in no order, that hold every share
// (the walk alone, no row of logits read): a reply's rows, the first few
// candidates most of the softmax.
func BenchmarkSampleCandidateProbs(b *testing.B) {
	const k = 256
	r := rand.New(rand.NewSource(3))
	ids, vals, probs := make([]int32, k), make([]float32, k), make([]float32, k)
	var sum float64
	for i := range k {
		ids[i], vals[i] = int32(i*7), float32(r.NormFloat64()*3)
		sum += math.Exp(float64(vals[i]))
	}
	for i := range k {
		probs[i] = float32(math.Exp(float64(vals[i])) / sum)
	}
	p := SampleParams{Temp: 1}
	rng := rand.New(rand.NewSource(1))
	for b.Loop() {
		sampleCandidateProbs(ids, vals, probs, p, rng, func() []float32 { b.Fatal("past the candidates"); return nil })
	}
}
