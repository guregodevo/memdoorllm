package qwen

import (
	"math/rand"
	"sort"
	"testing"
)

// A ROW'S CANDIDATES DRAW THE TOKEN ITS LOGITS DRAW.
//
// sampleCandidates over a row's K+64 most likely tokens, given in any
// order, draws what sampleToken draws over every logit, at top-k K, with
// and without a repetition penalty over the last 64 tokens: the same random
// source, the same top-k, ties broken by the lower id.
func TestARowsCandidatesDrawTheTokenItsLogitsDraw(t *testing.T) {
	const V, K = 5000, 20
	src := rand.New(rand.NewSource(3))
	for trial := 0; trial < 400; trial++ {
		logits := make([]float32, V)
		for i := range logits {
			logits[i] = float32(src.NormFloat64() * 3)
		}
		if trial%4 == 0 {
			// Ties at the top: the order between them is the lower id.
			for i := 0; i < 8; i++ {
				logits[src.Intn(V)] = 9
			}
		}
		ids := make([]int32, V)
		for i := range ids {
			ids[i] = int32(i)
		}
		sort.Slice(ids, func(a, b int) bool { return logits[ids[a]] > logits[ids[b]] })
		recent := make([]int32, 100)
		for i := range recent {
			recent[i] = ids[src.Intn(60)] // tokens near the top, penalized
		}
		cand := append([]int32(nil), ids[:K+64]...)
		src.Shuffle(len(cand), func(a, b int) { cand[a], cand[b] = cand[b], cand[a] })
		vals := make([]float32, len(cand))
		for i, id := range cand {
			vals[i] = logits[id]
		}
		p := SampleParams{Temp: 0.7 + float32(trial%3)*0.3, TopK: K, TopP: 0.95}
		if trial%2 == 1 {
			p.RepeatPenalty, p.RepeatLastN = 1.1+float32(trial%5)*0.4, 64
		}
		seed := int64(1000 + trial)
		p.Seed = uint64(seed)
		want := sampleToken(append([]float32(nil), logits...), p, rand.New(rand.NewSource(seed)), recent)
		got := sampleCandidates(cand, vals, p, recent)
		if got != want {
			t.Fatalf("trial %d: candidates drew %d, every logit %d", trial, got, want)
		}
	}
}

// A GREEDY ROW'S ONE CANDIDATE IS THE TOKEN ITS LOGITS DRAW.
//
// At a temperature of zero a row asks for its best token alone (plus the
// penalty window when it has one), and sampleCandidates over those draws
// what sampleToken draws over every logit: the best, ties to the lower id.
func TestAGreedyRowsCandidatesDrawTheTokenItsLogitsDraw(t *testing.T) {
	const V = 5000
	src := rand.New(rand.NewSource(5))
	for trial := 0; trial < 200; trial++ {
		logits := make([]float32, V)
		for i := range logits {
			logits[i] = float32(src.NormFloat64() * 3)
		}
		if trial%4 == 0 {
			for i := 0; i < 8; i++ {
				logits[src.Intn(V)] = 9
			}
		}
		ids := make([]int32, V)
		for i := range ids {
			ids[i] = int32(i)
		}
		sort.SliceStable(ids, func(a, b int) bool { return logits[ids[a]] > logits[ids[b]] })
		recent := make([]int32, 100)
		for i := range recent {
			recent[i] = ids[src.Intn(60)]
		}
		p := SampleParams{TopK: 20 * (trial % 2)}
		if trial%3 == 1 {
			p.RepeatPenalty, p.RepeatLastN = 1.3, 64
		}
		k := candidatesFor([]*Gen{{p: p, S: &Session{}}})
		want := 1
		if p.RepeatPenalty > 1 {
			want += p.RepeatLastN
		}
		if k != want {
			t.Fatalf("trial %d: %d candidates asked, want %d", trial, k, want)
		}
		cand := append([]int32(nil), ids[:k]...)
		src.Shuffle(len(cand), func(a, b int) { cand[a], cand[b] = cand[b], cand[a] })
		vals := make([]float32, len(cand))
		for i, id := range cand {
			vals[i] = logits[id]
		}
		wantTok := sampleToken(append([]float32(nil), logits...), p, rand.New(rand.NewSource(1)), recent)
		if got := sampleCandidates(cand, vals, p, recent); got != wantTok {
			t.Fatalf("trial %d: candidates drew %d, every logit %d", trial, got, wantTok)
		}
	}
}

// A REPLY'S DRAWS ARE UNIFORM, AND THE SAME FOR A SEED AND A POSITION: the
// number the GPU sampler computes the same way (drawUniform).
func TestDrawsAreUniformAndFollowTheSeedAndThePosition(t *testing.T) {
	const n = 200000
	var sum float64
	bins := make([]int, 10)
	for i := 0; i < n; i++ {
		u := drawUniform(uint64(i/1000), i%1000)
		if u < 0 || u >= 1 {
			t.Fatalf("draw %d: %v outside [0, 1)", i, u)
		}
		sum += u
		bins[int(u*10)]++
	}
	if m := sum / n; m < 0.497 || m > 0.503 {
		t.Errorf("mean %.4f, want 0.5", m)
	}
	for i, c := range bins {
		if c < n/10*97/100 || c > n/10*103/100 {
			t.Errorf("bin %d holds %d of %d", i, c, n)
		}
	}
	if drawUniform(7, 3) != drawUniform(7, 3) || drawUniform(7, 3) == drawUniform(7, 4) || drawUniform(7, 3) == drawUniform(8, 3) {
		t.Error("a draw is not a function of the seed and the position alone")
	}
}
