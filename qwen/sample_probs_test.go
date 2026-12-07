package qwen

import (
	"math"
	"math/rand"
	"testing"
)

// deviceCandidates is what a step recorded with MEMDOORLLM_GGML_TOPK_PROBS
// reads for one row: its k largest logits, in no order, and their
// probabilities among every token at 1/temperature inv, each rounded to
// f32. (The device's sum is f32 as well: a draw within that rounding of a
// boundary between two tokens takes the other one.)
func deviceCandidates(logits []float32, k int, inv float32) (ids []int32, vals, probs []float32) {
	maxL := float64(logits[argmax(logits)])
	var sum float64
	for _, x := range logits {
		sum += math.Exp((float64(x) - maxL) * float64(inv))
	}
	idx := topProbs(logits, k, nil)
	for i := len(idx) - 1; i >= 0; i-- { // the least likely first: in no order
		id := idx[i]
		ids = append(ids, int32(id))
		vals = append(vals, logits[id])
		probs = append(probs, float32(math.Exp((float64(logits[id])-maxL)*float64(inv))/sum))
	}
	return ids, vals, probs
}

// CANDIDATES AND THEIR PROBABILITIES DRAW THE TOKEN EVERY LOGIT DRAWS.
//
// A reply at a temperature with no top-k drew from a softmax over every
// logit, taken on the host: 40 rows of Inkling 2 Mini's 201,024 logits
// were 12 ms of a 59 ms step (RTX 5090, a host of 7.68 CPUs). The softmax
// is now taken on the device and the row reads 256 candidates with their
// share of it. The draw is the same: the same token from the same random
// source, with a top-p and without, on a peaked distribution and on a
// flat one, where the draw falls past the candidates and the row's logits
// are read (sampleTopP's own draw, from the uniform already taken). The
// random source is left where sampleTopP leaves it.
func TestCandidatesWithTheirProbabilitiesDrawTheTokenEveryLogitDraws(t *testing.T) {
	const V = 6000
	r := rand.New(rand.NewSource(7))
	for _, spread := range []float32{6, 2.5, 0.4} {
		logits := make([]float32, V)
		for i := range logits {
			logits[i] = float32(r.NormFloat64()) * spread
		}
		if spread > 1 {
			logits[17] += 9
		}
		logits[4000] = logits[17] // a tie, at the top where the distribution is peaked
		for _, temp := range []float32{0.6, 1, 1.4} {
			for _, topP := range []float32{0, 0.95, 1} {
				p := SampleParams{Temp: temp, TopP: topP}
				ids, vals, probs := deviceCandidates(logits, 256, 1/temp)
				past := 0
				for seed := int64(0); seed < 400; seed++ {
					a, b := rand.New(rand.NewSource(seed)), rand.New(rand.NewSource(seed))
					want := sampleTopP(logits, p, a)
					got := sampleCandidateProbs(ids, vals, probs, p, b, func() []float32 { past++; return logits })
					if got != want {
						t.Fatalf("spread %g, temperature %g, top-p %g, seed %d: token %d from the candidates, %d from every logit", spread, temp, topP, seed, got, want)
					}
					if a.Float64() != b.Float64() {
						t.Fatalf("spread %g, temperature %g, top-p %g, seed %d: the random source is not where every logit's draw leaves it", spread, temp, topP, seed)
					}
				}
				if spread < 1 && past == 0 {
					t.Errorf("spread %g, temperature %g, top-p %g: no draw fell past 256 candidates of a flat distribution", spread, temp, topP)
				}
				if spread > 5 && temp <= 1 && past > 40 {
					t.Errorf("spread %g, temperature %g, top-p %g: %d of 400 draws fell past the candidates of a peaked distribution", spread, temp, topP, past)
				}
			}
		}
	}
}

// The greedy token among candidates is argmax's: the lower id on a tie.
func TestTheTopCandidateIsTheArgmax(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for round := 0; round < 50; round++ {
		logits := make([]float32, 3000)
		for i := range logits {
			logits[i] = float32(r.Intn(40)) // many ties
		}
		ids, vals, _ := deviceCandidates(logits, 64, 1)
		if got, want := topCandidate(ids, vals), int32(argmax(logits)); got != want {
			t.Fatalf("round %d: the top candidate is %d, argmax %d", round, got, want)
		}
	}
}

// Which replies draw from candidates and their probabilities, and how
// many candidates they need.
func TestWhichRepliesDrawFromCandidatesAndTheirProbabilities(t *testing.T) {
	gen := func(p SampleParams) *Gen { return &Gen{p: p, S: &Session{}} }
	k, invT, some, ok := probsFor([]*Gen{gen(SampleParams{Temp: 0.5}), gen(SampleParams{}), gen(SampleParams{Temp: 1, TopK: 20, RepeatPenalty: 1.1, RepeatLastN: 64})})
	if !ok || !some || k != 84 || invT[0] != 2 || invT[1] != 1 || invT[2] != 1 {
		t.Errorf("a temperature, greedy and a top-k with a penalty: k %d, 1/temperature %v, some %v, ok %v; want 84, [2 1 1], true, true", k, invT, some, ok)
	}
	if _, _, some, ok := probsFor([]*Gen{gen(SampleParams{}), gen(SampleParams{Temp: 1, TopK: 20})}); !ok || some {
		t.Errorf("greedy and a top-k: some %v, ok %v; want no reply that needs the probabilities, and ok", some, ok)
	}
	for name, g := range map[string]*Gen{
		"a penalty with no top-k":     gen(SampleParams{Temp: 1, RepeatPenalty: 1.1, RepeatLastN: 64}),
		"a greedy reply with penalty": gen(SampleParams{RepeatPenalty: 1.1, RepeatLastN: 64}),
		"a logits hook":               {p: SampleParams{Temp: 1}, S: &Session{OnLogits: func([]float32) {}}},
		"a reply's first token":       {p: SampleParams{Temp: 1}, S: &Session{}, late: true},
		"a forced token":              {p: SampleParams{Temp: 1}, S: &Session{Force: []int32{5}}},
	} {
		if _, _, _, ok := probsFor([]*Gen{gen(SampleParams{Temp: 1}), g}); ok {
			t.Errorf("%s: its batch draws from candidates, want every logit", name)
		}
	}
}
