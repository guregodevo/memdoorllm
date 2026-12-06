package qwen

import (
	"math/rand"
	"testing"
)

// ROWS DRAWN IN PARALLEL ARE THE ROWS DRAWN IN TURN.
//
// Twelve replies at temperature 1.0, each its own seed, one of them
// reading its prompt's last token (late): eight steps of random logits give
// every reply the same tokens with MEMDOORLLM_PARALLEL_SAMPLE=1 as without.
func TestRowsDrawnInParallelAreTheRowsDrawnInTurn(t *testing.T) {
	const rows, vocab, steps = 12, 4096, 8
	run := func(parallel bool) [][]int32 {
		old := ParallelSample
		ParallelSample = parallel
		defer func() { ParallelSample = old }()
		gens := make([]*Gen, rows)
		for j := range gens {
			p := SampleParams{Temp: 1, Seed: uint64(100 + j)}
			gens[j] = &Gen{S: &Session{}, p: p, rng: rand.New(rand.NewSource(int64(p.Seed))), nGen: 1000, late: j == 3}
		}
		src := rand.New(rand.NewSource(7))
		for i := 0; i < steps; i++ {
			all := make([]float32, rows*vocab)
			for k := range all {
				all[k] = float32(src.NormFloat64() * 3)
			}
			takeRows(gens, func(j int) []float32 { return all[j*vocab : (j+1)*vocab] })
		}
		out := make([][]int32, rows)
		for j, g := range gens {
			out[j] = g.gen
		}
		return out
	}
	inTurn, inParallel := run(false), run(true)
	for j := range inTurn {
		if len(inTurn[j]) != steps {
			t.Fatalf("reply %d: %d tokens, want %d", j, len(inTurn[j]), steps)
		}
		for i := range inTurn[j] {
			if inTurn[j][i] != inParallel[j][i] {
				t.Fatalf("reply %d, token %d: %d in turn, %d in parallel", j, i, inTurn[j][i], inParallel[j][i])
			}
		}
	}
}
