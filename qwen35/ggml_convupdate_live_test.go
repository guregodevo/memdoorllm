//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// BATCHED STEPS WITH THE CONV UPDATE ARE THE STEPS WITHOUT IT, BIT FOR BIT
// (MEMDOORLLM_GGML_CONV_UPDATE=1, scripts/ggml-patches/conv-update.py).
//
// Four conversations of different lengths decode eight tokens through a
// BatchDecoder with moving rows and replay on: a plain step, a recorded one,
// then replays. Once with the conv joined, convolved and cut, once with the
// update op shifting the stacked tails in place; every step's logits and the
// first recurrent layer's tails afterwards must be the same bits. Skipped
// where ggml has no patch.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run ConvUpdate -v
func TestBatchedStepsWithTheConvUpdateAreTheStepsWithoutIt(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	was := engine.MoveRows
	engine.MoveRows = true
	t.Cleanup(func() { engine.MoveRows = was })
	b, m := ggmlModel(t)
	if !b.ConvUpdates() {
		t.Skip("no conv-update patch in this ggml")
	}
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}, {13, 264, 30, 279}}
	const steps = 8
	run := func(on bool) ([][]float32, []float32, []string) {
		defer ggml.SetConvUpdate(ggml.SetConvUpdate(on))
		caches := make([][]qwen.LayerCache, len(prompts))
		offsets := make([]int, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			s.Prefill(b, p, nil)
			caches[j], offsets[j] = s.Caches, len(p)
		}
		d := m.NewBatchDecoder()
		var logits [][]float32
		var kinds []string
		for n := 0; n < steps; n++ {
			ids := make([]int32, len(prompts))
			for j := range ids {
				ids[j] = int32(264 + 17*n + 5*j)
			}
			logits = append(logits, d.Step(b, ids, offsets, caches))
			kinds = append(kinds, d.Last)
			for j := range offsets {
				offsets[j]++
			}
		}
		var tails []float32
		for _, c := range caches[0] {
			if lc, ok := c.(*LinearCache); ok && lc.lent != nil {
				tails = b.Floats(lc.lent.conv)
				break
			}
		}
		d.Settle()
		return logits, tails, kinds
	}
	offL, offT, offK := run(false)
	onL, onT, onK := run(true)
	t.Logf("steps without the update %v, with it %v", offK, onK)
	replayed := 0
	for n := range offL {
		if onK[n] == "replay" {
			replayed++
		}
		if len(offL[n]) != len(onL[n]) {
			t.Fatalf("step %d: %d logits against %d", n, len(onL[n]), len(offL[n]))
		}
		for i := range offL[n] {
			if math.Float32bits(offL[n][i]) != math.Float32bits(onL[n][i]) {
				t.Fatalf("step %d (%s), logit %d: %v with the update, %v without", n, onK[n], i, onL[n][i], offL[n][i])
			}
		}
	}
	if replayed == 0 {
		t.Errorf("no step replayed with the update: %v", onK)
	}
	if len(offT) == 0 || len(offT) != len(onT) {
		t.Fatalf("tails: %d values with the update, %d without", len(onT), len(offT))
	}
	for i := range offT {
		if math.Float32bits(offT[i]) != math.Float32bits(onT[i]) {
			t.Fatalf("the first recurrent layer's tails differ at %d: %v with the update, %v without", i, onT[i], offT[i])
		}
	}
	t.Logf("%d steps, %d replayed: the same logits and tails, bit for bit", steps, replayed)
}
