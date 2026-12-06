//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// BATCHED STEPS WITH THE DELTA NET'S FUSED DECODE OPS ARE THE STEPS WITHOUT
// THEM, BIT FOR BIT (MEMDOORLLM_GGML_GDN_FUSE=1, scripts/ggml-patches/gdn-decode.py).
//
// Four conversations of different lengths decode eight tokens through a
// BatchDecoder with moving rows, the conv update and replay on: a plain
// step, a recorded one, then replays. Once with the gates, the q and k
// norm and the output's norm and gate as separate ops, once with the two
// fused ops; every step's logits and the first recurrent layer's states
// afterwards must be the same bits. Skipped where ggml has no patch.
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run GDNFuse -v
func TestBatchedStepsWithTheFusedDeltaNetDecodeAreTheStepsWithoutIt(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	was, fused := engine.MoveRows, qwen.FuseProjections
	engine.MoveRows, qwen.FuseProjections = true, true // the fused ops read a layer's fused projection
	t.Cleanup(func() { engine.MoveRows, qwen.FuseProjections = was, fused })
	b, m := ggmlModel(t)
	if !b.GDNFuses() || !b.ConvUpdates() {
		t.Skip("no gdn-decode or conv-update patch in this ggml")
	}
	defer ggml.SetConvUpdate(ggml.SetConvUpdate(true))
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}, {13, 264, 30, 279}}
	const steps = 8
	run := func(on bool) ([][]float32, []float32, []string) {
		defer ggml.SetGDNFuse(ggml.SetGDNFuse(on))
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
		var state []float32
		for _, c := range caches[0] {
			if lc, ok := c.(*LinearCache); ok && lc.lent != nil {
				state = b.Floats(lc.lent.state)
				break
			}
		}
		d.Settle()
		return logits, state, kinds
	}
	offL, offS, offK := run(false)
	before := ggml.GDNFused()
	onL, onS, onK := run(true)
	if built := ggml.GDNFused() - before; built == 0 {
		t.Fatal("no fused op was built with MEMDOORLLM_GGML_GDN_FUSE on")
	} else {
		t.Logf("%d fused ops built", built)
	}
	t.Logf("steps with separate ops %v, with the fused ops %v", offK, onK)
	replayed := 0
	for n := range offL {
		if onK[n] == "replay" {
			replayed++
		}
		if len(offL[n]) != len(onL[n]) {
			t.Fatalf("step %d: %d logits against %d", n, len(onL[n]), len(offL[n]))
		}
		differ, worst, largest := 0, float64(0), float64(0)
		for i := range offL[n] {
			largest = math.Max(largest, math.Abs(float64(offL[n][i])))
			if math.Float32bits(offL[n][i]) != math.Float32bits(onL[n][i]) {
				differ++
				worst = math.Max(worst, math.Abs(float64(offL[n][i])-float64(onL[n][i])))
			}
		}
		if differ > 0 {
			t.Errorf("step %d (%s): %d of %d logits differ, by at most %g (the largest logit %g)", n, onK[n], differ, len(offL[n]), worst, largest)
		}
	}
	if replayed == 0 {
		t.Errorf("no step replayed with the fused ops: %v", onK)
	}
	if len(offS) == 0 || len(offS) != len(onS) {
		t.Fatalf("states: %d values with the fused ops, %d without", len(onS), len(offS))
	}
	differ, worst := 0, float64(0)
	for i := range offS {
		if math.Float32bits(offS[i]) != math.Float32bits(onS[i]) {
			differ++
			worst = math.Max(worst, math.Abs(float64(offS[i])-float64(onS[i])))
		}
	}
	if differ > 0 {
		t.Errorf("the first recurrent layer's states: %d of %d values differ, by at most %g", differ, len(offS), worst)
	}
	t.Logf("%d steps, %d replayed: the logits and states compared bit for bit", steps, replayed)
}

// THE SAME WITH ROWS HELD (MEMDOORLLM_HOLD_BY_GATE=1, as fixed rows step): row 1
// is held every third step and row 3 from the seventh. The fused prep op
// takes the rows on and held and gives a held row a decay of 1 and a write
// of 0. Every step's logits and the first recurrent layer's states are the
// separate ops' bits, the held rows' among them.
func TestBatchedStepsWithARowHeldAndTheFusedDeltaNetDecodeAreTheStepsWithoutIt(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	was, fused := engine.HoldByGate, qwen.FuseProjections
	engine.HoldByGate, qwen.FuseProjections = true, true // a held row by its gates; the fused ops read a layer's fused projection
	t.Cleanup(func() { engine.HoldByGate, qwen.FuseProjections = was, fused })
	b, m := ggmlModel(t)
	if !b.GDNFuses() || !b.ConvUpdates() {
		t.Skip("no gdn-decode or conv-update patch in this ggml")
	}
	defer ggml.SetConvUpdate(ggml.SetConvUpdate(true))
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}, {13, 264, 30, 279}}
	const steps = 8
	run := func(on bool) ([][]float32, []float32, []string) {
		defer ggml.SetGDNFuse(ggml.SetGDNFuse(on))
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
			on := []bool{true, n%3 != 1, true, n < 6} // row 1 held every third step, row 3 from the seventh
			logits = append(logits, d.StepOn(b, ids, offsets, caches, on))
			kinds = append(kinds, d.Last)
			for j := range offsets {
				if on[j] {
					offsets[j]++
				}
			}
		}
		var state []float32
		for _, c := range caches[0] {
			if lc, ok := c.(*LinearCache); ok && lc.lent != nil {
				state = b.Floats(lc.lent.state)
				break
			}
		}
		d.Settle()
		return logits, state, kinds
	}
	offL, offS, offK := run(false)
	before := ggml.GDNFused()
	onL, onS, onK := run(true)
	if built := ggml.GDNFused() - before; built == 0 {
		t.Fatal("no fused op was built with MEMDOORLLM_GGML_GDN_FUSE on")
	} else {
		t.Logf("%d fused ops built", built)
	}
	t.Logf("steps with separate ops %v, with the fused ops %v", offK, onK)
	replayed := 0
	for n := range offL {
		if onK[n] == "replay" {
			replayed++
		}
		if len(offL[n]) != len(onL[n]) {
			t.Fatalf("step %d: %d logits against %d", n, len(onL[n]), len(offL[n]))
		}
		differ, worst, largest := 0, float64(0), float64(0)
		for i := range offL[n] {
			largest = math.Max(largest, math.Abs(float64(offL[n][i])))
			if math.Float32bits(offL[n][i]) != math.Float32bits(onL[n][i]) {
				differ++
				worst = math.Max(worst, math.Abs(float64(offL[n][i])-float64(onL[n][i])))
			}
		}
		if differ > 0 {
			t.Errorf("step %d (%s): %d of %d logits differ, by at most %g (the largest logit %g)", n, onK[n], differ, len(offL[n]), worst, largest)
		}
	}
	if replayed == 0 {
		t.Errorf("no step replayed with the fused ops: %v", onK)
	}
	if len(offS) == 0 || len(offS) != len(onS) {
		t.Fatalf("states: %d values with the fused ops, %d without", len(onS), len(offS))
	}
	differ, worst := 0, float64(0)
	for i := range offS {
		if math.Float32bits(offS[i]) != math.Float32bits(onS[i]) {
			differ++
			worst = math.Max(worst, math.Abs(float64(offS[i])-float64(onS[i])))
		}
	}
	if differ > 0 {
		t.Errorf("the first recurrent layer's states: %d of %d values differ, by at most %g", differ, len(offS), worst)
	}
	t.Logf("%d steps, %d replayed: the logits and states compared bit for bit", steps, replayed)
}
