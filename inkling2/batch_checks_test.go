package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// batchCase is one conversation of the batch tests: a prompt, and how many
// tokens it generates.
type batchCase struct {
	prompt []int32
	gen    int
}

// batchCases are three conversations at different positions: one inside
// the sliding window of 8 the whole time, one past it from the first step,
// and one of another prompt that passes it while it decodes. Every token
// of the tiny model goes through its loop of three passes, the last two
// reading the messages of the pass before.
func batchCases(ids []int32) []batchCase {
	return []batchCase{
		{prompt: ids[:3], gen: 4},
		{prompt: ids[:12], gen: 7},
		{prompt: append([]int32{9, 40, 3}, ids[10:15]...), gen: 10},
	}
}

func argmax(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}

// nearTie is the share of the largest logit by which the two tokens may
// differ and still be the same greedy choice up to rounding. The tiny
// fixture's random weights leave ties close, and the 4-bit matmuls quantize
// their input to 8 bits, so a difference of 1e-7 in one row can grow to
// about 1% of the logits in a step (AGENTS.md, Inkling 2), and more over
// the steps after. Measured (ggml b13070's CPU): partings at 0.06%, 1.2%,
// 2.3% and 4.4% of the largest logit (macOS arm64, Linux x86-64 on Intel
// and AMD Zen 3); a read of the pool one slot off, 50% to 100%.
const nearTie = 0.05

// checkBatchSteps: B conversations read their prompts one at a time, then
// decode greedily together in batched steps, each step's logits compared
// with the same conversation's step taken alone on caches of its own.
// tol is of the largest logit. Every step is computed as usual.
func checkBatchSteps(t *testing.T, b engine.Backend, m *Model, ids []int32, steps int, tol float64) {
	checkBatchStepsRan(t, b, m, ids, steps, tol, func(int) string { return "plain" })
}

// checkBatchStepsRan is checkBatchSteps with step i to run as ran(i)
// (BatchDecoder.Last).
func checkBatchStepsRan(t *testing.T, b engine.Backend, m *Model, ids []int32, steps int, tol float64, ran func(step int) string) {
	t.Helper()
	cases := batchCases(ids)
	vocab := m.Cfg.UnpaddedVocab
	B := len(cases)
	alone, batch := make([][]qwen.LayerCache, B), make([][]qwen.LayerCache, B)
	toks, offsets := make([]int32, B), make([]int, B)
	for j, bc := range cases {
		n := len(bc.prompt) - 1
		for _, cs := range []*[]qwen.LayerCache{&alone[j], &batch[j]} {
			*cs = m.newCaches()
			b.Floats(m.logits(m.hidden(b.FromInt32(bc.prompt[:n], n), n, 0, *cs, nil)))
		}
		toks[j], offsets[j] = bc.prompt[n], n
	}
	d := m.NewBatchDecoder()
	worst := 0.0
	parted := make([]bool, B)
	for step := 0; step < steps; step++ {
		got := d.Step(b, toks, offsets, batch)
		if len(got) != B*vocab {
			t.Fatalf("step %d: %d logits, want %d rows of %d", step, len(got), B, vocab)
		}
		if want := ran(step); d.Last != want {
			t.Errorf("step %d ran %q, want %s", step, d.Last, want)
		}
		for j := range cases {
			want := b.Floats(m.forwardCachedT(b, b.FromInt32(toks[j:j+1], 1), 1, offsets[j], alone[j]))
			row := got[j*vocab : (j+1)*vocab]
			diff, scale := maxDiff(row, want)
			switch {
			case parted[j]:
			case math.IsNaN(diff) || diff > nearTie*scale:
				t.Errorf("step %d, conversation %d at %d: off by %.3g from its step alone (largest value %.3g)", step, j, offsets[j], diff, scale)
			case diff > tol*scale:
				// Rounding: ggml b13070 sums a shorter row's pooled
				// attention in another order (1e-8 apart), and the 4-bit
				// matmuls' 8-bit inputs grow that to about 1% of the
				// logits. The conversation's caches then part from its
				// caches alone, and each step after adds to the gap: it
				// is compared no further (partsAtANearTie for replies).
				parted[j] = true
				t.Logf("step %d, conversation %d at %d: parts from its step alone by rounding, %.3g of the largest logit", step, j, offsets[j], diff/scale)
			default:
				worst = math.Max(worst, diff/scale)
			}
			toks[j] = argmax(want)
			offsets[j]++
			for v, c := range batch[j] {
				if c.Len() != offsets[j] || alone[j][v].Len() != offsets[j] {
					t.Fatalf("step %d, conversation %d: visit %d holds %d tokens batched and %d alone, want %d", step, j, v, c.Len(), alone[j][v].Len(), offsets[j])
				}
			}
		}
	}
	t.Logf("%d steps of %d conversations: the largest difference from a step alone is %.3g of the largest logit", steps, B, worst)
}

// checkBatchGreedy: B sessions begin their replies one at a time and decode
// together through qwen.StepBatch until each has its tokens (the batch
// shrinks as replies end); each reply is the one its session generates
// alone. Then the caches go back to a mark as a session's do after steps
// of its own: the marks they can return to are the same, and a next turn
// that shares only part of the reply gives the logits of a fresh session.
func checkBatchGreedy(t *testing.T, b engine.Backend, m *Model, ids []int32, tol float64) {
	t.Helper()
	cases := batchCases(ids)
	d := m.NewBatchDecoder()
	sessions := make([]*qwen.Session, len(cases))
	gens := make([]*qwen.Gen, len(cases))
	for j, bc := range cases {
		sessions[j] = m.NewBatchSession()
		if gens[j] = sessions[j].Begin(b, bc.prompt, bc.gen, qwen.SampleParams{}); gens[j] == nil {
			t.Fatalf("conversation %d did not begin", j)
		}
	}
	for steps := 0; ; steps++ {
		live := 0
		for _, g := range gens {
			if !g.Done() {
				live++
			}
		}
		if live == 0 {
			break
		}
		if steps > 20 {
			t.Fatal("the replies do not end")
		}
		qwen.StepBatch(b, d, gens)
	}
	for j, bc := range cases {
		got := gens[j].Finish()
		single := m.NewBatchSession()
		want := single.Generate(b, bc.prompt, bc.gen, qwen.SampleParams{})
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("conversation %d: batched %v, alone %v", j, got, want)
		}
		s := sessions[j]
		held := len(bc.prompt) + len(got) - 1 // the last token sampled is never read
		for v, c := range s.Caches {
			if c.Len() != held {
				t.Fatalf("conversation %d: visit %d holds %d tokens, want %d", j, v, c.Len(), held)
			}
			for n := 0; n <= held; n++ {
				if c.CanTruncate(n) != single.Caches[v].CanTruncate(n) {
					t.Errorf("conversation %d, visit %d: back to %d is %v batched, %v alone", j, v, n, c.CanTruncate(n), single.Caches[v].CanTruncate(n))
				}
			}
		}
		if marks := s.Marks(); fmt.Sprint(marks) != fmt.Sprint(single.Marks()) {
			t.Errorf("conversation %d: marks %v batched, %v alone", j, marks, single.Marks())
		}
		// A next turn that keeps two tokens of the reply goes back to the
		// prompt's mark and reads on from there.
		more := append(append(append([]int32{}, bc.prompt...), got[:2]...), 7, 9)
		next := s.Prefill(b, more, nil)
		fresh := m.NewBatchSession().Prefill(b, more, nil)
		_, scale := maxDiff(fresh, fresh)
		if diff, _ := maxDiff(next, fresh); diff > tol*scale || math.IsNaN(diff) {
			t.Errorf("conversation %d: the next turn's logits are off by %.3g from a fresh session (largest value %.3g)", j, diff, scale)
		}
		if n := s.Caches[0].Len(); n != len(more) {
			t.Errorf("conversation %d: the caches hold %d tokens after the next turn, want %d", j, n, len(more))
		}
	}
}
