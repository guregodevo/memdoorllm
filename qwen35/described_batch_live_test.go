//go:build ggml

package qwen35

import (
	"math"
	"strconv"
	"testing"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A BATCHED STEP OF A MODEL WITH NO FAMILY IS EACH CONVERSATION'S OWN STEP,
// within the model's own floor (AGENTS.md rules 4, 9, 16).
//
// Some 4-bit checkpoints round their matmuls differently at another number
// of rows: Qwen3-0.6B's cached step differs from a full forward of the same
// tokens by 1.10 in the qwen family's own code. A fixed tolerance then fails
// on rounding, so the floor is measured first: each conversation's cached
// step against the full forward. Three conversations decode three steps
// batched; each batched row must stay within twice the largest floor of
// that step.
//
// With MEMDOORLLM_BATCH_PROMPT_LEN=n the prompts are n-37, n and n+41
// tokens: past a sliding window (Gemma 3's 512) the full forward reads it
// with a mask, a cached step alone with its own, and a batched step with
// the pool's.
//
//	MEMDOORLLM_BATCH_MODEL=Mistral-7B-Instruct-v0.3-4bit MEMDOORLLM_GGML_DEVICE=cpu MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run NoFamily -v
//	MEMDOORLLM_BATCH_MODEL=gemma-3-1b-it-4bit MEMDOORLLM_BATCH_NORM_PLUS=1 MEMDOORLLM_BATCH_EMBED_SCALE=34 MEMDOORLLM_BATCH_PROMPT_LEN=600 ...
func TestABatchedStepOfAModelWithNoFamilyIsWithinItsFloorOnGGML(t *testing.T) {
	b, m := ggmlModel(t)
	if m.Cfg.ModelType == "qwen3_5" {
		t.Skip("Qwen3.5 has its own batch tests")
	}
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_BATCH_PROMPT_LEN")); err == nil && n > 40 {
		for j, l := range []int{n - 37, n, n + 41} {
			p := make([]int32, l)
			for i := range p {
				p[i] = int32(100 + (i*131+j*17)%4000)
			}
			prompts[j] = p
		}
	}
	steps := [][]int32{{264, 30, 279}, {1879, 11, 315}, {13, 279, 30}}
	maxDiff := func(a, c []float32) float64 {
		d := 0.0
		for i := range a {
			d = math.Max(d, math.Abs(float64(a[i]-c[i])))
		}
		return d
	}
	var own, batch [][]qwen.LayerCache
	offs := make([]int, len(prompts))
	for j, p := range prompts {
		for _, cs := range []*[][]qwen.LayerCache{&own, &batch} {
			s := m.NewSession()
			s.Prefill(b, p, nil)
			*cs = append(*cs, s.Caches)
			for _, c := range s.Caches {
				b.Pin(c.Tensors()...)
			}
		}
		offs[j] = len(p)
	}
	seen := make([][]int32, len(prompts))
	for j := range prompts {
		seen[j] = append([]int32{}, prompts[j]...)
	}
	batchOffs := append([]int{}, offs...)
	for n, ids := range steps {
		got := b.Floats(m.ForwardBatch(b, ids, batchOffs, batch))
		V := len(got) / len(ids)
		floors, diffs := make([]float64, len(ids)), make([]float64, len(ids))
		worst := 0.0
		for j := range prompts {
			want := b.Floats(m.forwardCachedT(b, b.FromInt32(ids[j:j+1], 1), 1, offs[j], own[j]))
			for _, c := range own[j] {
				b.Pin(c.Tensors()...)
			}
			seen[j] = append(seen[j], ids[j])
			full := b.Floats(m.forwardAllT(b, b.FromInt32(seen[j], len(seen[j])), len(seen[j]), 0, m.newCaches()))
			floors[j] = maxDiff(want, full[(len(seen[j])-1)*V:])
			diffs[j] = maxDiff(got[j*V:(j+1)*V], want)
			worst = math.Max(worst, floors[j])
			offs[j]++
			batchOffs[j]++
		}
		for j := range prompts {
			t.Logf("step %d, conversation %d: batched vs alone %.4f, the floor (alone vs a full forward) %.4f", n, j, diffs[j], floors[j])
			if math.IsNaN(diffs[j]) || math.IsNaN(floors[j]) {
				// A NaN compares false: it passed as within any floor.
				t.Errorf("step %d, conversation %d: NaN logits", n, j)
			} else if diffs[j] > 2*worst+1e-3 {
				t.Errorf("step %d, conversation %d: batched vs alone %.4f, past twice the floor %.4f", n, j, diffs[j], worst)
			}
		}
	}
}
