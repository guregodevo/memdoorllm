//go:build ggml

package qwen35

import (
	"math"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// ANY MODEL ANSWERS FROM THE STORE OF CELLS AS IT DOES FROM POOLS, on a
// published checkpoint: conversations of different lengths, one of them past
// a sliding window of 512 and all of them across a bucket of 256 tokens, are
// decoded together from pools and from the store, fed the same tokens. The
// floor is what a change known to be harmless does, the prompts read in
// chunks of 192 tokens where the reference's are 256; the store's mean
// next-token KL from the reference is held to twice it, and to 1e-3 where the
// floor is less.
//
//	MEMDOORLLM_BATCH_MODEL=Qwen3-0.6B-4bit MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run LiveAnyModelInCells -v
func TestLiveAnyModelInCellsAnswersAsFromPools(t *testing.T) {
	was := engine.MoveRows
	engine.MoveRows = true
	defer func() { engine.MoveRows = was }()
	b, m := ggmlModel(t)
	const steps = 80
	prompts := make([][]int32, 3)
	for j, n := range []int{40, 230, 1100} {
		for i := range n {
			prompts[j] = append(prompts[j], int32(100+(i*131+j*17+i*i%97)%4000))
		}
	}
	B := len(prompts)
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	arm := func(chunk int, forced [][]int32) (logits [][][]float32, picks [][]int32) {
		ss, caches, offsets := make([]*qwen.Session, B), make([][]qwen.LayerCache, B), make([]int, B)
		logits, picks = make([][][]float32, B), make([][]int32, B)
		for j, p := range prompts {
			ss[j] = m.NewSession()
			for k := chunk; k < len(p); k += chunk {
				ss[j].Prefill(b, p[:k], nil)
			}
			first := slices.Clone(ss[j].Prefill(b, p, nil))
			logits[j], picks[j] = append(logits[j], first), []int32{argmax(first)}
			caches[j], offsets[j] = ss[j].Caches, len(p)
			for _, c := range caches[j] {
				b.Pin(c.Tensors()...)
			}
		}
		d := m.NewBatchDecoder()
		for n := range steps {
			tk := make([]int32, B)
			for j := range prompts {
				tk[j] = picks[j][n]
				if forced != nil {
					tk[j] = forced[j][n]
				}
			}
			got := d.Step(b, tk, slices.Clone(offsets), caches)
			V := len(got) / B
			for j := range prompts {
				row := slices.Clone(got[j*V : (j+1)*V])
				logits[j], picks[j] = append(logits[j], row), append(picks[j], argmax(row))
				offsets[j]++
			}
		}
		d.Settle()
		d.Drop()
		for _, s := range ss {
			s.Reset(b)
		}
		b.Sweep()
		return logits, picks
	}
	compare := func(want, got [][][]float32) (kl, worst float64, other int) {
		n := 0
		for j := range want {
			for i := range want[j] {
				k := nextKL(want[j][i], got[j][i])
				if math.IsNaN(k) {
					t.Fatalf("conversation %d, step %d: NaN", j, i)
				}
				kl, worst, n = kl+k, math.Max(worst, k), n+1
				if argmax(want[j][i]) != argmax(got[j][i]) {
					other++
				}
			}
		}
		return kl / float64(n), worst, other
	}
	ref, toks := arm(256, nil)
	l, _ := arm(192, toks)
	floor, worst, other := compare(ref, l)
	t.Logf("pools, chunks of 192: mean KL %.6f nats, at most %.5f, another top token at %d of %d", floor, worst, other, B*(steps+1))
	if !m.SetCells(b, 16*engine.CellBlock) {
		t.Fatal("the model takes no store of cells")
	}
	l, _ = arm(256, toks)
	kl, worst, other := compare(ref, l)
	t.Logf("the store of cells: mean KL %.6f nats, at most %.5f, another top token at %d of %d", kl, worst, other, B*(steps+1))
	if kl > math.Max(2*floor, 1e-3) {
		t.Errorf("the store's mean KL is %.6f nats, the floor %.6f", kl, floor)
	}
	if used, _ := m.cells.table.Blocks(); used != 0 {
		t.Errorf("%d blocks still held with every conversation gone", used)
	}
}
