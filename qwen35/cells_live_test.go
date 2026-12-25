//go:build ggml

package qwen35

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// ONE STORE OF CELLS STAYS WITHIN THE FLOOR, on a published checkpoint.
//
// Pairs of conversations, under the indexers' budget, across it and past
// it, are decoded from pools and from the store (SetCells), fed the same
// tokens. The floor is what a change known to be harmless does: the prompts
// read in chunks of 384 tokens where the reference's are 512. The store's
// mean next-token KL from the reference is held to twice it, and to 1e-3
// where the floor is less: a short prompt is one chunk either way.
//
//	MEMDOORLLM_QWEN4_MODEL=DIR MEMDOORLLM_QWEN4_TEXT=FILE go test -tags ggml ./qwen35 -run LiveOneStoreOfCells -v
func TestLiveOneStoreOfCellsStaysWithinTheFloor(t *testing.T) {
	dir, file := os.Getenv("MEMDOORLLM_QWEN4_MODEL"), os.Getenv("MEMDOORLLM_QWEN4_TEXT")
	if dir == "" || file == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL and MEMDOORLLM_QWEN4_TEXT not set")
	}
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	ggml.SetFastPath("MEMDOORLLM_GGML_SPARSE_DECODE", true, 0)
	defer ggml.SetFastPath("MEMDOORLLM_GGML_SPARSE_DECODE", false, 0)
	was := engine.MoveRows
	engine.MoveRows = true
	defer func() { engine.MoveRows = was }()
	text, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(string(text))
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	defer b.Close()
	m, err := loadQwen4(b, st, dir)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	if !m.SetPooledKeys(b, true) {
		t.Fatal("the backend cannot keep the blocks' keys")
	}
	const steps = 100
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	arm := func(prompts [][]int32, chunk int, forced [][]int32) (logits [][][]float32, picks [][]int32) {
		B := len(prompts)
		ss, caches, offsets := make([]*qwen.Session, B), make([][]qwen.LayerCache, B), make([]int, B)
		logits, picks = make([][][]float32, B), make([][]int32, B)
		for j, p := range prompts {
			ss[j] = m.NewSession()
			for k := chunk; k < len(p); k += chunk {
				ss[j].Prefill(b, p[:k], nil)
			}
			picks[j] = []int32{argmax(ss[j].Prefill(b, p, nil))}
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
				logits[j] = append(logits[j], row)
				picks[j] = append(picks[j], argmax(row))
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
				kl, worst, n = kl+k, math.Max(worst, k), n+1
				if argmax(want[j][i]) != argmax(got[j][i]) {
					other++
				}
			}
		}
		return kl / float64(n), worst, other
	}
	type set struct {
		name        string
		prompts     [][]int32
		ref         [][][]float32
		toks        [][]int32
		floor, wide float64
	}
	sets := []*set{
		{name: "under the budget, 40 and 700 tokens", prompts: [][]int32{ids[:40], ids[2000:2700]}},
		{name: "across it, 2,000 and 1,500", prompts: [][]int32{ids[100:2100], ids[4000:5500]}},
		{name: "past it, 5,000 and 6,000", prompts: [][]int32{ids[:5000], ids[7000:13000]}},
	}
	for _, s := range sets {
		s.ref, s.toks = arm(s.prompts, 512, nil)
		l, _ := arm(s.prompts, 384, s.toks)
		var other int
		s.floor, s.wide, other = compare(s.ref, l)
		t.Logf("%s: pools, chunks of 384: mean KL %.6f nats, at most %.5f, another top token at %d of %d", s.name, s.floor, s.wide, other, 2*steps)
	}
	if !m.SetCells(b, 16384) {
		t.Fatal("the model takes no store of cells")
	}
	for _, s := range sets {
		l, _ := arm(s.prompts, 512, s.toks)
		kl, worst, other := compare(s.ref, l)
		t.Logf("%s: one store of cells: mean KL %.6f nats, at most %.5f, another top token at %d of %d", s.name, kl, worst, other, 2*steps)
		if kl > math.Max(2*s.floor, 1e-3) {
			t.Errorf("%s: the store's mean KL is %.6f nats, the floor %.6f", s.name, kl, s.floor)
		}
	}
	if used, _ := m.cells.table.Blocks(); used != 0 {
		t.Errorf("%d blocks still held with every conversation gone", used)
	}
}
