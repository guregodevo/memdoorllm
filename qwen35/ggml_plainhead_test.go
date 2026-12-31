//go:build ggml

package qwen35

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// AN UNQUANTIZED EMBEDDING TABLE USED AS THE HEAD GIVES x @ Wᵀ, READ IN PLACE.
//
// A checkpoint as its publisher stores it (bf16) ties the head to a table
// that is not quantized. The head is the product of the hidden states with
// the table's rows, for one row of states (a decode step), a few (several
// conversations in a step) and a prompt's, in each type a checkpoint keeps.
func TestAPlainTableAsTheHeadIsItsRowsProducts(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	const vocab, hidden = 300, 64
	w := make([]float32, vocab*hidden)
	for i := range w {
		w[i] = float32(math.Sin(float64(i)*0.37)) * 0.5
	}
	for _, dt := range []engine.DType{engine.BF16, engine.F16, engine.F32} {
		table := b.Cast(b.FromFloats(w, vocab, hidden), dt)
		stored := b.Floats(b.Cast(table, engine.F32)) // the values the type keeps
		e := &qwen.QuantEmbedding{Weight: table}
		for _, rows := range []int{1, 4, 40} {
			x := make([]float32, rows*hidden)
			for i := range x {
				x[i] = float32(math.Cos(float64(i)*0.11 + float64(rows)))
			}
			got := b.Floats(e.AsLinear(b, b.FromFloats(x, 1, rows, hidden)))
			if len(got) != rows*vocab {
				t.Fatalf("type %v, %d rows: %d logits, want %d", dt, rows, len(got), rows*vocab)
			}
			worst := 0.0
			for r := 0; r < rows; r++ {
				for v := 0; v < vocab; v++ {
					want := 0.0
					for h := 0; h < hidden; h++ {
						want += float64(x[r*hidden+h]) * float64(stored[v*hidden+h])
					}
					worst = math.Max(worst, math.Abs(float64(got[r*vocab+v])-want))
				}
			}
			t.Logf("type %v, %d rows: the furthest logit %.3g from its row's product", dt, rows, worst)
			// f32 sums of 64 terms of size 0.5; cuBLAS in TF32 for several rows on a GPU (AGENTS.md).
			if worst > 2e-2 {
				t.Errorf("type %v, %d rows: %.3g from the rows' products", dt, rows, worst)
			}
		}
	}
}
