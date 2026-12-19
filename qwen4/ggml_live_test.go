//go:build ggml

package qwen4

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// A PUBLISHED CHECKPOINT ON GGML FOLLOWS THE REFERENCE, LAYER BY LAYER.
//
// The tiny model's random weights say little about how far ggml's rounding
// moves a trained model, and nothing about what only a published config
// reaches (tables of 10 million rows, bf16 weights, 256 experts). This
// reads one prompt on the checkpoint in MEMDOORLLM_QWEN4_MODEL and compares
// the streams after each layer and the logits with what the reference
// computed on the same checkpoint (testdata/ref_dump.py, its output in
// MEMDOORLLM_QWEN4_EXPECTED). It logs each layer's distance; it fails when
// the next token it picks differs from the reference's at more than one
// position in ten, or the logits' mean KL from the reference passes 0.05
// nats and the KL of the same prompt read in chunks, which it logs.
//
//	MEMDOORLLM_QWEN4_MODEL=DIR MEMDOORLLM_QWEN4_EXPECTED=FILE go test -tags ggml ./qwen4 -run Live -v
func TestLiveMatchesTheReference(t *testing.T) {
	dir, exp := os.Getenv("MEMDOORLLM_QWEN4_MODEL"), os.Getenv("MEMDOORLLM_QWEN4_EXPECTED")
	if dir == "" || exp == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL and MEMDOORLLM_QWEN4_EXPECTED not set")
	}
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	want, err := safetensors.Open(exp)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	t.Cleanup(b.Close)
	m, err := LoadModel(b, st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S, vocab := len(ids), cfg.Base.Vocab

	// rel is the root mean square of got-want over want's.
	rel := func(got, want []float32) float64 {
		var d, s float64
		for i := range want {
			e := float64(got[i] - want[i])
			d += e * e
			s += float64(want[i]) * float64(want[i])
		}
		return math.Sqrt(d / s)
	}
	caches := m.newCaches()
	h := m.streams(b, b.FromInt32(ids, S), S, 0, caches, func(i int, h engine.Tensor) {
		name := "embed"
		if i >= 0 {
			name = fmt.Sprintf("layer.%02d", i)
		}
		w := wantFloats(t, want, name)
		g := b.Floats(h)
		if len(g) != len(w) {
			t.Fatalf("%s: %d values, the reference has %d", name, len(g), len(w))
		}
		t.Logf("%s: off by %.4f of the reference's values (rms)", name, rel(g, w))
	})
	mixed, _ := m.Mixer.Forward(b, h)
	logits := b.Floats(m.head(b, mixed))
	ref := wantFloats(t, want, "logits")
	if len(logits) != len(ref) {
		t.Fatalf("logits: %d values, the reference has %d", len(logits), len(ref))
	}
	logp := func(row []float32) []float64 {
		mx := float64(row[0])
		for _, v := range row {
			mx = math.Max(mx, float64(v))
		}
		var z float64
		for _, v := range row {
			z += math.Exp(float64(v) - mx)
		}
		out := make([]float64, len(row))
		for i, v := range row {
			out[i] = float64(v) - mx - math.Log(z)
		}
		return out
	}
	argmax := func(row []float32) int {
		top := 0
		for i, v := range row {
			if v > row[top] {
				top = i
			}
		}
		return top
	}
	// klFrom is the mean KL of got's next tokens from want's, and the
	// positions where they pick another token.
	klFrom := func(want, got []float32) (kl float64, other int) {
		for p := 0; p < S; p++ {
			g, w := got[p*vocab:(p+1)*vocab], want[p*vocab:(p+1)*vocab]
			if argmax(g) != argmax(w) {
				other++
			}
			lg, lw := logp(g), logp(w)
			for i := range lw {
				kl += math.Exp(lw[i]) * (lw[i] - lg[i])
			}
		}
		return kl / float64(S), other
	}
	kl, other := klFrom(ref, logits)
	t.Logf("logits: off by %.4f (rms); another next token at %d of %d positions; mean KL from the reference %.4f nats", rel(logits, ref), other, S, kl)

	// The floor: the same prompt read in chunks, which ggml-cuda computes
	// with other kernels by the rows of a pass (AGENTS.md rule 15). Each
	// read is as sound as the one pass; what they differ by is rounding
	// grown through the 4-bit matmuls' 8-bit inputs, and a change that
	// moves the KL from the reference by no more has not left it.
	floor := 0.0
	for _, size := range []int{S/2 + 1, 9, 5} {
		cs := m.newCaches()
		var got []float32
		for pos := 0; pos < S; pos += size {
			n := min(size, S-pos)
			got = append(got, b.Floats(m.forwardAllT(b, b.FromInt32(ids[pos:pos+n], n), n, pos, cs))...)
		}
		fromRef, otherRef := klFrom(ref, got)
		fromOne, otherOne := klFrom(logits, got)
		t.Logf("read in chunks of %d: mean KL from the reference %.4f nats (another next token at %d), from the one pass %.4f (%d)", size, fromRef, otherRef, fromOne, otherOne)
		floor = math.Max(floor, math.Max(fromRef, fromOne))
	}
	if bound := math.Max(0.05, floor); other*10 > S || kl > bound || math.IsNaN(kl) {
		t.Errorf("the checkpoint does not follow the reference: another next token at %d of %d positions, mean KL %.4f nats, past %.4f (the reads in chunks: %.4f)", other, S, kl, bound, floor)
	}
}

// liveModel loads the checkpoint in MEMDOORLLM_QWEN4_MODEL with its experts
// on the device, and the reference's tokens.
func liveModel(t *testing.T) (*ggml.Backend, *Model, []int32) {
	t.Helper()
	dir, exp := os.Getenv("MEMDOORLLM_QWEN4_MODEL"), os.Getenv("MEMDOORLLM_QWEN4_EXPECTED")
	if dir == "" || exp == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL and MEMDOORLLM_QWEN4_EXPECTED not set")
	}
	t.Setenv("MEMDOORLLM_MOE_RESIDENT", "1")
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	want, err := safetensors.Open(exp)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	t.Cleanup(b.Close)
	m, err := LoadModel(b, st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	return b, m, wantInts(t, want, "tokens")
}

// A PASS OF A FEW ROWS RUNS ON A PUBLISHED CHECKPOINT.
//
// ggml-cuda picks a quantized matmul's kernel by its rows: one, a few (up
// to 8) or many. A prompt is many and a decode step one; a batched step of
// a few conversations is a few, with the checkpoint's sizes (a vocabulary
// of 248,320, experts of 256). Each count reads the same tokens through
// every layer, flushed a layer at a time so that a failure names its layer,
// then the head on every row.
func TestLiveAFewRowsRun(t *testing.T) {
	b, m, ids := liveModel(t)
	for _, S := range []int{1, 2, 3, 8, 9} {
		h := m.streams(b, b.FromInt32(ids[:S], S), S, 0, m.newCaches(), func(i int, h engine.Tensor) {
			v := b.Floats(h)
			if i < 2 || i == len(m.Layers)-1 {
				t.Logf("%d rows, layer %d: %d values, first %.4f", S, i, len(v), v[0])
			}
		})
		mixed, _ := m.Mixer.Forward(b, h)
		t.Logf("%d rows: mixed %d values", S, len(b.Floats(mixed)))
		t.Logf("%d rows: %d logits", S, len(b.Floats(m.head(b, mixed))))
	}
}

// REPLIES DECODED TOGETHER ARE THE REPLIES ALONE, on a published checkpoint.
//
// checkRepliesTogether on the checkpoint: three conversations, 8 tokens,
// one leaving after 4. A batch of rows takes other matmul kernels than one
// row on a GPU (AGENTS.md rule 15), so the logits are held to a tenth of
// the largest; the tokens must be the same.
func TestLiveRepliesDecodedTogetherAreTheRepliesAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	b, m, ids := liveModel(t)
	checkRepliesTogether(t, b, m, ids, 8, 4, 0.1)
}
