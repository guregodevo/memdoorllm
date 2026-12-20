package llm

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// vllmMargin is how far a described model's perplexity on a text may be
// past vLLM's on its own checkpoint of the model: the two are other
// 4-bit quantizations (MLX's affine groups of 64 against AWQ's of 32),
// whose perplexities differ by a few percent; a forward that is not the
// model's reads a text at several times vLLM's.
const vllmMargin = 0.10

// A DESCRIBED MODEL'S PERPLEXITY AGAINST vLLM'S.
//
// MEMDOORLLM_REF_MODEL is a checkpoint's directory and MEMDOORLLM_REF_NLL a
// JSON file of texts as token ids, each with vLLM's log-probability of
// every token after the first, from its own checkpoint of the model
// (scripts/ref/vllm_nll.py). The described model, self-checked as it
// loads, reads the same ids in one pass, then a step at a time in a batch
// with the JIT kernels as they run by default and with ggml's alone; it
// fails when the model's perplexity is past vLLM's by more than
// vllmMargin, or the JIT's steps' past ggml's by more than a hundredth.
func TestADescribedModelReadsTextsAsVLLM(t *testing.T) {
	dir, ref := envvar.Getenv("MEMDOORLLM_REF_MODEL"), envvar.Getenv("MEMDOORLLM_REF_NLL")
	if dir == "" || ref == "" {
		t.Skip("MEMDOORLLM_REF_MODEL and MEMDOORLLM_REF_NLL not set")
	}
	raw, err := os.ReadFile(ref)
	if err != nil {
		t.Fatal(err)
	}
	var texts []struct {
		Name     string     `json:"name"`
		IDs      []int32    `json:"ids"`
		From     int        `json:"from"`
		LogProbs []*float64 `json:"logprobs"`
	}
	if err := json.Unmarshal(raw, &texts); err != nil {
		t.Fatal(err)
	}
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	d, err := describe(dir, &cfg)
	if err != nil {
		t.Fatal(err)
	}
	b := newBackend()
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := qwen35.LoadDescribed(b, st, cfg, d)
	if err != nil {
		t.Fatal(err)
	}
	pinAll(b)
	bc, err := blocks.ReadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	mt, err := chat.LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir), ""); err != nil {
		t.Fatal(err)
	}
	for _, x := range texts {
		var sum float64
		n := 0
		for _, lp := range x.LogProbs[max(x.From, 1):] {
			sum -= *lp
			n++
		}
		theirs := math.Exp(sum / float64(n))
		pass := math.Exp(m.NLL(b, x.IDs, x.From))
		t.Logf("%s, %d tokens: perplexity %.4f in one pass, vLLM %.4f: %+.1f%%", x.Name, len(x.IDs), pass, theirs, 100*(pass/theirs-1))
		if pass > theirs*(1+vllmMargin) {
			t.Errorf("%s: perplexity %.4f, vLLM's %.4f", x.Name, pass, theirs)
		}
		// Decoded a token a step in a batch of stepRows conversations, the
		// rows where the JIT's kernels run (64 tokens or fewer), on them
		// and on ggml's alone: the first stepTokens of the text.
		n = min(len(x.IDs), stepTokens)
		steps := func(jit string) float64 {
			t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", jit)
			t.Setenv("MEMDOORLLM_GGML_JIT_MOE", jit)
			caches := make([][]qwen.LayerCache, stepRows)
			for j := range caches {
				caches[j] = m.NewCaches()
			}
			ids, offs := make([]int32, stepRows), make([]int, stepRows)
			var logits []float32
			for pos := 0; pos < n; pos++ {
				for j := range ids {
					ids[j], offs[j] = x.IDs[pos], pos
				}
				all := b.Floats(m.ForwardBatch(b, ids, offs, caches))
				logits = append(logits, all[:len(all)/stepRows]...) // the first row's
			}
			return math.Exp(qwen.MeanNLLFrom(logits, x.IDs[:n], x.From))
		}
		ggml := steps("0")
		var before int64
		if jitNodes != nil {
			before = jitNodes()
		}
		jit := steps("1")
		if jitNodes != nil && jitNodes() == before {
			t.Errorf("%s: no product ran on the JIT's kernels", x.Name)
		}
		t.Logf("%s, its first %d tokens a step at a time, %d rows: perplexity on the JIT's kernels %.4f, ggml's alone %.4f", x.Name, n, stepRows, jit, ggml)
		if jit > ggml*1.01 {
			t.Errorf("%s: the JIT's kernels read it at %.4f, ggml's at %.4f", x.Name, jit, ggml)
		}
	}
}

// stepRows and stepTokens: the batch and the tokens of a text a step at a
// time.
const stepRows, stepTokens = 12, 160
