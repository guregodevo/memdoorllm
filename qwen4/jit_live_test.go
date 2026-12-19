//go:build ggml

package qwen4

import (
	"math"
	"os"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// THE JIT KERNELS READ A TEXT AS WELL AS GGML'S, on a published checkpoint.
//
// The JIT's products run in decode steps (64 tokens or fewer) and read the
// input in f32 where ggml's quantized products round it to 8 bits first, so
// a reply's bits differ (AGENTS.md rule 9 asks a quality figure then). A
// text is read a token a step with the JIT off and on, and each against the
// same text read in one pass (ggml's tiles, either way): the next token's
// KL from the one pass, the perplexity, and how often the top token is the
// one pass's.
func TestLiveTheJITReadsATextAsWellAsGGML(t *testing.T) {
	dir := os.Getenv("MEMDOORLLM_QWEN4_MODEL")
	if dir == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL not set")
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
	b := ggml.New()
	t.Cleanup(b.Close)
	m, err := LoadModel(b, st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	ids := tok.Encode(jitText)
	n, vocab := len(ids), cfg.Base.Vocab
	full := b.Floats(m.forwardAllT(b, b.FromInt32(ids, n), n, 0, m.newCaches()))
	steps := func(on string) []float32 {
		t.Setenv("MEMDOORLLM_GGML_JIT_DENSE", on)
		t.Setenv("MEMDOORLLM_GGML_JIT_MOE", on)
		caches := m.newCaches()
		out := make([]float32, 0, n*vocab)
		for pos := 0; pos < n; pos++ {
			out = append(out, b.Floats(m.forwardAllT(b, b.FromInt32(ids[pos:pos+1], 1), 1, pos, caches))...)
		}
		return out
	}
	// kl is the mean over positions of KL(p || q), the softmaxes of rows of
	// p and q; top how often their largest logits are one token.
	kl := func(p, q []float32) (mean, top float64) {
		for i := 0; i < n; i++ {
			a, c := p[i*vocab:(i+1)*vocab], q[i*vocab:(i+1)*vocab]
			la, lc := logSoftmax(a), logSoftmax(c)
			var s float64
			ia, ic := 0, 0
			for j := range la {
				s += math.Exp(la[j]) * (la[j] - lc[j])
				if a[j] > a[ia] {
					ia = j
				}
				if c[j] > c[ic] {
					ic = j
				}
			}
			mean += s
			if ia == ic {
				top++
			}
		}
		return mean / float64(n), top / float64(n)
	}
	off, on := steps("0"), steps("1")
	klOff, topOff := kl(full, off)
	klOn, topOn := kl(full, on)
	klBoth, _ := kl(off, on)
	pFull, pOff, pOn := math.Exp(qwen.MeanNLL(full, ids)), math.Exp(qwen.MeanNLL(off, ids)), math.Exp(qwen.MeanNLL(on, ids))
	t.Logf("%d tokens: perplexity one pass %.4f, steps on ggml %.4f, steps on the JIT %.4f", n, pFull, pOff, pOn)
	t.Logf("KL from one pass: ggml's steps %.5f (top token the same %.1f%%), the JIT's %.5f (%.1f%%); between them %.5f", klOff, 100*topOff, klOn, 100*topOn, klBoth)
	if klOn > max(2*klOff, 1e-3) {
		t.Errorf("the JIT's steps are %.5f nats from one pass, ggml's %.5f", klOn, klOff)
	}
}

func logSoftmax(x []float32) []float64 {
	mx := float64(x[0])
	for _, v := range x {
		mx = max(mx, float64(v))
	}
	var s float64
	for _, v := range x {
		s += math.Exp(float64(v) - mx)
	}
	l := math.Log(s) + mx
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) - l
	}
	return out
}

const jitText = `The lighthouse keeper rose before dawn, as he had every morning for thirty years. He climbed the spiral stairs, counting each of the one hundred and twelve steps, and trimmed the wick of the great lamp. Outside, the sea was calm, a sheet of grey glass stretching to the horizon. Gulls wheeled above the rocks, crying for scraps. He thought of his daughter, who had moved to the city and wrote to him twice a year, letters full of trams and theatres and people he would never meet. In the afternoon a fishing boat came close to the reef, and he watched it through his brass telescope until it turned safely toward the harbour. When evening fell, he lit the lamp and sat by the window with a cup of tea, listening to the wind rise. A storm was coming from the west; he could smell it in the air, a sharp metallic scent that the old fishermen called the iron breath. He checked the shutters, filled the oil reservoir, and wrote the day's entry in the logbook: wind rising, sea moderate, one vessel sighted, all lights burning.`
