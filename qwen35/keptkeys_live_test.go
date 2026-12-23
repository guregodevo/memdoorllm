//go:build ggml

package qwen35

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// KEPT BLOCK KEYS AND SPARSE DECODE STAY WITHIN THE FLOOR, on a published
// checkpoint.
//
// Two conversations of ~5,000 and ~6,000 tokens of this repository's
// docs/performance.md, past the indexers' budget and past the 4,096 keys
// from which ggml-cuda's flash attention reads only the keys a mask keeps
// (fattn.cu), are read in chunks of 512 and decoded together. Each arm runs
// on a backend of its own, fed the tokens the reference chose: the
// next token's mean KL from the reference is held to twice the floor, the
// same prompts read in chunks of 384. Arms: Indexer.Pooled
// (MEMDOORLLM_POOLED_KEYS), MEMDOORLLM_GGML_SPARSE_DECODE, both.
func TestLiveKeptKeysAndSparseDecodeWithinTheFloor(t *testing.T) {
	dir := os.Getenv("MEMDOORLLM_QWEN4_MODEL")
	if dir == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL not set")
	}
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1") // the picks on the device, as a server makes them
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Skip("no tokenizer: ", err)
	}
	text, err := os.ReadFile("../docs/performance.md")
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(string(text))
	prompts := [][]int32{ids[:5000], ids[7000:13000]}
	const steps = 12
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	// arm gives the logits of each conversation's prompt's last token,
	// then of its steps, fed forced[j] when not nil, else its own picks.
	arm := func(pooled, sparse, prompt bool, env string, chunk int, forced [][]int32) (logits [][][]float32, picks [][]int32) {
		if env != "" { // a switch read where it acts, on for this arm
			os.Setenv(env, "1")
			defer os.Unsetenv(env)
		}
		ggml.SetFastPath("MEMDOORLLM_GGML_SPARSE_DECODE", sparse, 0)
		defer ggml.SetFastPath("MEMDOORLLM_GGML_SPARSE_DECODE", false, 0)
		ggml.SetFastPath("MEMDOORLLM_GGML_PROMPT_PICKS", prompt, 0)
		defer ggml.SetFastPath("MEMDOORLLM_GGML_PROMPT_PICKS", false, 0)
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
		if pooled && !m.SetPooledKeys(b, true) {
			t.Fatal("the backend cannot keep the blocks' keys")
		}
		caches := make([][]qwen.LayerCache, len(prompts))
		offsets := make([]int, len(prompts))
		logits = make([][][]float32, len(prompts))
		picks = make([][]int32, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			for k := chunk; k < len(p); k += chunk {
				s.Prefill(b, p[:k], nil)
			}
			l := s.Prefill(b, p, nil)
			logits[j] = append(logits[j], l)
			picks[j] = append(picks[j], argmax(l))
			caches[j], offsets[j] = s.Caches, len(p)
			for _, c := range caches[j] {
				b.Pin(c.Tensors()...)
			}
		}
		d := m.NewBatchDecoder()
		for n := range steps {
			tk := make([]int32, len(prompts))
			for j := range prompts {
				tk[j] = picks[j][n]
				if forced != nil {
					tk[j] = forced[j][n]
				}
			}
			got := d.Step(b, tk, slices.Clone(offsets), caches)
			V := len(got) / len(prompts)
			for j := range prompts {
				row := slices.Clone(got[j*V : (j+1)*V])
				logits[j] = append(logits[j], row)
				picks[j] = append(picks[j], argmax(row))
				offsets[j]++
			}
		}
		d.Settle()
		return logits, picks
	}
	// kl is the mean next-token KL of got from want over every position,
	// and the positions whose top token differs.
	kl := func(want, got [][][]float32) (float64, int) {
		s, n, other := 0.0, 0, 0
		for j := range want {
			for i := range want[j] {
				s += nextKL(want[j][i], got[j][i])
				n++
				if argmax(want[j][i]) != argmax(got[j][i]) {
					other++
				}
			}
		}
		return s / float64(n), other
	}
	ref, toks := arm(false, false, false, "", 512, nil)
	floorL, _ := arm(false, false, false, "", 384, toks)
	floor, fo := kl(ref, floorL)
	t.Logf("floor (chunks of 384): mean KL %.5f nats, another top token at %d of %d", floor, fo, len(prompts)*(steps+1))
	for _, c := range []struct {
		name                   string
		pooled, sparse, prompt bool
		env                    string
	}{{"kept block keys", true, false, false, ""}, {"sparse decode", false, true, false, ""}, {"both", true, true, false, ""}, {"prompt picks", false, false, true, ""}, {"all three", true, true, true, ""},
		{"all three, the experts summed in turn", true, true, true, "MEMDOORLLM_GGML_EXPERT_SUM"}} {
		l, _ := arm(c.pooled, c.sparse, c.prompt, c.env, 512, toks)
		k, o := kl(ref, l)
		t.Logf("%s: mean KL %.5f nats, another top token at %d of %d", c.name, k, o, len(prompts)*(steps+1))
		if k > 2*floor+1e-4 {
			t.Errorf("%s: mean KL %.5f nats, past twice the floor's %.5f", c.name, k, floor)
		}
	}
}

// nextKL is KL(want || got) of two rows of logits, in nats.
func nextKL(want, got []float32) float64 {
	lp := func(row []float32) []float64 {
		top := math.Inf(-1)
		for _, v := range row {
			top = math.Max(top, float64(v))
		}
		sum := 0.0
		for _, v := range row {
			sum += math.Exp(float64(v) - top)
		}
		out := make([]float64, len(row))
		for i, v := range row {
			out[i] = float64(v) - top - math.Log(sum)
		}
		return out
	}
	lw, lg := lp(want), lp(got)
	s := 0.0
	for i := range lw {
		s += math.Exp(lw[i]) * (lw[i] - lg[i])
	}
	return s
}
