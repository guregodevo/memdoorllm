package llm

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// A MODEL A FAMILY RUNS RUNS THE SAME FROM ITS DESCRIPTION.
//
// Each installed checkpoint of a type the qwen family's code runs (Qwen2,
// Qwen3, Llama, Llama 3's scaled RoPE among them) is loaded twice on one
// backend: by the family, and from what its checkpoint says
// (blocks.InferDir) on Qwen3.5's stack, which batches conversations. The
// two read the self-check's text to the same perplexity (1e-3) and its
// last token to the same logits within one step of bf16 at the largest
// (2^-7 of it): Qwen3-8B's differ by 0.125 at 22.1, one bf16 step between
// 16 and 32, where the perplexity agrees to 4 decimals (MLX).
//
// Or within twice the family's own floor, when that is larger: the family
// reading the text a token at a time against all at once. On ggml a 4-bit
// matmul rounds its input to 8 bits, and the two stacks group their
// projections otherwise: on the CPU device Qwen3-0.6B's described logits
// were 0.875 off the family's, where the family's own two readings parted
// by 0.814. Where the family's two readings are not the same, the
// perplexities agree to 3%: Llama 3.2 1B's own readings were 2.9% apart on
// the CPU device (14.80, 14.37), Qwen3-0.6B's described one 0.6% from the
// family's on an RTX 5090.
func TestAModelAFamilyRunsRunsTheSameFromItsDescription(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--*", "snapshots", "*"))
	ran := 0
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			continue
		}
		switch cfg.ModelType {
		case "qwen2", "qwen3", "llama":
		default:
			continue
		}
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		t.Run(name, func(t *testing.T) {
			d, err := describe(dir, &cfg)
			if err != nil {
				t.Fatalf("not described: %v", err)
			}
			tok, err := tokenizer.New(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer tok.Close()
			ids := tok.Encode(selfCheckText)
			b := newBackend()
			st, err := safetensors.OpenModel(dir)
			if err != nil {
				t.Fatal(err)
			}
			fam, err := qwen.LoadModel(b, st, cfg)
			if err != nil {
				t.Fatal(err)
			}
			pinAll(b) // the weights kept across reads, as the engine keeps them
			want := b.Floats(fam.Logits(b, ids))
			// The family's floor: the text read a token at a time.
			s := fam.NewSession()
			var steps []float32
			for i := range ids {
				steps = append(steps, s.Prefill(b, ids[:i+1], nil)...)
			}
			pStep := math.Exp(qwen.MeanNLL(steps, ids))
			// Attention's q·k as the engine reads a model from its
			// description (scoresF32): in f16 Qwen2.5's keys, biased and not
			// normed, overflow on CUDA.
			if sf, ok := b.(interface{ SetScoresF32(bool) }); ok && scoresF32(true, d) && os.Getenv("MEMDOORLLM_GGML_SCORES_F32") != "0" {
				sf.SetScoresF32(true)
				defer sf.SetScoresF32(false)
			}
			desc, err := qwen35.LoadDescribed(b, st, cfg, d)
			if err != nil {
				t.Fatal(err)
			}
			pinAll(b)
			got := b.Floats(desc.Logits(b, ids)) // the last token's
			all := b.Floats(desc.LogitsAll(b, ids))
			// The next token's KL from the family's one pass over the whole
			// text (AGENTS.md rule 9's figure): the description's, and the
			// family's own a token at a time (its floor).
			klDesc, topDesc := nextTokenKL(want, all, cfg.Vocab)
			klStep, topStep := nextTokenKL(want, steps, cfg.Vocab)
			t.Logf("%s: next token's KL from the family's one pass: described %.5f (top token the same %.1f%%), the family a token at a time %.5f (%.1f%%)",
				name, klDesc, 100*topDesc, klStep, 100*topStep)
			pw, pg := math.Exp(qwen.MeanNLL(want, ids)), math.Exp(desc.NLL(b, ids, 1))
			want = want[len(want)-len(got):]
			steps = steps[len(steps)-len(got):]
			worst, scale, floor := 0.0, 0.0, 0.0
			for i := range want {
				scale = max(scale, math.Abs(float64(want[i])))
				worst = max(worst, math.Abs(float64(got[i]-want[i])))
				floor = max(floor, math.Abs(float64(steps[i]-want[i])))
			}
			t.Logf("%s (%s, RoPE scaling %q): %d tokens, last token's max |diff| %.3g of %.3g (the family's floor %.3g); perplexity family %.4f (a token at a time %.4f), described %.4f",
				name, cfg.ModelType, cfg.RopeScaling, len(ids), worst, scale, floor, pw, pStep, pg)
			if math.IsNaN(klDesc) || math.IsNaN(worst) || math.IsNaN(pg) {
				t.Fatalf("the described forward reads NaN")
			}
			if worst > max(scale/128, 2*floor) {
				t.Errorf("the described forward is %.3g off the family's (largest logit %.3g, the family's floor %.3g)", worst, scale, floor)
			}
			pTol := 1e-3 * pw
			if math.Abs(pStep-pw) > pTol {
				pTol = 0.03 * pw
			}
			if math.Abs(pg-pw) > pTol {
				t.Errorf("perplexity %.4f described, %.4f by the family (%.4f a token at a time)", pg, pw, pStep)
			}
		})
		ran++
	}
	if ran == 0 {
		t.Skip("no Qwen2, Qwen3 or Llama checkpoint installed")
	}
}

// A WINDOWED MODEL'S OTHER BLOCKS READ A TEXT SHORTER THAN ITS WINDOWS.
//
// Within its windows a sliding-window layer reads every key, as a layer
// without one does: each installed model refused only for its windows
// (Gemma 3) loads with them set aside and passes the self-check on its
// 141 tokens, which picks what the checkpoint does not say (its norms'
// offset, its embedding's scale, RoPE's layout).
func TestAWindowedModelsOtherBlocksReadAShortText(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--*", "snapshots", "*"))
	ran := 0
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil || hasFamily(cfg.ModelType) || cfg.ModelType == "" {
			continue
		}
		if _, err := describe(dir, &cfg); err == nil || !strings.Contains(err.Error(), "sliding window") {
			continue
		}
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		t.Run(name, func(t *testing.T) {
			d, err := blocks.InferDir(dir)
			if err != nil {
				t.Fatal(err)
			}
			cfg.QKNorm, cfg.AttentionBias = d.QKNorm, d.QKVBias
			tok, err := tokenizer.New(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer tok.Close()
			if n := len(tok.Encode(selfCheckText)); n >= d.Layers[0].Window && d.Layers[0].Window > 0 {
				t.Skipf("the text's %d tokens are past the window", n)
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
			bc, err := blocks.ReadConfig(dir)
			if err != nil {
				t.Fatal(err)
			}
			mt, err := chat.LoadModelTemplate(dir)
			if err != nil {
				t.Fatal(err)
			}
			if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir)); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: act %s, attention scale %.4g, embedding x %g", name, d.Act, d.AttnScale, m.EmbedScale)
			// A question, answered greedily inside the window.
			prompt, err := mt.Render([]chat.Message{{Role: "user", Content: "What is the capital of France? Answer in one sentence."}}, "")
			if err != nil {
				t.Fatal(err)
			}
			ids := tok.Encode(prompt)
			var out []int32
			for len(out) < 16 {
				lg := b.Floats(m.Logits(b, ids))
				best := 0
				for i, v := range lg {
					if v > lg[best] {
						best = i
					}
				}
				if s := tok.Decode([]int32{int32(best)}); s == "" && len(out) > 0 {
					break // a special token: the turn's end
				}
				out = append(out, int32(best))
				ids = append(ids, int32(best))
			}
			reply := tok.Decode(out)
			t.Logf("%s: %q", name, reply)
			if !strings.Contains(reply, "Paris") {
				t.Errorf("the reply does not name Paris: %q", reply)
			}
		})
		ran++
	}
	if ran == 0 {
		t.Skip("no windowed model installed")
	}
}

// nextTokenKL is the mean over positions of KL(p || q), p and q logits of
// vocab a position laid end to end, and the share of positions whose top
// token is the same.
func nextTokenKL(p, q []float32, vocab int) (kl, same float64) {
	n := min(len(p), len(q)) / vocab
	for i := 0; i < n; i++ {
		lp, lq := logSoftmax64(p[i*vocab:(i+1)*vocab]), logSoftmax64(q[i*vocab:(i+1)*vocab])
		ap, aq := 0, 0
		for j := range lp {
			kl += math.Exp(lp[j]) * (lp[j] - lq[j])
			if lp[j] > lp[ap] {
				ap = j
			}
			if lq[j] > lq[aq] {
				aq = j
			}
		}
		if ap == aq {
			same++
		}
	}
	return kl / float64(n), same / float64(n)
}

func logSoftmax64(x []float32) []float64 {
	m := float64(x[0])
	for _, v := range x {
		m = max(m, float64(v))
	}
	s := 0.0
	for _, v := range x {
		s += math.Exp(float64(v) - m)
	}
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) - m - math.Log(s)
	}
	return out
}
