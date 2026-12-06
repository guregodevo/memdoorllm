//go:build ggml

package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// gdnPair is the two layouts MEMDOORLLM_GDN_CMP names ("0,6" by default): the
// kernel against layout 6, or two other orders against each other for the
// model's noise floor.
func gdnPair(t *testing.T) (int, int) {
	parts := strings.Split(envvar.Getenv("MEMDOORLLM_GDN_CMP"), ",")
	if len(parts) != 2 {
		return 0, 6
	}
	a, err1 := strconv.Atoi(parts[0])
	c, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil {
		t.Fatalf("MEMDOORLLM_GDN_CMP=%q: want two layouts, as 6,7", envvar.Getenv("MEMDOORLLM_GDN_CMP"))
	}
	return a, c
}

// A PROMPT READ WITH THE TILED GATED DELTA NET GIVES THE KERNEL'S NEXT TOKENS
// (MEMDOORLLM_GGML_GDN_TILES=6), on ggml.
//
// Three prompts of 300, 700 and 1,100 tokens are prefilled, then 16 tokens
// decoded greedily, with the kernel as it was; then again with layout 6, fed
// the same tokens. Layout 6 sums in another order, so its logits differ by
// rounding: the next-token distributions must stay within a mean KL of 1e-3
// nats and pick the same top token at all but one step a prompt.
// MEMDOORLLM_BATCH_MODEL names the model (default Qwen3.5-0.8B-MLX-4bit).
//
//	MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run TiledGatedDeltaNet -v
func TestAPromptReadWithTheTiledGatedDeltaNetGivesTheKernelsNextTokens(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer ggml.SetGDNTiles(ggml.SetGDNTiles(0))
	const steps = 16
	prompt := func(n int, seed int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(1000 + (i*7919+seed*104729)%30000)
		}
		return ids
	}
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	run := func(layout int, p []int32, force []int32) ([]int32, [][]float32) {
		ggml.SetGDNTiles(layout)
		s := m.NewSession()
		l := s.Prefill(b, p, nil)
		var toks []int32
		var logits [][]float32
		off := len(p)
		for n := 0; n < steps; n++ {
			logits = append(logits, l)
			tok := argmax(l)
			if force != nil {
				tok = force[n]
			}
			toks = append(toks, tok)
			l = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
			off++
		}
		return toks, logits
	}
	softmax := func(v []float32) []float64 {
		mx := math.Inf(-1)
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		p, sum := make([]float64, len(v)), 0.0
		for i, x := range v {
			p[i] = math.Exp(float64(x) - mx)
			sum += p[i]
		}
		for i := range p {
			p[i] /= sum
		}
		return p
	}
	la, lb := gdnPair(t)
	for i, n := range []int{300, 700, 1100} {
		p := prompt(n, i)
		toks, want := run(la, p, nil)
		_, got := run(lb, p, toks)
		kl, worst, largest, agree := 0.0, 0.0, 0.0, 0
		for s := range want {
			pw, pg := softmax(want[s]), softmax(got[s])
			for j := range pw {
				if pw[j] > 0 && pg[j] > 0 {
					kl += pw[j] * math.Log(pw[j]/pg[j])
				}
				worst = math.Max(worst, math.Abs(float64(want[s][j]-got[s][j])))
				largest = math.Max(largest, math.Abs(float64(want[s][j])))
			}
			if argmax(want[s]) == argmax(got[s]) {
				agree++
			}
		}
		kl /= steps
		t.Logf("layouts %d and %d, prompt of %d tokens: mean KL %.3g nats, max |logit diff| %.3g of %.3g, top token the same at %d of %d steps", la, lb, n, kl, worst, largest, agree, steps)
		if kl > 1e-3 || agree < steps-1 {
			t.Errorf("prompt of %d tokens: mean KL %.3g, top token the same at %d of %d steps", n, kl, agree, steps)
		}
	}
}

// THE PERPLEXITY OF TEXT AFTER A PROMPT READ WITH EACH LAYOUT (MEMDOORLLM_GDN_PPL=1).
//
// Text is tokenized (the repository's README, or the files MEMDOORLLM_GDN_TEXT
// lists, comma-separated) and cut into windows of 1,024 + 256 tokens, at most
// MEMDOORLLM_GDN_WINDOWS of them (1 by default). In each window the first 1,024
// tokens are prefilled with a layout of the gated delta net, the next 256 are
// read one at a time (every layout decodes with the same kernel) and scored.
// A layout that reads a prompt worse gives the text after it a higher
// perplexity. Each layout's mean NLL is printed, and its difference from the
// first layout's, window by window: the mean and its standard error. It
// checks nothing: a measurement. MEMDOORLLM_GDN_LAYOUTS lists the layouts ("0,6,7").
//
//	MEMDOORLLM_GDN_PPL=1 MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./qwen35 -run Perplexity -v
func TestThePerplexityOfTextAfterAPromptReadWithEachLayout(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_GDN_PPL") != "1" {
		t.Skip("set MEMDOORLLM_GDN_PPL=1 to run")
	}
	b, m := ggmlModel(t)
	defer b.Close()
	defer ggml.SetGDNTiles(ggml.SetGDNTiles(0))
	name := envvar.Getenv("MEMDOORLLM_BATCH_MODEL")
	if name == "" {
		name = "Qwen3.5-0.8B-MLX-4bit"
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+name, "snapshots/*"))
	tk, err := tokenizer.New(dirs[0])
	if err != nil {
		t.Skip("no tokenizer: ", err)
	}
	defer tk.Close()
	files := []string{"../README.md"}
	if f := envvar.Getenv("MEMDOORLLM_GDN_TEXT"); f != "" {
		files = strings.Split(f, ",")
	}
	var ids []int32
	for _, f := range files {
		text, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, tk.Encode(string(text))...)
	}
	const prefix, scored = 1024, 256
	windows := 1
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GDN_WINDOWS")); err == nil && n > 0 {
		windows = n
	}
	windows = min(windows, len(ids)/(prefix+scored))
	if windows == 0 {
		t.Skipf("the text is %d tokens, %d wanted", len(ids), prefix+scored)
	}
	layouts := []int{0, 6, 7}
	if l := envvar.Getenv("MEMDOORLLM_GDN_LAYOUTS"); l != "" {
		layouts = nil
		for _, f := range strings.Split(l, ",") {
			n, _ := strconv.Atoi(f)
			layouts = append(layouts, n)
		}
	}
	nlls := make([][]float64, len(layouts)) // [layout][window], mean NLL a token
	for li, layout := range layouts {
		ggml.SetGDNTiles(layout)
		for w := 0; w < windows; w++ {
			win := ids[w*(prefix+scored) : (w+1)*(prefix+scored)]
			s := m.NewSession()
			l := s.Prefill(b, win[:prefix], nil)
			nll := 0.0
			for i := 0; i < scored; i++ {
				mx := math.Inf(-1)
				for _, x := range l {
					mx = math.Max(mx, float64(x))
				}
				sum := 0.0
				for _, x := range l {
					sum += math.Exp(float64(x) - mx)
				}
				tok := win[prefix+i]
				nll += mx + math.Log(sum) - float64(l[tok])
				l = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, prefix+i, s.Caches))
			}
			nlls[li] = append(nlls[li], nll/scored)
			b.Sweep()
		}
		mean := 0.0
		for _, v := range nlls[li] {
			mean += v
		}
		mean /= float64(windows)
		t.Logf("layout %d: %d windows of %d tokens scored after %d, mean NLL %.5f, perplexity %.4f", layout, windows, scored, prefix, mean, math.Exp(mean))
	}
	for li := 1; li < len(layouts); li++ {
		d := make([]float64, windows)
		mean := 0.0
		for w := range d {
			d[w] = nlls[li][w] - nlls[0][w]
			mean += d[w]
		}
		mean /= float64(windows)
		se := 0.0
		if windows > 1 {
			for _, v := range d {
				se += (v - mean) * (v - mean)
			}
			se = math.Sqrt(se / float64(windows-1) / float64(windows))
		}
		t.Logf("layout %d against %d: NLL difference a token %+.5f ± %.5f (standard error over %d windows), per window %.4f", layouts[li], layouts[0], mean, se, windows, d)
	}
}
