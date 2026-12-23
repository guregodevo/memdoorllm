package llm

import (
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
			if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir), ""); err != nil {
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
