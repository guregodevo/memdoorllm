package blocks_test

import (
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// QWEN4 IS ITS DESCRIPTION. The tiny Qwen4 of qwen35's tests, and each
// Qwen4 installed, described from its config and tensors alone: every
// tensor of the text stack claimed, the layers between hyper-connections,
// a delta net but every full_attention_interval-th, the indexers in the
// attention layers, the n-gram embedding before the layers ple_layer_ids
// names, and the bytes a token what its family counted (rule 7): each
// attention layer's f16 keys and values and its indexer's key, once.
func TestQwen4IsItsDescription(t *testing.T) {
	dirs := []string{filepath.Join("..", "qwen35", "testdata", "qwen4", "tiny-f32")}
	if envvar.Getenv("MEMDOORLLM_DESCRIBE_E2E") == "1" {
		installed, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--Qwen4-*", "snapshots", "*"))
		dirs = append(dirs, installed...)
	}
	for _, dir := range dirs {
		d, err := blocks.InferDir(dir)
		if err != nil {
			t.Errorf("%s: %v", dir, err)
			continue
		}
		c, err := blocks.ReadConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		interval := c.Int("full_attention_interval")
		ple := map[int]bool{}
		for _, v := range c["ple_layer_ids"].([]any) {
			ple[int(v.(float64))-1] = true
		}
		if u := c.Unread(); len(u) > 0 {
			t.Errorf("%s: config keys no block reads: %v", dir, u)
		}
		st, err := safetensors.OpenModel(dir)
		if err != nil {
			t.Fatal(err)
		}
		missing, unclaimed := d.Check(st.Names(), "mtp.", "model.mtp")
		st.Close()
		if len(missing) > 0 || len(unclaimed) > 0 {
			t.Errorf("%s: missing %v, unclaimed %v", dir, missing, unclaimed)
		}
		if d.HC != c.Int("hc_count") || d.HCLowRank != c.Int("hc_lowrank") || d.HCMixer.Kind != blocks.HyperConnection || d.DeltaGate != "sigmoid" {
			t.Errorf("%s: %d streams of rank %d, mixer %v, the delta net's gate %q", dir, d.HC, d.HCLowRank, d.HCMixer, d.DeltaGate)
		}
		full := 0
		for i, l := range d.Layers {
			attn := (i+1)%interval == 0
			if attn {
				full++
			}
			if (l.NGram.Kind != "") != ple[i] || (l.Indexer.Kind != "") != attn || l.Shared.Kind == "" || l.FFN.Kind != blocks.RoutedExperts ||
				attn != (l.Mixer.Kind == blocks.GatedAttention) || !attn && l.Mixer.Kind != blocks.GatedDeltaNet {
				t.Errorf("%s: layer %d is %v", dir, i, l)
			}
		}
		if n := d.NGram; n == nil || n.N != c.Int("ngram_size") || n.PerN != c.Int("heads_per_ngram") || n.Width != c.Int("ple_embed_dim") || n.Kernel != 4 || n.Seed != 1234 || len(n.Tables) != (n.N-1)*n.PerN {
			t.Errorf("%s: n-grams %+v", dir, n)
		}
		if x := d.Indexer; x == nil || x.Heads != c.Int("indexer_n_heads") || x.Dim != c.Int("indexer_head_dim") || x.Budget != c.Int("indexer_budget") || x.Ratio != c.Int("indexer_compress_ratio") {
			t.Errorf("%s: indexer %+v", dir, x)
		}
		want := int64(full) * (2*int64(c.Int("num_key_value_heads"))*int64(c.Int("head_dim"))*2 + int64(c.Int("indexer_head_dim"))*2)
		if got := d.TokenBytes(); got != want {
			t.Errorf("%s: %d bytes a token, want %d", dir, got, want)
		}
		t.Logf("%s: %d layers, %d bytes a token, %d a conversation", dir, len(d.Layers), d.TokenBytes(), d.StateBytes())
	}
}
