package blocks_test

import (
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen4"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// QWEN4 IS ITS DESCRIPTION. The tiny Qwen4 of qwen4's tests, and each
// Qwen4 installed, described from its config and tensors alone: every
// tensor of the text stack claimed, the layers between hyper-connections,
// the indexers in the attention layers, the n-gram embedding before the
// layers ple_layer_ids names, and the bytes a token its family's (rule 7).
func TestQwen4IsItsDescription(t *testing.T) {
	dirs := []string{filepath.Join("..", "qwen4", "testdata", "tiny-f32")}
	installed, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--Qwen4-*", "snapshots", "*"))
	for _, dir := range append(dirs, installed...) {
		cfg, err := qwen4.LoadConfig(dir)
		if err != nil {
			t.Fatalf("%s: %v", dir, err)
		}
		d, err := blocks.InferDir(dir)
		if err != nil {
			t.Errorf("%s: %v", dir, err)
			continue
		}
		c, err := blocks.ReadConfig(dir)
		if err != nil {
			t.Fatal(err)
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
		if d.HC != cfg.HC || d.HCLowRank != cfg.HCLowRank || d.HCMixer.Kind != blocks.HyperConnection {
			t.Errorf("%s: %d streams of rank %d, mixer %v; the family reads %d of %d", dir, d.HC, d.HCLowRank, d.HCMixer, cfg.HC, cfg.HCLowRank)
		}
		if d.DeltaGate != map[bool]string{true: "sigmoid", false: ""}[cfg.SigmoidGate] {
			t.Errorf("%s: the delta net's gate %q, sigmoid %v", dir, d.DeltaGate, cfg.SigmoidGate)
		}
		for i, l := range d.Layers {
			_, ple := cfg.IsPLE(i)
			attn := !cfg.IsLinear(i)
			if (l.NGram.Kind != "") != ple || (l.Indexer.Kind != "") != attn || l.Shared.Kind == "" || l.FFN.Kind != blocks.RoutedExperts ||
				attn != (l.Mixer.Kind == blocks.GatedAttention) || !attn && l.Mixer.Kind != blocks.GatedDeltaNet {
				t.Errorf("%s: layer %d is %v", dir, i, l)
			}
		}
		if n := d.NGram; n == nil || n.N != cfg.NGram || n.PerN != cfg.HeadsPerNGram || n.Width != cfg.PLEDim || n.Kernel != cfg.PLEKernel || n.Seed != cfg.Seed || n.EOS != cfg.NGramEOS {
			t.Errorf("%s: n-grams %+v, the family's %d, %d, %d, %d, seed %d, eos %d", dir, n, cfg.NGram, cfg.HeadsPerNGram, cfg.PLEDim, cfg.PLEKernel, cfg.Seed, cfg.NGramEOS)
		}
		if x := d.Indexer; x == nil || x.Heads != cfg.IdxHeads || x.Dim != cfg.IdxDim || x.Budget != cfg.IdxBudget || x.Ratio != cfg.IdxRatio {
			t.Errorf("%s: indexer %+v, the family's %d, %d, %d, %d", dir, x, cfg.IdxHeads, cfg.IdxDim, cfg.IdxBudget, cfg.IdxRatio)
		}
		if got, want := d.TokenBytes(), cfg.CacheBytesPerToken(); got != want {
			t.Errorf("%s: %d bytes a token, the family's %d", dir, got, want)
		}
		t.Logf("%s: %d layers, %d bytes a token, %d a conversation", dir, len(d.Layers), d.TokenBytes(), d.StateBytes())
	}
}
