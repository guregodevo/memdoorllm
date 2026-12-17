package qwen35

import (
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Every Qwen3.5 checkpoint installed is its description: each tensor a
// block owns is there, and each text tensor belongs to a block. A model
// that passes needs no code of its own to load.
func TestEachInstalledCheckpointIsItsDescription(t *testing.T) {
	var dirs []string
	for _, pat := range []string{"models--mlx-community--Qwen3.5-*/snapshots/*", "models--mlx-community--Qwen3.8-*/snapshots/*"} {
		ds, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), pat))
		dirs = append(dirs, ds...)
	}
	if len(dirs) == 0 {
		t.Skip("no Qwen3.5 checkpoint installed")
	}
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		st, err := safetensors.OpenModel(dir)
		if err != nil {
			t.Fatal(err)
		}
		d := Describe(cfg)
		missing, unclaimed := d.Check(st.Names(), "model.mtp", "mtp.")
		st.Close()
		if len(missing) > 0 || len(unclaimed) > 0 {
			t.Errorf("%s: missing %v, unclaimed %v", dir, head(missing), head(unclaimed))
			continue
		}
		t.Logf("%s: %d layers, %d bytes a token, %d bytes a conversation", filepath.Base(filepath.Dir(filepath.Dir(dir))), len(d.Layers), d.TokenBytes(), d.StateBytes())
	}
}

func head(s []string) []string { return s[:min(len(s), 5)] }

// Bytes a token from the blocks are the token budget's: every
// full_attention_interval-th layer's f16 keys and values.
func TestTheDescriptionsBytesATokenAreTheBudgets(t *testing.T) {
	for _, cfg := range []qwen.Config{
		{Layers: 24, FullAttnInterval: 4, NKVHeads: 2, HeadDim: 256},
		{Layers: 64, FullAttnInterval: 4, NKVHeads: 4, HeadDim: 256, TieWordEmbeddings: true},
	} {
		want := int64(cfg.Layers/cfg.FullAttnInterval) * 2 * int64(cfg.NKVHeads) * int64(cfg.HeadDim) * 2
		d := Describe(cfg)
		if got := d.TokenBytes(); got != want {
			t.Errorf("%+v: %d bytes a token, want %d", cfg, got, want)
		}
		attn := 0
		for _, l := range d.Layers {
			if l.Mixer.Kind == blocks.GatedAttention {
				attn++
			}
		}
		if attn != cfg.Layers/cfg.FullAttnInterval || (d.Head == nil) != cfg.TieWordEmbeddings {
			t.Errorf("%+v: %d attention layers, head %v", cfg, attn, d.Head)
		}
	}
}

// The description inferred from the checkpoint alone (blocks.InferDir: its
// config.json and tensor names, no code for Qwen3.5) is the one written
// for it.
func TestTheInferredDescriptionIsTheWrittenOne(t *testing.T) {
	var dirs []string
	for _, pat := range []string{"models--mlx-community--Qwen3.5-*/snapshots/*", "models--mlx-community--Qwen3.8-*/snapshots/*"} {
		ds, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), pat))
		dirs = append(dirs, ds...)
	}
	if len(dirs) == 0 {
		t.Skip("no Qwen3.5 checkpoint installed")
	}
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		got, err := blocks.InferDir(dir)
		if err != nil {
			t.Errorf("%s: %v", dir, err)
			continue
		}
		want := Describe(cfg)
		want.Type = got.Type
		if got.String() != want.String() || got.Dims != want.Dims || got.Prefix != want.Prefix {
			t.Errorf("%s: inferred\n%s%+v\nwritten\n%s%+v", dir, got, got.Dims, want, want.Dims)
		}
	}
}
