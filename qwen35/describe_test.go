package qwen35

import (
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Every Qwen3.5 checkpoint installed is the description its config and
// tensor names give (blocks.InferDir, no code for Qwen3.5): each tensor a
// block owns is there, each text tensor belongs to a block, and its bytes
// a token are every full_attention_interval-th layer's f16 keys and values.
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
		d, err := blocks.InferDir(dir)
		if err != nil {
			t.Errorf("%s: %v", dir, err)
			continue
		}
		st, err := safetensors.OpenModel(dir)
		if err != nil {
			t.Fatal(err)
		}
		missing, unclaimed := d.Check(st.Names(), "model.mtp", "mtp.")
		st.Close()
		if len(missing) > 0 || len(unclaimed) > 0 {
			t.Errorf("%s: missing %v, unclaimed %v", dir, head(missing), head(unclaimed))
			continue
		}
		want := int64(cfg.Layers/cfg.FullAttnInterval) * 2 * int64(cfg.NKVHeads) * int64(cfg.HeadDim) * 2
		if got := d.TokenBytes(); got != want {
			t.Errorf("%s: %d bytes a token, want %d", dir, got, want)
		}
		t.Logf("%s: %d layers, %d bytes a token, %d bytes a conversation", filepath.Base(filepath.Dir(filepath.Dir(dir))), len(d.Layers), d.TokenBytes(), d.StateBytes())
	}
}

func head(s []string) []string { return s[:min(len(s), 5)] }
