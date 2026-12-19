//go:build ggml

package llm

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
)

// QWEN3.5'S DESCRIPTION IS THE ONE ITS CHECKPOINT GIVES.
//
// Qwen3.5 and Qwen3.8 run on the block stack from a description written for
// them (qwen35.Describe); a model with no family from the one its config
// and tensors give (describe). Each installed one's two descriptions are
// laid side by side, block by block.
func TestQwen35sDescriptionIsTheOneItsCheckpointGives(t *testing.T) {
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--*", "snapshots", "*"))
	ran := 0
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil || cfg.ModelType != "qwen3_5" {
			continue
		}
		ran++
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		t.Run(name, func(t *testing.T) {
			hand := qwen35.Describe(cfg)
			c := cfg
			got, err := describe(dir, &c)
			if err != nil {
				t.Fatalf("not described from its checkpoint: %v", err)
			}
			if len(got.Layers) != len(hand.Layers) {
				t.Fatalf("%d layers from the checkpoint, %d written", len(got.Layers), len(hand.Layers))
			}
			diffs := 0
			for i := range hand.Layers {
				h, g := hand.Layers[i], got.Layers[i]
				if fmt.Sprint(h) != fmt.Sprint(g) {
					if diffs < 6 {
						t.Errorf("layer %d:\n written    %v\n checkpoint %v", i, h, g)
					}
					diffs++
				}
			}
			t.Logf("%s: %d layers, %d differ; prefix %q / %q, renames %d / %d, rotary %v / %v, eps %v / %v",
				name, len(hand.Layers), diffs, hand.Prefix, got.Prefix, len(hand.Renames), len(got.Renames), hand.RotaryFraction, got.RotaryFraction, hand.NormEps, got.NormEps)
		})
	}
	if ran == 0 {
		t.Skip("no Qwen3.5 checkpoint installed")
	}
}
