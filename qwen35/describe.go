package qwen35

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/qwen"
)

// Describe is a Qwen3.5 checkpoint as blocks, from its config: every
// full_attention_interval-th layer gated attention, the others a gated
// delta net, each with a dense MLP; keys and values cached in f16.
func Describe(cfg qwen.Config) blocks.Model {
	m := blocks.Model{
		Type:   "qwen3_5",
		Prefix: prefix,
		Embed:  blocks.Block{Kind: blocks.Embedding, Path: "model.embed_tokens"},
		Norm:   blocks.Block{Kind: blocks.RMSNorm, Path: "model.norm"},
		Act:    "silu",
		Dims: blocks.Dims{
			KVHeads: cfg.NKVHeads, HeadDim: cfg.HeadDim, KVBytes: 2,
			LinKHeads: cfg.LinearKHeads, LinVHeads: cfg.LinearVHeads, LinKDim: cfg.LinearKDim, LinVDim: cfg.LinearVDim, ConvKernel: cfg.ConvKernel,
		},
	}
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("model.layers.%d", i)
		mixer := blocks.Block{Kind: blocks.GatedAttention, Path: p + ".self_attn"}
		if isLinear(i, cfg) {
			mixer = blocks.Block{Kind: blocks.GatedDeltaNet, Path: p + ".linear_attn"}
		}
		m.Layers = append(m.Layers, blocks.Layer{
			InputNorm: blocks.Block{Kind: blocks.RMSNorm, Path: p + ".input_layernorm"},
			Mixer:     mixer,
			PostNorm:  blocks.Block{Kind: blocks.RMSNorm, Path: p + ".post_attention_layernorm"},
			FFN:       blocks.Block{Kind: blocks.MLP, Path: p + ".mlp"},
		})
	}
	if !cfg.TieWordEmbeddings {
		m.Head = &blocks.Block{Kind: blocks.Linear, Path: "lm_head"}
	}
	return m
}
