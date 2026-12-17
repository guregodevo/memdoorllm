// Package qwen4 implements Qwen4's hybrid text stack (model_type
// "qwen4_moe"): Qwen3.5's Gated DeltaNet and gated attention layers under a
// stream hc_count times the hidden size wide (hyper-connections: each
// sublayer reads a learned mix of the streams and writes back into each of
// them), experts with a shared expert in every layer, an n-gram embedding
// added in the layers of ple_layer_ids, and an indexer that picks the blocks
// of keys a full attention layer reads once the context passes its budget.
// The forward pass mirrors mlx-lm's models/qwen4_exp (the reference this
// port is verified against, testdata/gen_fixture.py).
package qwen4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/guregodevo/memdoorllm/qwen"
)

// TypeMoE is the model_type this package serves.
const TypeMoE = "qwen4_moe"

// Handles reports whether modelType is this package's.
func Handles(modelType string) bool { return modelType == TypeMoE }

// ModelType reads model_type from a model directory's config.json, "" when
// it cannot.
func ModelType(modelDir string) string {
	raw, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return ""
	}
	var probe struct {
		ModelType string `json:"model_type"`
	}
	_ = json.Unmarshal(raw, &probe)
	return probe.ModelType
}

// Config is the text stack's dimensions. Base holds the ones Qwen3.5's
// layers read (qwen35.LoadGatedDeltaNet, qwen35.LoadAttention).
type Config struct {
	Base qwen.Config

	// Hyper-connections: HC streams of Base.Hidden each, mixed through a
	// rank HCLowRank bottleneck.
	HC, HCLowRank int

	// The shared expert's width; the routed experts' are in Base.
	SharedIntermediate int

	// The indexer of a full attention layer: IdxHeads query heads and one
	// key head of IdxDim, keys pooled in blocks of IdxRatio tokens, and
	// IdxBudget tokens a query reads at most (its own unfinished block
	// apart).
	IdxHeads, IdxDim, IdxBudget, IdxRatio int

	// The n-gram embedding: n-grams of 2..NGram tokens, HeadsPerNGram hash
	// tables each, PLEDim in all, added before the layers of PLELayers
	// (counted from 1), through a convolution of PLEKernel taps NGram
	// tokens apart. Seed is the hash's (the reference's default: the
	// checkpoint's config has none).
	NGram, HeadsPerNGram, PLEDim, PLEKernel int
	PLELayers                               []int
	Seed                                    int64
	// NGramEOS is the text stack's end of sequence: an n-gram reads no
	// token before one, and a prompt starts as if after one.
	NGramEOS int32

	// SigmoidGate: the delta net's output gate is a sigmoid
	// (output_gate_type), not Qwen3.5's SiLU.
	SigmoidGate bool
}

type rawText struct {
	HiddenSize         int             `json:"hidden_size"`
	NumHiddenLayers    int             `json:"num_hidden_layers"`
	NumAttentionHeads  int             `json:"num_attention_heads"`
	NumKeyValueHeads   int             `json:"num_key_value_heads"`
	HeadDim            int             `json:"head_dim"`
	VocabSize          int             `json:"vocab_size"`
	RMSNormEps         float64         `json:"rms_norm_eps"`
	EosTokenID         json.RawMessage `json:"eos_token_id"`
	NumExperts         int             `json:"num_experts"`
	NumExpertsPerTok   int             `json:"num_experts_per_tok"`
	MoeIntermediate    int             `json:"moe_intermediate_size"`
	SharedIntermediate int             `json:"shared_expert_intermediate_size"`
	FullAttnInterval   int             `json:"full_attention_interval"`
	LayerTypes         []string        `json:"layer_types"`
	LinearKHeads       int             `json:"linear_num_key_heads"`
	LinearVHeads       int             `json:"linear_num_value_heads"`
	LinearKDim         int             `json:"linear_key_head_dim"`
	LinearVDim         int             `json:"linear_value_head_dim"`
	ConvKernel         int             `json:"linear_conv_kernel_dim"`
	HCCount            int             `json:"hc_count"`
	HCLowRank          int             `json:"hc_lowrank"`
	IdxHeads           int             `json:"indexer_n_heads"`
	IdxKVHeads         int             `json:"indexer_kv_heads"`
	IdxDim             int             `json:"indexer_head_dim"`
	IdxBudget          int             `json:"indexer_budget"`
	IdxRatio           int             `json:"indexer_compress_ratio"`
	NGram              int             `json:"ngram_size"`
	HeadsPerNGram      int             `json:"heads_per_ngram"`
	PLEDim             int             `json:"ple_embed_dim"`
	PLELayers          []int           `json:"ple_layer_ids"`
	PLEKernel          *int            `json:"ple_conv_kernel_size"`
	Seed               *int64          `json:"seed"`
	OutputGateType     string          `json:"output_gate_type"`
	HiddenAct          string          `json:"hidden_act"`
	TieWordEmbeddings  *bool           `json:"tie_word_embeddings"`
	RopeParameters     *struct {
		RopeTheta           float64 `json:"rope_theta"`
		PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	} `json:"rope_parameters"`
}

// LoadConfig reads a Qwen4 checkpoint's config.json.
func LoadConfig(modelDir string) (Config, error) {
	raw, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return Config{}, fmt.Errorf("read config.json: %w", err)
	}
	var top struct {
		ModelType         string          `json:"model_type"`
		TextConfig        json.RawMessage `json:"text_config"`
		Quantization      json.RawMessage `json:"quantization"`
		EosTokenID        json.RawMessage `json:"eos_token_id"`
		TieWordEmbeddings *bool           `json:"tie_word_embeddings"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return Config{}, fmt.Errorf("parse config.json: %w", err)
	}
	if !Handles(top.ModelType) {
		return Config{}, fmt.Errorf("%s: model_type %q is not %s", modelDir, top.ModelType, TypeMoE)
	}
	var t rawText
	if err := json.Unmarshal(top.TextConfig, &t); err != nil {
		return Config{}, fmt.Errorf("parse text_config: %w", err)
	}
	if t.RopeParameters == nil {
		return Config{}, fmt.Errorf("%s: text_config has no rope_parameters", modelDir)
	}
	for name, v := range map[string]int{
		"hidden_size": t.HiddenSize, "num_hidden_layers": t.NumHiddenLayers, "num_attention_heads": t.NumAttentionHeads,
		"num_key_value_heads": t.NumKeyValueHeads, "head_dim": t.HeadDim, "vocab_size": t.VocabSize,
		"num_experts": t.NumExperts, "num_experts_per_tok": t.NumExpertsPerTok, "moe_intermediate_size": t.MoeIntermediate,
		"shared_expert_intermediate_size": t.SharedIntermediate, "full_attention_interval": t.FullAttnInterval,
		"linear_num_key_heads": t.LinearKHeads, "linear_num_value_heads": t.LinearVHeads,
		"linear_key_head_dim": t.LinearKDim, "linear_value_head_dim": t.LinearVDim, "linear_conv_kernel_dim": t.ConvKernel,
		"hc_count": t.HCCount, "hc_lowrank": t.HCLowRank, "indexer_n_heads": t.IdxHeads, "indexer_head_dim": t.IdxDim,
		"indexer_budget": t.IdxBudget, "indexer_compress_ratio": t.IdxRatio, "ngram_size": t.NGram,
		"heads_per_ngram": t.HeadsPerNGram, "ple_embed_dim": t.PLEDim,
	} {
		if v <= 0 {
			return Config{}, fmt.Errorf("%s: text_config.%s is missing", modelDir, name)
		}
	}
	if t.IdxKVHeads != 1 {
		return Config{}, fmt.Errorf("%s: indexer_kv_heads is %d: one key head is read", modelDir, t.IdxKVHeads)
	}
	if t.LinearVHeads%t.LinearKHeads != 0 {
		return Config{}, fmt.Errorf("%s: linear_num_value_heads (%d) not divisible by linear_num_key_heads (%d)", modelDir, t.LinearVHeads, t.LinearKHeads)
	}
	if t.NGram < 2 || t.PLEDim%((t.NGram-1)*t.HeadsPerNGram) != 0 {
		return Config{}, fmt.Errorf("%s: ple_embed_dim (%d) does not divide into (ngram_size-1)*heads_per_ngram tables", modelDir, t.PLEDim)
	}
	// The layers' kinds are the interval's; a config that lists others is
	// not one the layers here are laid out for.
	for i, kind := range t.LayerTypes {
		want := "linear_attention"
		if (i+1)%t.FullAttnInterval == 0 {
			want = "full_attention"
		}
		if kind != want {
			return Config{}, fmt.Errorf("%s: layer %d is %s, the interval of %d makes it %s", modelDir, i, kind, t.FullAttnInterval, want)
		}
	}

	// The quantization object: the global group size and bits, then a
	// tensor's own as sibling keys (qwen.LoadConfig).
	var globalQ qwen.QuantSpec
	var overrides map[string]qwen.QuantSpec
	if len(top.Quantization) > 0 {
		if err := json.Unmarshal(top.Quantization, &globalQ); err != nil {
			return Config{}, fmt.Errorf("parse quantization: %w", err)
		}
		var fields map[string]json.RawMessage
		_ = json.Unmarshal(top.Quantization, &fields)
		for name, v := range fields {
			var q qwen.QuantSpec
			if len(v) > 0 && v[0] == '{' && json.Unmarshal(v, &q) == nil && q.Bits != 0 {
				if overrides == nil {
					overrides = map[string]qwen.QuantSpec{}
				}
				overrides[name] = q
			}
		}
	}
	if globalQ.Bits == 0 {
		return Config{}, fmt.Errorf("%s: no quantization in config.json: the MLX conversions (affine, 4 to 8 bits) are read", modelDir)
	}

	gate := t.OutputGateType
	if gate == "" {
		gate = t.HiddenAct
	}
	c := Config{
		Base: qwen.Config{
			ModelType: top.ModelType,
			Hidden:    t.HiddenSize, Layers: t.NumHiddenLayers,
			NHeads: t.NumAttentionHeads, NKVHeads: t.NumKeyValueHeads, HeadDim: t.HeadDim,
			Vocab:     t.VocabSize,
			RopeBase:  float32(t.RopeParameters.RopeTheta),
			RMSEps:    float32(t.RMSNormEps),
			GroupSize: globalQ.GroupSize, Bits: globalQ.Bits, QuantOverrides: overrides,
			TieWordEmbeddings: top.TieWordEmbeddings != nil && *top.TieWordEmbeddings,
			QKNorm:            true,
			NumExperts:        t.NumExperts, TopK: t.NumExpertsPerTok, MoeIntermediate: t.MoeIntermediate,
			SparseStep: 1, NormTopk: true,
			FullAttnInterval: t.FullAttnInterval,
			LinearKHeads:     t.LinearKHeads, LinearVHeads: t.LinearVHeads,
			LinearKDim: t.LinearKDim, LinearVDim: t.LinearVDim, ConvKernel: t.ConvKernel,
			PartialRotary: float32(t.RopeParameters.PartialRotaryFactor),
		},
		HC: t.HCCount, HCLowRank: t.HCLowRank,
		SharedIntermediate: t.SharedIntermediate,
		IdxHeads:           t.IdxHeads, IdxDim: t.IdxDim, IdxBudget: t.IdxBudget, IdxRatio: t.IdxRatio,
		NGram: t.NGram, HeadsPerNGram: t.HeadsPerNGram, PLEDim: t.PLEDim, PLEKernel: 4,
		PLELayers:   t.PLELayers,
		Seed:        1234,
		SigmoidGate: gate == "sigmoid",
	}
	if c.Base.PartialRotary == 0 {
		c.Base.PartialRotary = 1
	}
	if t.PLEKernel != nil {
		c.PLEKernel = *t.PLEKernel
	}
	if t.Seed != nil {
		c.Seed = *t.Seed
	}
	if !c.SigmoidGate && gate != "silu" && gate != "swish" {
		return Config{}, fmt.Errorf("%s: output_gate_type %q is not sigmoid or silu", modelDir, gate)
	}
	// The stop tokens: the top level's list, else the text stack's own.
	c.Base.EosTokens = eosTokens(top.EosTokenID)
	if len(c.Base.EosTokens) == 0 {
		c.Base.EosTokens = eosTokens(t.EosTokenID)
	}
	text := eosTokens(t.EosTokenID)
	if len(text) == 0 {
		return Config{}, fmt.Errorf("%s: text_config has no eos_token_id: the n-grams end at it", modelDir)
	}
	c.NGramEOS = text[0]
	return c, nil
}

func eosTokens(raw json.RawMessage) []int32 {
	if len(raw) == 0 {
		return nil
	}
	var one int32
	if json.Unmarshal(raw, &one) == nil {
		return []int32{one}
	}
	var many []int32
	_ = json.Unmarshal(raw, &many)
	return many
}

// IsPLE reports whether layer (from 0) adds the n-gram embedding, and which
// of the embeddings it is.
func (c Config) IsPLE(layer int) (index int, ok bool) {
	for i, id := range c.PLELayers {
		if id == layer+1 {
			return i, true
		}
	}
	return 0, false
}

// IsLinear reports whether layer (from 0) is a delta net layer.
func (c Config) IsLinear(layer int) bool { return (layer+1)%c.Base.FullAttnInterval != 0 }

// promptWorkBytes is the device memory a token of a forward of prompts
// takes while it runs, beside its caches: the 4 streams, their normed copy
// and their gates in f32 (3 x 4 x hidden x 4 bytes) and a delta net
// layer's projection, with as much again for what the allocator keeps
// between layers.
func (c Config) promptWorkBytes() int64 {
	return 2 * (3*int64(c.HC)*int64(c.Base.Hidden)*4 + 6*int64(c.Base.Hidden)*4)
}

// CacheBytesPerToken is the device memory a token of context takes in a
// conversation's caches: in each full attention layer, its keys and values
// in f16 and the indexer's raw key, kept twice (as a pool's keys and
// values). The delta net layers' states and the n-gram convolution's rows
// do not grow with the context. The one place the engine's token budget
// and an estimate read it (AGENTS.md rule 7).
func (c Config) CacheBytesPerToken() int64 {
	full := 0
	for i := 0; i < c.Base.Layers; i++ {
		if !c.IsLinear(i) {
			full++
		}
	}
	kv := 2 * int64(c.Base.NKVHeads) * int64(c.Base.HeadDim) * 2
	idx := 2 * int64(c.IdxDim) * 2
	return int64(full) * (kv + idx)
}
