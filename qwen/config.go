package qwen

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/guregodevo/memdoorllm/hfconfig"
)

// Config holds the architecture dimensions needed to build a Qwen2 model.
type Config struct {
	ModelType         string
	Hidden            int
	Layers            int
	NHeads            int
	NKVHeads          int
	HeadDim           int
	Vocab             int
	Intermediate      int
	RopeBase          float32
	RMSEps            float32
	GroupSize         int
	Bits              int
	TieWordEmbeddings bool
	AttentionBias     bool // qwen2 q/k/v projections carry a bias
	QKNorm            bool // qwen3 per-head Q/K RMSNorm
	// QKNormPlain: each head's q and k normed by its RMS with no weight
	// (a described model's, blocks.Model.QKNormPlain).
	QKNormPlain bool
	// RopeTraditional: RoPE rotates adjacent pairs, not halves (a described
	// model's layout, chosen by measurement: engine's ropeLayout).
	RopeTraditional bool

	// gemma2-specific (zero/unset for qwen2)
	AttnSoftcap        float32
	FinalSoftcap       float32
	QueryPreAttnScalar float32

	// RoPE scaling: "llama3", "linear" ("" = none); ScaledRopeFreqs
	RopeScaling                           string
	RopeFactor, RopeLowFreq, RopeHighFreq float32
	RopeOrigMaxPos                        int

	// qwen3_moe (zero/unset for dense models)
	NumExperts      int  // 0 = dense model
	TopK            int  // experts activated per token
	MoeIntermediate int  // per-expert FFN width
	SparseStep      int  // every Nth layer is MoE (1 = all)
	NormTopk        bool // renormalize the top-k router scores

	// qwen3_5 hybrid linear attention (zero/unset for pure-attention models).
	// Every FullAttnInterval-th layer is softmax attention with a sigmoid
	// output gate (q_proj emits [query, gate] per head); the rest are Gated
	// DeltaNet linear-attention layers with a depthwise causal conv front-end.
	FullAttnInterval int
	LinearKHeads     int     // linear_num_key_heads (q/k heads)
	LinearVHeads     int     // linear_num_value_heads
	LinearKDim       int     // linear_key_head_dim
	LinearVDim       int     // linear_value_head_dim
	ConvKernel       int     // linear_conv_kernel_dim
	PartialRotary    float32 // fraction of head_dim RoPE rotates (0 = all)

	// QuantOverrides maps a tensor name to its quantization when it differs
	// from the global GroupSize/Bits — mlx-community MoE checkpoints quantize
	// the per-layer routers at 8-bit while everything else is 4-bit.
	QuantOverrides map[string]QuantSpec
	// QuantMode is the global quantization's mode (MLX's "mode": "affine"
	// with zero points, or a floating-point format such as "mxfp4"); ""
	// for affine.
	QuantMode string

	EosTokens []int32 // end-of-sequence token ids (stop tokens)
}

// QuantSpec is one tensor's affine-quantization parameters.
type QuantSpec struct {
	Mode      string `json:"mode"` // "" for affine
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
}

// UnmarshalJSON reads the quantization object: bits is a number in MLX's
// conversions and a string in some others (dolphin-2.9.3-qwen2-0.5b-2bit has
// "bits": "2"), and group_size likewise, so either is read as its number.
func (q *QuantSpec) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	num := func(k string) (int, error) {
		v, ok := raw[k]
		if !ok {
			return 0, nil
		}
		var n int
		if err := json.Unmarshal(v, &n); err == nil {
			return n, nil
		}
		var str string
		if err := json.Unmarshal(v, &str); err != nil {
			return 0, fmt.Errorf("quantization %s: %s", k, v)
		}
		if str == "" {
			return 0, nil
		}
		n, err := strconv.Atoi(str)
		if err != nil {
			return 0, fmt.Errorf("quantization %s: %s", k, v)
		}
		return n, nil
	}
	var err error
	if v, ok := raw["mode"]; ok {
		if err = json.Unmarshal(v, &q.Mode); err != nil {
			return fmt.Errorf("quantization mode: %w", err)
		}
	}
	if q.GroupSize, err = num("group_size"); err != nil {
		return err
	}
	if q.Bits, err = num("bits"); err != nil {
		return err
	}
	return nil
}

// QuantFor resolves the quantization for a named tensor: its override if the
// checkpoint declares one, else the global defaults.
func (c Config) QuantFor(name string) (groupSize, bits int) {
	if q, ok := c.QuantOverrides[name]; ok {
		return q.GroupSize, q.Bits
	}
	return c.GroupSize, c.Bits
}

// QuantModeFor is the quantization mode of a named tensor: its override's
// (affine when the override names none, as MLX quantizes it), else the
// global one. "" for affine.
func (c Config) QuantModeFor(name string) string {
	m := c.QuantMode
	if q, ok := c.QuantOverrides[name]; ok {
		m = q.Mode
	}
	if m == "affine" {
		m = ""
	}
	return m
}

// RenameQuant is c with the overrides under the names a description reads
// the tensors by: renames maps a tensor's name in the checkpoint to its
// new one (….weight to ….weight), stacks a stacked tensor to its parts
// (the stack takes its first part's override; parts are named as after
// renames).
func (c Config) RenameQuant(renames map[string]string, stacks map[string][]string) Config {
	if len(c.QuantOverrides) == 0 {
		return c
	}
	out := make(map[string]QuantSpec, len(c.QuantOverrides))
	for k, v := range c.QuantOverrides {
		out[k] = v
	}
	prefix := func(n string) (string, bool) {
		if !strings.HasSuffix(n, ".weight") {
			return "", false
		}
		return strings.TrimSuffix(n, ".weight"), true
	}
	for from, to := range renames {
		f, ok1 := prefix(from)
		t, ok2 := prefix(to)
		if q, ok := c.QuantOverrides[f]; ok && ok1 && ok2 {
			out[t] = q
		}
	}
	for to, parts := range stacks {
		if len(parts) == 0 {
			continue
		}
		f, ok1 := prefix(parts[0]) // a name after renames
		t, ok2 := prefix(to)
		if q, ok := out[f]; ok && ok1 && ok2 {
			out[t] = q
		}
	}
	c.QuantOverrides = out
	return c
}

// rawConfig mirrors the HF config.json fields we consume.
type rawConfig struct {
	ModelType             string          `json:"model_type"`
	HiddenSize            int             `json:"hidden_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      int             `json:"num_key_value_heads"`
	HeadDim               int             `json:"head_dim"`
	VocabSize             int             `json:"vocab_size"`
	IntermediateSize      int             `json:"intermediate_size"`
	RopeTheta             float64         `json:"rope_theta"`
	RMSNormEps            float64         `json:"rms_norm_eps"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
	EosTokenID            json.RawMessage `json:"eos_token_id"`
	AttnLogitSoftcapping  float64         `json:"attn_logit_softcapping"`
	FinalLogitSoftcapping float64         `json:"final_logit_softcapping"`
	QueryPreAttnScalar    float64         `json:"query_pre_attn_scalar"`
	RopeScaling           *struct {
		RopeType                      string  `json:"rope_type"`
		Type                          string  `json:"type"` // the older configs' name for rope_type
		Factor                        float64 `json:"factor"`
		LowFreqFactor                 float64 `json:"low_freq_factor"`
		HighFreqFactor                float64 `json:"high_freq_factor"`
		OriginalMaxPositionEmbeddings int     `json:"original_max_position_embeddings"`
	} `json:"rope_scaling"`
	Quantization        json.RawMessage `json:"quantization"`
	NumExperts          int             `json:"num_experts"`
	NumExpertsPerTok    int             `json:"num_experts_per_tok"`
	MoeIntermediateSize int             `json:"moe_intermediate_size"`
	DecoderSparseStep   int             `json:"decoder_sparse_step"`
	NormTopkProb        *bool           `json:"norm_topk_prob"`

	// qwen3_5 multimodal layout: the text fields above live nested here, and
	// the hybrid linear-attention fields below live inside that nest.
	TextConfig            json.RawMessage `json:"text_config"`
	FullAttentionInterval int             `json:"full_attention_interval"`
	LinearNumKeyHeads     int             `json:"linear_num_key_heads"`
	LinearNumValueHeads   int             `json:"linear_num_value_heads"`
	LinearKeyHeadDim      int             `json:"linear_key_head_dim"`
	LinearValueHeadDim    int             `json:"linear_value_head_dim"`
	LinearConvKernelDim   int             `json:"linear_conv_kernel_dim"`
	RopeParameters        *struct {
		RopeTheta           float64 `json:"rope_theta"`
		PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	} `json:"rope_parameters"`
}

// LoadConfig reads config.json from a model directory.
func LoadConfig(modelDir string) (Config, error) {
	raw, err := hfconfig.Read(modelDir)
	if err != nil {
		return Config{}, fmt.Errorf("read config.json: %w", err)
	}
	return ParseConfig(raw, modelDir)
}

// ParseConfig is LoadConfig for a config's JSON that is not a model
// directory's config.json (a GGUF's metadata as the config's keys,
// blocks.FromGGUF): modelDir names the model in messages, and is where a
// generation_config.json is looked for.
func ParseConfig(raw []byte, modelDir string) (Config, error) {
	var r rawConfig
	if err := json.Unmarshal(raw, &r); err != nil {
		return Config{}, fmt.Errorf("parse config.json: %w", err)
	}

	// Qwen3.5 is a multimodal checkpoint: the whole text stack nests under
	// "text_config" (rope inside "rope_parameters"), while quantization and
	// tie_word_embeddings stay top-level. Hoist the nest so the rest of the
	// loader sees one flat config. Other text_config families (no engine
	// support for their text stack) still refuse below.
	// Any other multimodal checkpoint whose text stack nests the same way
	// (Gemma 3, Mistral 3, Qwen3-VL) is hoisted alike, its type the top
	// level's; a tie the top level does not give is the text_config's.
	// Every id the checkpoint stops on: its own and its text stack's, and
	// generation_config.json's, what transformers' generate stops on
	// (Gemma 4: [1, 106, 50] where its text_config says 1, and 106 ends a
	// turn).
	eos := eosIDs(r.EosTokenID)
	if b, err := os.ReadFile(filepath.Join(modelDir, "generation_config.json")); err == nil {
		var g struct {
			EosTokenID json.RawMessage `json:"eos_token_id"`
		}
		if json.Unmarshal(b, &g) == nil {
			eos = append(eos, eosIDs(g.EosTokenID)...)
		}
	}
	if len(r.TextConfig) > 0 && (r.ModelType == "qwen3_5" || r.NumAttentionHeads == 0) {
		var tr rawConfig
		if err := json.Unmarshal(r.TextConfig, &tr); err != nil {
			return Config{}, fmt.Errorf("parse text_config: %w", err)
		}
		tr.ModelType = r.ModelType
		tr.Quantization = r.Quantization
		if r.TieWordEmbeddings != nil || r.ModelType == "qwen3_5" {
			tr.TieWordEmbeddings = r.TieWordEmbeddings
		}
		// rope_parameters by layer type (Gemma 4's) has no rope_theta of
		// its own: the full layers' is already rope_theta (hfconfig).
		if tr.RopeParameters != nil && tr.RopeParameters.RopeTheta != 0 {
			tr.RopeTheta = tr.RopeParameters.RopeTheta
		}
		r = tr
	}

	// The quantization object holds global group_size/bits plus optional
	// per-tensor overrides as sibling keys whose values are objects:
	//   {"group_size":64, "bits":4, "model.layers.0.mlp.gate":{"group_size":64,"bits":8}}
	var globalQ QuantSpec
	var quantOverrides map[string]QuantSpec
	if len(r.Quantization) > 0 {
		if err := json.Unmarshal(r.Quantization, &globalQ); err != nil {
			return Config{}, fmt.Errorf("parse quantization: %w", err)
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(r.Quantization, &fields); err != nil {
			return Config{}, fmt.Errorf("parse quantization: %w", err)
		}
		for name, v := range fields {
			if len(v) == 0 || v[0] != '{' {
				continue
			}
			var q QuantSpec
			if err := json.Unmarshal(v, &q); err != nil || q.Bits == 0 {
				continue
			}
			if quantOverrides == nil {
				quantOverrides = map[string]QuantSpec{}
			}
			quantOverrides[name] = q
		}
	}

	// A field that decodes to zero is a config this engine cannot serve, not a
	// number to divide by. Qwen3.5's multimodal layout nests every text field
	// under "text_config", so the top-level heads read as zero and the old
	// division PANICKED THE GATEWAY at boot (live, 2026-08-31: a pinned
	// Qwen3.5-9B took the whole process down; the boot path degrades cleanly
	// on an error, and the panic was the only thing that could bypass it).
	if r.NumAttentionHeads == 0 || r.HiddenSize == 0 {
		return Config{}, fmt.Errorf("%s: config has no attention heads / hidden size — not a model this engine can load", modelDir)
	}
	headDim := r.HeadDim
	if headDim == 0 {
		headDim = r.HiddenSize / r.NumAttentionHeads
	}
	nkv := r.NumKeyValueHeads
	if nkv == 0 {
		nkv = r.NumAttentionHeads
	}
	tie := r.TieWordEmbeddings == nil || *r.TieWordEmbeddings

	cfg := Config{
		ModelType:          r.ModelType,
		Hidden:             r.HiddenSize,
		Layers:             r.NumHiddenLayers,
		NHeads:             r.NumAttentionHeads,
		NKVHeads:           nkv,
		HeadDim:            headDim,
		Vocab:              r.VocabSize,
		Intermediate:       r.IntermediateSize,
		RopeBase:           float32(r.RopeTheta),
		RMSEps:             float32(r.RMSNormEps),
		GroupSize:          globalQ.GroupSize,
		Bits:               globalQ.Bits,
		QuantOverrides:     quantOverrides,
		QuantMode:          globalQ.Mode,
		TieWordEmbeddings:  tie,
		AttentionBias:      r.ModelType == "qwen2", // qwen2 always has q/k/v bias
		QKNorm:             r.ModelType == "qwen3" || r.ModelType == "qwen3_moe" || r.ModelType == "qwen3_5",
		NumExperts:         r.NumExperts,
		TopK:               r.NumExpertsPerTok,
		MoeIntermediate:    r.MoeIntermediateSize,
		SparseStep:         r.DecoderSparseStep,
		NormTopk:           r.NormTopkProb == nil || *r.NormTopkProb,
		AttnSoftcap:        float32(r.AttnLogitSoftcapping),
		FinalSoftcap:       float32(r.FinalLogitSoftcapping),
		QueryPreAttnScalar: float32(r.QueryPreAttnScalar),
		FullAttnInterval:   r.FullAttentionInterval,
		LinearKHeads:       r.LinearNumKeyHeads,
		LinearVHeads:       r.LinearNumValueHeads,
		LinearKDim:         r.LinearKeyHeadDim,
		LinearVDim:         r.LinearValueHeadDim,
		ConvKernel:         r.LinearConvKernelDim,
	}
	if r.RopeParameters != nil {
		cfg.PartialRotary = float32(r.RopeParameters.PartialRotaryFactor)
	}
	if r.ModelType == "qwen3_5" {
		// Fail fast on a hybrid config the model builder can't serve, rather
		// than letting a zero dimension surface as a shape error mid-load.
		if cfg.FullAttnInterval <= 0 || cfg.LinearKHeads <= 0 || cfg.LinearVHeads <= 0 ||
			cfg.LinearKDim <= 0 || cfg.LinearVDim <= 0 || cfg.ConvKernel <= 0 {
			return Config{}, fmt.Errorf("%s: qwen3_5 config is missing linear-attention dimensions", modelDir)
		}
		if cfg.LinearVHeads%cfg.LinearKHeads != 0 {
			return Config{}, fmt.Errorf("%s: linear_num_value_heads (%d) not divisible by linear_num_key_heads (%d)", modelDir, cfg.LinearVHeads, cfg.LinearKHeads)
		}
	}
	for _, id := range append(eosIDs(r.EosTokenID), eos...) {
		if !slices.Contains(cfg.EosTokens, id) {
			cfg.EosTokens = append(cfg.EosTokens, id)
		}
	}
	if rs := r.RopeScaling; rs != nil {
		t := rs.RopeType
		if t == "" {
			t = rs.Type
		}
		switch t {
		case "llama3":
			cfg.RopeScaling = "llama3"
			cfg.RopeFactor = float32(rs.Factor)
			cfg.RopeLowFreq = float32(rs.LowFreqFactor)
			cfg.RopeHighFreq = float32(rs.HighFreqFactor)
			cfg.RopeOrigMaxPos = rs.OriginalMaxPositionEmbeddings
		case "linear":
			cfg.RopeScaling = "linear"
			cfg.RopeFactor = float32(rs.Factor)
		}
	}
	return cfg, nil
}

// eosIDs reads an eos_token_id: one id, a list, or nothing.
func eosIDs(raw json.RawMessage) []int32 {
	var single int32
	if json.Unmarshal(raw, &single) == nil {
		return []int32{single}
	}
	var arr []int32
	_ = json.Unmarshal(raw, &arr)
	return arr
}
