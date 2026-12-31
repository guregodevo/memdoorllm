package blocks

import (
	"fmt"
	"regexp"

	"github.com/guregodevo/memdoorllm/deepseek41"
	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// FromGGUF reads a GGUF's metadata and tensor shapes as Infer reads a
// checkpoint: the config's keys by the names the model's publisher gives
// them, and each tensor under the name the description reads it by, its
// shape the other way round (a GGUF's is [in, out], a checkpoint's
// [out, in]). names maps a tensor's name in the GGUF to the one in the
// shapes returned; unread are the GGUF's tensors the text model does not
// read. One architecture so far: llama.cpp's "deepseek41".
func FromGGUF(meta map[string]any, shapes map[string][]int) (cfg Config, out map[string][]int, names map[string]string, unread []string, err error) {
	arch, _ := meta["general.architecture"].(string)
	if arch != deepseek41.Arch {
		return nil, nil, nil, nil, fmt.Errorf("a GGUF of architecture %q: the description reads %q", arch, deepseek41.Arch)
	}
	c, err := deepseek41.ReadConfig(meta)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	list := func(v []int) []any {
		o := make([]any, len(v))
		for i, x := range v {
			o[i] = float64(x)
		}
		return o
	}
	ulist := func(v []uint64) ([]any, error) {
		o := make([]any, len(v))
		for i, x := range v {
			if x >= 1<<53 {
				return nil, fmt.Errorf("%d does not fit a config's number", x)
			}
			o[i] = float64(x)
		}
		return o, nil
	}
	one := func(v []float64, what string) (float64, error) {
		for _, x := range v[:c.Layers] {
			if x != v[0] {
				return 0, fmt.Errorf("%s differs by layer (%v): the description reads one for the model", what, v[:c.Layers])
			}
		}
		return v[0], nil
	}
	clamp, err := one(c.ClampExpert, "swiglu_clamp_exp")
	if err != nil {
		return nil, nil, nil, nil, err
	}
	shared, err := one(c.ClampShared, "swiglu_clamp_shexp")
	if err != nil {
		return nil, nil, nil, nil, err
	}
	cfg = Config{
		"model_type": "deepseek_v41", "tie_word_embeddings": false,
		"hidden_size": float64(c.Hidden), "num_hidden_layers": float64(c.Layers), "vocab_size": float64(c.Vocab),
		"max_position_embeddings": float64(c.Context), "rms_norm_eps": c.NormEps,
		"num_attention_heads": float64(c.Heads), "num_key_value_heads": 1.0, "head_dim": float64(c.HeadDim),
		"qk_rope_head_dim": float64(c.Rope), "rope_theta": c.RopeBase, "sliding_window": float64(c.Window),
		"q_lora_rank": float64(c.QRank), "o_groups": float64(c.OutGroups), "o_lora_rank": float64(c.OutRank),
		"hc_mult": float64(c.Streams), "hc_sinkhorn_iters": float64(c.Sinkhorn), "hc_eps": c.HCEps,
		"num_hash_layers": 0.0,
		"compress_ratios": list(c.Ratio[:c.Layers]), "kv_source_layer_ids": list(c.KVSource), "index_source_layer_ids": list(c.IndexSource),
		"index_n_heads": float64(c.IndexHeads), "index_head_dim": float64(c.IndexDim), "index_topk": float64(c.TopK),
		"compress_rope_theta": c.CompressRopeBase,
		"compress_rope_scaling": map[string]any{"type": "yarn", "factor": c.YarnFactor,
			"original_max_position_embeddings": float64(c.YarnContext), "beta_fast": c.YarnBetaFast, "beta_slow": c.YarnBetaSlow},
		"n_routed_experts": float64(c.Experts), "num_experts_per_tok": float64(c.ExpertsUsed), "n_shared_experts": 1.0,
		"moe_intermediate_size": float64(c.ExpertFF), "routed_scaling_factor": c.ExpertScale, "norm_topk_prob": c.ExpertNorm,
		"scoring_func": "sqrtsoftplus", "swiglu_limit": clamp,
	}
	if shared != clamp { // llama.cpp's key, which the publisher's config has not
		cfg["swiglu_limit_shared"] = shared
	}
	if c.CandSource >= 0 {
		cfg["candidate_source_layer_id"] = float64(c.CandSource)
		cfg["candidate_topk_blocks"] = float64(c.CandBlocks)
		cfg["candidate_block_size"] = float64(c.CandBlock)
	}
	if len(c.LookupLayers) > 0 {
		cfg["engram_layer_ids"] = list(c.LookupLayers)
		cfg["engram_max_ngram_size"] = float64(c.NGram)
		cfg["engram_n_heads"] = float64(c.PerNGram)
		cfg["engram_head_dim"] = float64(c.LookupDim)
		cfg["engram_pad_token_id"] = float64(c.Pad)
		for key, v := range map[string][]uint64{"engram_head_vocab_sizes": c.Primes, "engram_head_offsets": c.Offsets, "engram_multipliers": c.Multiplier} {
			if cfg[key], err = ulist(v); err != nil {
				return nil, nil, nil, nil, fmt.Errorf("%s: %w", key, err)
			}
		}
		tm := make([]any, len(c.TokenMap))
		for i, t := range c.TokenMap {
			tm[i] = float64(t)
		}
		cfg["engram_token_map"] = tm
	}

	out, names = map[string][]int{}, map[string]string{}
	for name, shape := range shapes {
		to, ok := ggufName(name)
		if !ok {
			if _, skip := c.Unread()[name]; skip {
				unread = append(unread, name)
				continue
			}
			// Kept under its own name: Infer names it as a tensor no block
			// claims when it is in the stack, and it is not otherwise.
			to = name
		}
		rev := make([]int, len(shape))
		for i, d := range shape {
			rev[len(shape)-1-i] = d
		}
		out[to], names[name] = rev, to
	}
	return cfg, out, names, unread, nil
}

var ggufLayer = regexp.MustCompile(`^blk\.(\d+)\.(.+)$`)

// ggufTop and ggufInLayer are llama.cpp's tensor names for "deepseek41" and
// the names the description reads them by.
var ggufTop = map[string]string{
	"token_embd.weight":           "model.embed_tokens.weight",
	"output_norm.weight":          "model.norm.weight",
	"output.weight":               "lm_head.weight",
	"per_layer_token_embd.weight": "model.engram_table.weight",
}

var ggufInLayer = map[string]string{
	"attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
	"attn_q_a.weight": "self_attn.wq_a.weight", "attn_q_a_norm.weight": "self_attn.q_norm.weight", "attn_q_b.weight": "self_attn.wq_b.weight",
	"attn_kv.weight": "self_attn.wkv.weight", "attn_kv_a_norm.weight": "self_attn.kv_norm.weight",
	"attn_output_a.weight": "self_attn.wo_a.weight", "attn_output_b.weight": "self_attn.wo_b.weight", "attn_sinks.weight": "self_attn.attn_sink",
	"attn_compressor_kv.weight": "self_attn.compressor.wkv.weight", "attn_compressor_gate.weight": "self_attn.compressor.wgate.weight",
	"attn_compressor_norm.weight": "self_attn.compressor.norm.weight",
	"indexer.attn_k.weight":       "self_attn.indexer.wk.weight", "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
	"indexer.attn_q_b.weight": "self_attn.indexer.wq_b.weight", "indexer.proj.weight": "self_attn.indexer.weights_proj.weight",
	"hc_attn_fn.weight": "attn_hyper_connection.fn", "hc_attn_base.weight": "attn_hyper_connection.base", "hc_attn_scale.weight": "attn_hyper_connection.scale",
	"hc_ffn_fn.weight": "mlp_hyper_connection.fn", "hc_ffn_base.weight": "mlp_hyper_connection.base", "hc_ffn_scale.weight": "mlp_hyper_connection.scale",
	"engram_kv.weight": "engram.wkv.weight", "engram_gate.weight": "engram.gate",
	"ffn_gate_inp.weight": "mlp.gate.weight", "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
	"ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight", "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight", "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
	"ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight", "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight", "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
}

func ggufName(name string) (string, bool) {
	if to, ok := ggufTop[name]; ok {
		return to, true
	}
	if m := ggufLayer.FindStringSubmatch(name); m != nil {
		if to, ok := ggufInLayer[m[2]]; ok {
			return "model.layers." + m[1] + "." + to, true
		}
		return "model.layers." + m[1] + "." + m[2], false
	}
	return "", false
}

// InferGGUF is a model's description from a GGUF's metadata and tensor
// shapes: FromGGUF, then Infer. The description's Renames map each of the
// GGUF's tensors to the name the description reads it by; unread are the
// tensors it carries that the text model does not read.
func InferGGUF(meta map[string]any, shapes map[string][]int) (m Model, cfg Config, unread []string, err error) {
	cfg, translated, names, unread, err := FromGGUF(meta, shapes)
	if err != nil {
		return Model{}, nil, nil, err
	}
	if u := cfg.Unread(); len(u) > 0 {
		return Model{}, nil, nil, fmt.Errorf("config keys no block reads: %v", u)
	}
	if m, err = Infer(cfg, translated); err != nil {
		return Model{}, nil, nil, err
	}
	// Every tensor of the file is a block's, or one named as unread.
	have := make([]string, 0, len(translated))
	for n := range translated {
		have = append(have, n)
	}
	if missing, unclaimed := m.Check(have); len(missing)+len(unclaimed) > 0 {
		return Model{}, nil, nil, fmt.Errorf("the file's tensors are not the description's: missing %v, unclaimed %v", first(missing), first(unclaimed))
	}
	if m.Renames == nil {
		m.Renames = map[string]string{}
	}
	for from, to := range names {
		if from != to {
			m.Renames[from] = to
		}
	}
	return m, cfg, unread, nil
}

// OpenGGUF opens a GGUF (the first file of a split one) as a described
// model: its description, its config, and its tensors as the checkpoint
// the loaders read, each under the name the description reads it by, none
// read yet. A quantized tensor's dtype is "GGUF/" and its type
// (gguf.TypeOf), its bytes the packed blocks. Close the checkpoint.
func OpenGGUF(path string) (Model, Config, *safetensors.File, error) {
	set, err := gguf.OpenSet(path)
	if err != nil {
		return Model{}, nil, nil, err
	}
	defer set.Close() // the checkpoint has its own handles
	shapes := map[string][]int{}
	for _, n := range set.TensorNames() {
		_, _, shape, err := set.Info(n)
		if err != nil {
			return Model{}, nil, nil, err
		}
		shapes[n] = shape
	}
	m, cfg, _, err := InferGGUF(set.Metadata(), shapes)
	if err != nil {
		return Model{}, nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	st, err := set.Checkpoint()
	if err != nil {
		return Model{}, nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	st.Rename(m.Renames)
	return m, cfg, st, nil
}
