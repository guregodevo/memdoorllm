package blocks

import (
	"fmt"
	"sort"
)

// A config key a block reads, or one that changes nothing in the forward,
// and the values the library runs. A key not here may change the math
// without changing a tensor (Granite's residual_multiplier, SmolLM3's
// no_rope_layers): a described model that has one is refused, naming it,
// until a block reads it.
var configKeys = map[string]func(any) bool{
	// The sizes the blocks read.
	"hidden_size": nil, "intermediate_size": nil, "num_attention_heads": nil, "num_hidden_layers": nil,
	"num_key_value_heads": nil, "head_dim": nil, "vocab_size": nil, "rms_norm_eps": nil, "rope_theta": nil,
	"tie_word_embeddings": nil, "max_position_embeddings": nil,
	// MLX's quantization, read by the loader.
	"quantization": nil, "quantization_config": nil,
	// Biases: the tensors say whether a block has them.
	"attention_bias": nil, "use_bias": nil, "mlp_bias": nil,
	// Nothing in the forward.
	"architectures": nil, "auto_map": nil, "model_type": nil, "bos_token_id": nil, "eos_token_id": nil, "pad_token_id": nil,
	"torch_dtype": nil, "dtype": nil, "transformers_version": nil, "use_cache": nil, "initializer_range": nil,
	"attention_dropout": nil, "_name_or_path": nil, "text_config": nil,
	// transformers' record of how it ran (Apriel's), and the label a
	// training loss skips.
	"_attn_implementation_autoset": nil, "ignore_index": nil,
	// Read by the blocks (blocks.Infer): the activation, the attention's
	// scale, the windows and their RoPE base.
	"hidden_activation": func(v any) bool { return knownAct(v) }, "query_pre_attn_scalar": nil,
	"sliding_window": nil, "sliding_window_pattern": nil, "layer_types": nil, "rope_local_base_freq": nil,
	"cache_implementation": nil, // how transformers keeps the windows: nothing in the forward
	// Read by the blocks: layers without RoPE (SmolLM3), Granite's scales,
	// longrope's original length.
	"no_rope_layers": nil, "no_rope_layer_interval": nil, "layer_rope_theta": nil,
	"embedding_multiplier": nil, "attention_multiplier": nil, "residual_multiplier": nil, "logits_scaling": nil,
	"original_max_position_embeddings": nil,
	// LFM2's names. Sizes the tensors give: the short convolution's
	// (conv_L_cache checked against its weight), the MLP's, which layers
	// attend; epsilons the blocks read; initializations, nothing in a
	// forward. Those that would change it are read at the value that does
	// not.
	"norm_eps": nil, "block_norm_eps": nil, "conv_L_cache": nil, "conv_bias": nil, "conv_dim": nil, "conv_dim_out": nil,
	"block_dim": nil, "block_ff_dim": nil, "block_multiple_of": nil, "block_ffn_dim_multiplier": nil,
	"block_auto_adjust_ff_dim": nil, "full_attn_idxs": nil,
	"block_mlp_init_scale": nil, "block_out_init_scale": nil, "block_use_xavier_init": nil, "conv_use_xavier_init": nil,
	"block_use_swiglu": func(v any) bool { return v == true },
	"num_heads":        nil, // num_attention_heads again (Infer checks it)
	// LFM2's spellings of rope_theta and tie_word_embeddings (Infer checks
	// each against its twin or the tensors).
	"theta": nil, "tie_embedding": nil,
	"use_pos_enc": func(v any) bool { return v == true },
	// Mamba-2's (Granite 4.0-H's names): sizes the tensors give and the
	// block checks, the groups it reads; how a prompt is chunked, nothing
	// in the values. Experts: their sizes and routing (Model.experts).
	"mamba_n_heads": nil, "mamba_d_head": nil, "mamba_d_state": nil, "mamba_d_conv": nil, "mamba_n_groups": nil,
	"mamba_expand": nil, "mamba_chunk_size": nil, "mamba_conv_bias": nil, "mamba_proj_bias": nil,
	// Nemotron-H's names for the same, its layers' kinds (Infer checks
	// them), its MLPs' activation (read), and how its training began.
	"mamba_num_heads": nil, "mamba_head_dim": nil, "ssm_state_size": nil, "conv_kernel": nil, "n_groups": nil,
	"mamba_num_groups": nil, "mamba_state_dim": nil, "num_query_groups": nil,
	"expand": nil, "chunk_size": nil, "use_conv_bias": nil, "mamba_hidden_act": nil, "mlp_hidden_act": nil,
	"hybrid_override_pattern": nil, "moe_shared_expert_intermediate_size": nil, "use_mamba_kernels": nil,
	"layers_block_type":         nil, // the pattern as names (Infer checks it)
	"mtp_layers_block_type":     nil, // layers that predict further tokens, not in the stack
	"moe_latent_size":           func(v any) bool { return v == nil },
	"moe_shared_expert_overlap": nil, // the shared expert run beside the routed ones: the same sum
	"time_step_floor":           nil, "time_step_min": nil, "time_step_max": nil, "time_step_rank": nil, "rescale_prenorm_residual": nil,
	"layer_norm_epsilon":    nil, // the norms' epsilon again (Infer checks it)
	"mamba_ssm_cache_dtype": nil, // the states, kept in f32 here whatever it says
	"residual_in_fp32":      func(v any) bool { return v == nil || v == false },
	"init_method":           nil, "position_embedding_type": nil, "shared_intermediate_size": nil,
	"normalization_function": func(v any) bool { return v == "rmsnorm" },
	"num_local_experts":      nil, "num_experts_per_tok": nil, "num_experts": nil, "n_routed_experts": nil, "norm_topk_prob": nil,
	"output_router_logits": nil, "router_aux_loss_coef": nil, "router_jitter_noise": nil,
	"clip_qkv": func(v any) bool { return v == nil },
	// Read by the blocks: LayerNorm's epsilon, RoPE's share of a head.
	"layer_norm_eps": nil, "partial_rotary_factor": nil,
	"use_qkv_bias": nil, // the tensors say
	// Read only at these values: a residual of its own for attention and
	// the MLP (GPT-NeoX's parallel), a LayerNorm over q and k a head.
	"use_parallel_residual": func(v any) bool { return v == false },
	"qk_layernorm":          func(v any) bool { return v == false },
	// What every transformers config of a time wrote: generation's and
	// serialization's defaults, nothing in a forward. Those that would
	// change it are read at the value that does not.
	"add_cross_attention": func(v any) bool { return v == false }, "is_encoder_decoder": func(v any) bool { return v == false },
	"is_decoder": nil, "tie_encoder_decoder": func(v any) bool { return v == false },
	"pruned_heads":            func(v any) bool { m, ok := v.(map[string]any); return v == nil || ok && len(m) == 0 },
	"chunk_size_feed_forward": nil, "cross_attention_hidden_size": nil, "decoder_start_token_id": nil, "sep_token_id": nil,
	"id2label": nil, "label2id": nil, "problem_type": nil, "finetuning_task": nil, "prefix": nil, "task_specific_params": nil,
	"tokenizer_class": nil, "output_attentions": nil, "output_hidden_states": nil, "output_scores": nil, "return_dict": nil,
	"return_dict_in_generate": nil, "torchscript": nil, "tf_legacy_loss": nil, "use_bfloat16": nil,
	"bad_words_ids": nil, "begin_suppress_tokens": nil, "suppress_tokens": nil, "diversity_penalty": nil, "do_sample": nil,
	"early_stopping": nil, "encoder_no_repeat_ngram_size": nil, "no_repeat_ngram_size": nil, "exponential_decay_length_penalty": nil,
	"forced_bos_token_id": nil, "forced_eos_token_id": nil, "length_penalty": nil, "max_length": nil, "min_length": nil,
	"num_beam_groups": nil, "num_beams": nil, "num_return_sequences": nil, "remove_invalid_values": nil, "repetition_penalty": nil,
	"temperature": nil, "top_k": nil, "top_p": nil, "typical_p": nil,
	"hidden_dropout": nil,
	// Dropouts: nothing at inference.
	"embd_pdrop": nil, "resid_pdrop": nil, "attention_probs_dropout_prob": nil, "hidden_dropout_prob": nil,
	// Read only at these values.
	"hidden_act": func(v any) bool { return knownAct(v) },
	"rope_scaling": func(v any) bool {
		// mrope: the text's three position streams are one, plain RoPE.
		return v == nil || ropeType(v) == "llama3" || ropeType(v) == "linear" || ropeType(v) == "longrope" ||
			ropeType(v) == "mrope" || ropeType(v) == "default" || ropeType(v) == "yarn" || ropeType(v) == "dynamic" ||
			ropeType(v) == "proportional" && proportionalPlain(v)
	},
	// Cohere's: logit_scale, a parallel block, embeddings shared with the
	// head (tie_word_embeddings says it), windows by sliding_window_pattern.
	"logit_scale": nil, "use_parallel_block": nil, "use_embedding_sharing": nil, "use_parallel_embedding": nil,
	"layer_switch": nil, "order_of_interleaved_layers": nil,
	"use_gated_activation": func(v any) bool { return v == true },
	"rotary_pct":           func(v any) bool { return v == 1.0 },
	// Hunyuan's: one expert, no shared keys across layers, no latent
	// attention; q and k norms as its tensors say; its special tokens.
	"use_cla": func(v any) bool { return v == false }, "cla_share_factor": nil,
	"use_mla":                 func(v any) bool { return v == nil || v == false },
	"use_mixed_mlp_moe":       func(v any) bool { return v == nil || v == false },
	"use_rotary_pos_emb":      func(v any) bool { return v == true },
	"norm_type":               func(v any) bool { return v == "rms" },
	"add_classification_head": func(v any) bool { return v == nil || v == false },
	"attention_head_dim":      nil, "use_qk_norm": nil, "class_num": nil, "dense_list": nil, "im_end_id": nil,
	"im_newline_id": nil, "im_start_id": nil, "mask_init_id": nil, "org_vocab_size": nil, "pad_id": nil,
	"pool_type": nil, "text_end_id": nil, "text_start_id": nil,
	// A multimodal checkpoint's other side: the vision tower and its
	// tokens, which a text conversation does not run.
	"vision_config": nil, "audio_config": nil, "image_token_id": nil, "image_token_index": nil, "video_token_id": nil,
	"vision_start_token_id": nil, "vision_end_token_id": nil, "vision_token_id": nil, "mm_tokens_per_image": nil,
	"boi_token_index": nil, "eoi_token_index": nil, "spatial_merge_size": nil, "projector_hidden_act": nil,
	"projector_hidden_size": nil, "out_hidden_size": nil, // Muse Glimmer 1.5's image projector
	"multimodal_projector_bias": nil, "vision_feature_layer": nil, "vision_feature_select_strategy": nil,
	"image_seq_length": nil, "vision_soft_tokens_per_image": nil,
	// Sampling defaults some configs carry (as generation_config.json).
	"generation_config": nil,
	// Every token attends to those before it only.
	// "vision": an image's tokens see each other; a text's run causal.
	"use_bidirectional_attention": func(v any) bool { return v == nil || v == false || v == "vision" },
	// Gemma 4's: its global layers' heads (Infer reads their widths from
	// the tensors and checks these), values from the keys there.
	"global_head_dim": nil, "num_global_key_value_heads": nil, "attention_k_eq_v": nil,
	// Layers reading another's keys and values, and the per-layer inputs
	// of the small models (Gemma 3n's, read by Model.streams).
	"num_kv_shared_layers":        nil,
	"hidden_size_per_layer_input": nil,
	"vocab_size_per_layer_input":  nil,
	"use_double_wide_mlp":         nil, // the shared layers' MLPs twice as wide: their tensors say it
	// Gemma 3n's parallel streams (read by Model.streams; the learning
	// rate's multiplier trains), its low-rank branch's width (checked
	// against the tensors), its sparse MLP gates, and its audio tower's
	// tokens.
	"altup_num_inputs": nil, "altup_active_idx": nil, "altup_coef_clip": nil, "altup_correct_scale": nil,
	"altup_lr_multiplier": nil, "laurel_rank": nil, "activation_sparsity_pattern": nil,
	"audio_soft_tokens_per_image": nil,
	"enable_moe_block":            nil, // checked against the tensors (Infer)
	"top_k_experts":               nil,
	"expert_intermediate_size":    nil,
	"audio_token_id":              nil, "boa_token_id": nil, "eoa_token_id": nil, "eoa_token_index": nil, "boi_token_id": nil, "eoi_token_id": nil,
	"attention_out_bias": func(v any) bool { return v == nil || v == false },
	"eod_token_id":       nil, "num_logits_to_keep": nil, "residual_dropout": nil,
	// Mamba's step clamp: read only as none, [0, no limit] (null, or
	// Python's Infinity: hfconfig.Finite).
	"time_step_limit": func(v any) bool {
		l, ok := v.([]any)
		if v == nil {
			return true
		}
		if !ok || len(l) != 2 || l[0] != 0.0 {
			return false
		}
		hi, _ := l[1].(float64)
		return l[1] == nil || hi >= 1e300
	},
	// transformers 5's RoPE: read as the transformers 4 keys hfconfig
	// writes from it.
	"rope_parameters": nil,
	// The norms of the mixer's and the feed-forward block's outputs, which
	// Infer checks against the tensors.
	"use_sandwich_norm": nil,
	// Phi-4-mini's: every layer full attention, no interpolation, no head
	// bias (its tensors say); InternLM3's biases, which its tensors say.
	"full_attn_mod":      func(v any) bool { return v == 1.0 },
	"interpolate_factor": func(v any) bool { return v == 1.0 },
	"lm_head_bias":       func(v any) bool { return v == false },
	"bias":               nil, "qkv_bias": nil,
	// Apertus's: no norm after the blocks; q and k norms as its tensors say.
	"post_norm": func(v any) bool { return v == false }, "qk_norm": nil,
	// The shared expert's width: its tensors' (GatedSharedExpert), none
	// in Qwen3-Coder-30B-A3B.
	"shared_expert_intermediate_size": nil,
	// Qwen4's streams, n-gram embeddings and indexers (Model.hyper). The
	// n-gram tables' rows are their tensors' (ngram_vocab_size_base and
	// the multiple they were rounded to); split_ngram_parts is how
	// training split the tables, nothing in the forward; mtp sizes the
	// multi-token head, which the text stack does not read.
	"hc_count": nil, "hc_lowrank": nil,
	"ngram_size": nil, "heads_per_ngram": nil, "ple_embed_dim": nil, "ple_layer_ids": nil, "ple_conv_kernel_size": nil, "seed": nil,
	"ngram_vocab_size_base": nil, "make_ngram_vocab_size_divisible_by": nil, "split_ngram_parts": nil, "mtp": nil,
	"indexer_n_heads": nil, "indexer_kv_heads": nil, "indexer_head_dim": nil, "indexer_budget": nil, "indexer_compress_ratio": nil,
	"use_sliding_window": func(v any) bool { return v == false },
	"max_window_layers":  nil, // read only with use_sliding_window
	// Gemma 2's caps on the attention's scores and the logits.
	"attn_logit_softcapping": nil, "final_logit_softcapping": nil,
	// Muse Glimmer's (its MLX conversion's names): q and k normed by their
	// RMS with no weight and q·k scaled by qk_scale_factor/head_dim; the
	// logits times output_multiplier, then capped at output_soft_cap_temp;
	// the epsilon of the norms after the blocks (Infer reads them). RoPE on
	// halves, the self-check's first reading (the other, adjacent pairs, is
	// refused until read). The conversion's record of itself: the module
	// MLX runs and its format, nothing in the forward.
	"qk_scale_factor": nil, "output_multiplier": nil, "output_soft_cap_temp": nil, "post_norm_eps": nil,
	"rope_is_neox_style": func(v any) bool { return v == true },
	"model_file":         nil, "muse_glimmer_mlx_format": nil,
	"sliding_window_size": nil, // sliding_window again (Infer checks it)
	// Routed experts' keys Infer reads (scoring, selection bias, scale,
	// groups) or whose widths the tensors give.
	"scoring_func": nil, "use_expert_bias": nil, "routed_scaling_factor": nil, "n_group": nil, "topk_group": nil,
	// AFMoE's and Ling's spellings of them (Infer checks each against its
	// twin); the shared experts' count and the dense layers the tensors
	// give; mup's embedding scale the engine's self-check measures; the
	// router's precision, the grouped matmul and the balance loss are how
	// it trains or runs, not what it computes.
	"score_func": nil, "score_function": nil, "route_norm": nil, "route_scale": nil, "num_expert_groups": nil,
	"num_limited_groups": nil, "moe_router_enable_expert_bias": nil, "num_shared_experts": nil, "mup_enabled": nil,
	"global_attn_every_n_layers": nil, "load_balance_coeff": nil, "use_grouped_mm": nil, "router_dtype": nil,
	"embedding_dropout": func(v any) bool { return v == nil || v == 0.0 }, "output_dropout": func(v any) bool { return v == nil || v == 0.0 },
	"use_rmsnorm":           func(v any) bool { return v == nil || v == true },
	"topk_method":           func(v any) bool { return v == nil || v == "noaux_tc" || v == "greedy" },
	"moe_intermediate_size": nil, "n_shared_experts": nil, "num_dense_layers": nil, "first_k_dense_replace": nil,
	"moe_layer_freq": func(v any) bool { return v == nil || v == 1.0 },
	"swiglu_limit":   nil, "experts_per_token": nil,
	// A training-time auxiliary balance loss (published beside the MoE
	// routing): nothing in the forward.
	"aux_loss_alpha": nil, "seq_aux": nil,
	// ERNIE 4.5's spellings: moe_num_experts, moe_k and moe_gate_act Infer
	// reads; which layers have experts and the shared experts' count the
	// tensors give; moe_use_aux_free is the selection bias (a checkpoint
	// may drop it: MLX's does); the rest train.
	"moe_num_experts": nil, "moe_k": nil, "moe_gate_act": nil, "moe_num_shared_experts": nil,
	"moe_layer_start_index": nil, "moe_layer_end_index": nil, "moe_layer_interval": nil,
	"moe_use_aux_free": nil, "moe_norm_min": nil, // the renormalization's floor on the weights' sum
	"moe_capacity": nil, "multi_token_pred_lambda": nil,
	// A latent attention's widths (Infer's mla).
	"kv_lora_rank": nil, "q_lora_rank": nil, "qk_nope_head_dim": nil, "qk_rope_head_dim": nil, "v_head_dim": nil, "qk_head_dim": nil,
	// Which layers have experts (Qwen3-MoE's): the tensors say it.
	"decoder_sparse_step": nil, "mlp_only_layers": nil,
	"mlp_layer_types":          nil, // "dense" or "sparse" a layer: Infer checks it against the tensors
	"rope_interleave":          nil, // the RoPE layout, which the engine's self-check measures
	"num_nextn_predict_layers": nil, // layers that predict further tokens, not in the stack
	"initial_context_length":   nil, // the window before YaRN (rope_scaling's original_max_position_embeddings)
	// Llama's tensor-parallel emulation in training: the same products
	// summed in slices, the same forward.
	"pretraining_tp": nil,
	// A gated delta net's widths and window (Qwen3.5's, Qwen3.8's), read by
	// Infer; its states in f32, whatever mamba_ssm_dtype says; its output
	// normed under a SiLU gate.
	"linear_num_key_heads": nil, "linear_num_value_heads": nil, "linear_key_head_dim": nil,
	"linear_value_head_dim": nil, "linear_conv_kernel_dim": nil, "mamba_ssm_dtype": nil,
	"output_gate_type": func(v any) bool { return v == "swish" || v == "silu" || v == "sigmoid" },
	// Which layers attend: layer_types says it a layer, which Infer checks
	// against the tensors; the attention's sigmoid gate is a GatedAttention
	// when q_proj gives twice the heads.
	"full_attention_interval": nil, "attn_output_gate": nil,
	// Layers that predict further tokens, not in the stack, and a vision
	// tower the text stack does not read.
	"mtp_num_hidden_layers": nil, "mtp_use_dedicated_embeddings": nil, "language_model_only": nil,
}

// knownAct: an activation an MLP block runs (blocks.activation).
func knownAct(v any) bool {
	switch v {
	case "silu", "swish", "gelu_pytorch_tanh", "gelu_new", "gelu_fast", "xielu":
		return true
	}
	return false
}

// proportionalPlain: a proportional RoPE at factor 1 (Gemma 4's global
// layers), what Layer.RopeProportional runs.
func proportionalPlain(v any) bool {
	m, _ := v.(map[string]any)
	for k, x := range m {
		switch k {
		case "rope_type", "type", "partial_rotary_factor":
		case "factor":
			if x != 1.0 {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func ropeType(v any) string {
	m, _ := v.(map[string]any)
	if t, ok := m["rope_type"].(string); ok {
		return t
	}
	t, _ := m["type"].(string)
	return t
}

// Unread is the config's keys no block reads, or reads at another value,
// sorted: empty when the library runs what the config says.
func (c Config) Unread() []string {
	var out []string
	for k, v := range c {
		ok, known := configKeys[k]
		if !known {
			out = append(out, k)
		} else if ok != nil && !ok(v) {
			out = append(out, fmt.Sprintf("%s=%v", k, v))
		}
	}
	sort.Strings(out)
	return out
}
