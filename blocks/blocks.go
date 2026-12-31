// Package blocks describes a model as what it is made of: an embedding,
// layers of blocks, a final norm and a head, each block a kind from a
// library written once and a tensor path in the checkpoint. A family's
// description is data, made from its config.json; the loaders, the cache
// sizes (rule 7) and the checks read it, so a model that differs only in
// its config or its tensor names needs a description and no code.
//
// Each kind declares what it holds for a conversation: bytes a token
// (keys and values) and bytes a conversation (a recurrent state), from the
// dimensions in Dims. One place computes them for the fit, the budget and
// the estimate.
package blocks

import (
	"fmt"
	"sort"
	"strings"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// Kind is a block of the library.
type Kind string

const (
	// RMSNorm: a weight over the hidden width.
	RMSNorm Kind = "rms_norm"
	// LayerNorm: the mean taken out, then a weight and a bias over the
	// hidden width (StableLM's): a norm with a bias tensor, or any norm of
	// a config that gives layer_norm_eps and no rms_norm_eps.
	LayerNorm Kind = "layer_norm"
	// Embedding: a token's row of a [vocab, hidden] table.
	Embedding Kind = "embedding"
	// Linear: one projection, as the head.
	Linear Kind = "linear"
	// MLP: gate, up and down projections, the model's activation (Act) on
	// the gate.
	MLP Kind = "mlp"
	// Attention: softmax attention over cached keys and values, grouped
	// query heads, RoPE; q and k normed when the checkpoint has the norms
	// (Qwen3), biases when it has them (Qwen2).
	Attention Kind = "attention"
	// FusedAttention: Attention whose q, k and v are one projection,
	// qkv_proj, its rows q's then k's then v's (Phi-3).
	FusedAttention Kind = "fused_attention"
	// SharedAttention: Attention whose keys and values are an earlier
	// layer's (Layer.KVShared): its queries and output projection only,
	// and any keys' and values' projections the checkpoint keeps unread
	// (Gemma 3n's keeps them, MLX's Gemma 4 E2B and E4B drop them).
	SharedAttention Kind = "shared_attention"
	// FusedMLP: MLP whose gate and up are one projection, gate_up_proj,
	// its rows the gate's then up's (Phi-3).
	FusedMLP Kind = "fused_mlp"
	// PlainMLP: an MLP with no gate, down(act(up(x))) (Nemotron-H's, its
	// activation relu²).
	PlainMLP Kind = "plain_mlp"
	// GatedAttention: softmax attention whose q_proj also gives a sigmoid
	// gate on the output, each head's query and gate side by side; q and k
	// normed, RoPE on part of the head (Qwen3.5), or normed with no weight
	// (Muse Glimmer, Model.QKNormPlain). Keys and values cached a token.
	GatedAttention Kind = "gated_attention"
	// GatedDeltaNet: a depthwise causal convolution then the gated delta
	// rule's recurrence (Qwen3.5's linear attention). A conversation holds
	// the convolution's last kernel-1 inputs and the state, whatever its
	// length.
	GatedDeltaNet Kind = "gated_delta_net"
	// ShortConv: a gated short convolution (LFM2's): in_proj gives B, C
	// and x; C * conv(B * x) through out_proj, the convolution depthwise
	// and causal over the last few rows. A conversation keeps the
	// convolution's tail, whatever its length.
	ShortConv Kind = "short_conv"
	// Mamba2: Mamba-2's mixer. in_proj gives a gate, the convolution's
	// input and each head's step; the convolution gives x, B and C; a
	// selective scan runs each head's state over the rows; D·x is added;
	// the result gated by SiLU, normed, through out_proj. A conversation
	// keeps the convolution's tail and the heads' states.
	Mamba2 Kind = "mamba2"
	// RoutedExperts: a router (gate) scores the experts for each token;
	// the top few SwiGLU experts run, their outputs weighted by the
	// router's softmax (renormalized over the chosen ones or not) and
	// added. The experts' projections are stacked [experts, …].
	RoutedExperts Kind = "routed_experts"
	// MLAttention: multi-head latent attention (DeepSeek's, GLM-4.7-Flash's).
	// A token's keys and values come from one latent (kv_a_proj_with_mqa:
	// the latent, normed by kv_a_layernorm, and one rotated key shared by
	// the heads); each head's key is its unrotated part from the latent
	// (embed_q, or kv_b_proj's first rows a head) and the shared rotated
	// one, its value from the latent (unembed_out, or kv_b_proj's other
	// rows). Queries come through a rank (q_a_proj, q_a_layernorm,
	// q_b_proj) or q_proj. Cached as attention's keys and values, a head
	// nope+rope wide.
	MLAttention Kind = "mla_attention"
	// LayerScalar is a layer's one learned number its output, residual
	// and all, is multiplied by (Gemma 4's layer_scalar), at the layer's
	// path.
	LayerScalar Kind = "layer_scalar"
	// Router scores the experts of a StackedExperts block beside it, from
	// the layer's stream (Gemma 4's router): an RMS norm with no weight,
	// times its scale and hidden^-0.5 when it has a scale (transformers'
	// Gemma4TextRouter), through proj; the softmax's top K, renormalized
	// as the model's experts are (NormTopk), times per_expert_scale at
	// the chosen ones when it has one.
	Router Kind = "router"
	// StackedExperts are experts without their own router, stacked
	// [experts, …] a projection under switch_glu: a Router beside them
	// picks and weighs them.
	StackedExperts Kind = "stacked_experts"
	// Laurel is a low-rank branch beside the mixer (Gemma 3n's laurel): of
	// the input norm's output h, h + post_laurel_norm(linear_right(
	// linear_left(h))), added to the stream after the mixer's output, the
	// sum times 1/√2.
	Laurel Kind = "laurel"
	// AltUp is a layer's share of the model's parallel streams
	// (Model.AltUpStreams, Gemma 3n's altup): before the layer, a router
	// (router_norm, times 1/hidden, modality_router, tanh) reads the first
	// stream and weighs prediction_coefs's mixing of every stream into
	// each; the layer runs on the first; after it, the router reads the
	// layer's output, and each stream gets the output's change from the
	// first's prediction times correction_coefs's weight plus one. The
	// first stream, times correct_output_scale, feeds the layer's
	// PerLayerGate.
	AltUp Kind = "altup"
	// PerLayerGate is a layer's per-layer input (Model.PerLayer, Gemma
	// 3n's), at the layer's path: gelu(per_layer_input_gate(first
	// stream)) times the layer's input, through per_layer_projection and
	// post_per_layer_input_norm, added to every stream but the first.
	PerLayerGate Kind = "per_layer_gate"
	// HyperConnection reads a model's parallel streams (Model.HC) as one
	// mix for a block and, in a layer, adds the block's output back to
	// each (Qwen4's hyper-connections): an RMS norm over each stream
	// (hc_norm), a low-rank projection of it scaled by 1/streams
	// (input_mix_weight_down), whose first HCLowRank values through SiLU
	// and input_mix_weight_up weigh each stream's every value by their
	// sigmoid, the mean over the streams the mix; a layer's down
	// projection has the streams' inject weights as its last rows, the
	// output added to stream i times twice their sigmoid. The model's last
	// one (Model.HCMixer) only mixes, in the final norm's place.
	HyperConnection Kind = "hyper_connection"
	// NGramEmbedding adds a hashed n-gram embedding to the streams before
	// its layer (Qwen4's ple, Model.NGram): each token's 2..N-grams hashed
	// to a row of each table (ple_embedding.ngram_embedding.i, read on the
	// host), the rows through key_proj and value_proj, each stream gated by
	// the sigmoid of its normed match with the normed key, and a depthwise
	// convolution of Kernel taps N tokens apart (conv1d, norm_conv) added.
	// A conversation keeps its tokens on the host and the convolution's
	// last rows.
	NGramEmbedding Kind = "ngram_embedding"
	// Indexer picks the blocks of keys an attention layer's query reads
	// once the context passes Model.Indexer.Budget (Qwen4's): its own
	// projection (index_qk_proj: Heads queries and one key, normed by
	// q_layernorm and k_layernorm, rotated) scores blocks of Ratio keys'
	// mean. A conversation caches each token's raw key.
	Indexer Kind = "indexer"
	// GatedSharedExpert is an MLP every token runs beside routed experts,
	// its output times the sigmoid of shared_expert_gate's one value
	// (Qwen's shared_expert, at the experts' path).
	GatedSharedExpert Kind = "gated_shared_expert"
)

// Dims are the sizes a block's bytes depend on, from the config.
type Dims struct {
	KVHeads, HeadDim int // attention's cached heads and their width
	// KVBytes is a cached element's bytes: 2 for f16 keys and values.
	KVBytes int
	// The delta net's heads and widths, and its convolution's kernel.
	LinKHeads, LinVHeads, LinKDim, LinVDim, ConvKernel int
	// The short convolution's channels and kernel, from its weight.
	ShortConvDim, ShortConvKernel int
	// Mamba-2's heads, their width, groups, state and kernel.
	MambaHeads, MambaHeadDim, MambaGroups, MambaState, MambaKernel int
	// IndexerDim is an Indexer's key width; NGramTail the rows an
	// NGramEmbedding's convolution keeps ((kernel-1)·N) and HCWidth the
	// streams' width (streams × hidden).
	IndexerDim, NGramTail, HCWidth int
}

// tensors are the tensors a kind owns under its path: names of a
// quantized projection end in .weight (and .scales, .biases).
var tensors = map[Kind][]string{
	// v_proj may be absent: the values are the keys' projection
	// (attention_k_eq_v, Gemma 4's global layers).
	Attention:       {"q_proj.weight", "k_proj.weight", "o_proj.weight"},
	SharedAttention: {"q_proj.weight", "o_proj.weight"},
	LayerScalar:     {"layer_scalar"},
	Router:          {"proj.weight"},
	StackedExperts:  {"switch_glu.up_proj.weight", "switch_glu.down_proj.weight"},
	RMSNorm:         {"weight"},
	LayerNorm:       {"weight"},
	Embedding:       {"weight"},
	Linear:          {"weight"},
	MLP:             {"gate_proj.weight", "up_proj.weight", "down_proj.weight"},
	FusedAttention:  {"qkv_proj.weight", "o_proj.weight"},
	FusedMLP:        {"gate_up_proj.weight", "down_proj.weight"},
	PlainMLP:        {"up_proj.weight", "down_proj.weight"},
	HyperConnection: {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"},
	// The tables are Embedding blocks of their own (Model.Blocks).
	NGramEmbedding:    {"key_proj.weight", "value_proj.weight", "conv1d.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight"},
	Indexer:           {"index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"},
	GatedSharedExpert: {"shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight", "shared_expert_gate.weight"},
	GatedAttention:    {"q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"},
	GatedDeltaNet: {"in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight",
		"conv1d.weight", "dt_bias", "A_log", "norm.weight"},
	ShortConv:     {"in_proj.weight", "conv.weight", "out_proj.weight"},
	Mamba2:        {"in_proj.weight", "conv1d.weight", "dt_bias", "A_log", "D", "norm.weight", "out_proj.weight"},
	RoutedExperts: {"gate.weight", "switch_mlp.up_proj.weight", "switch_mlp.down_proj.weight"},
	MLAttention:   {"kv_a_proj_with_mqa.weight", "kv_a_layernorm.weight", "o_proj.weight"},
	Laurel:        {"linear_left.weight", "linear_right.weight", "post_laurel_norm.weight"},
	AltUp:         {"correct_output_scale", "correction_coefs.weight", "prediction_coefs.weight", "modality_router.weight", "router_norm.weight"},
	PerLayerGate:  {"per_layer_input_gate.weight", "per_layer_projection.weight", "post_per_layer_input_norm.weight"},
}

// optional are the tensors a kind owns when the checkpoint has them.
var optional = map[Kind][]string{
	// sinks: a learned logit a head that its softmax adds to the keys'
	// (gpt-oss), its share dropped; gate_proj: a sigmoid gate on each
	// head's output from the layer's input (AFMoE's).
	Attention:      {"gate_proj.weight", "v_proj.weight", "q_norm.weight", "k_norm.weight", "q_proj.bias", "k_proj.bias", "v_proj.bias", "o_proj.bias", "sinks"},
	FusedAttention: {"q_norm.weight", "k_norm.weight", "qkv_proj.bias"},
	// Qwen3.5's q and k norms; Muse Glimmer's have no weight
	// (Model.QKNormPlain).
	GatedAttention:  {"q_norm.weight", "k_norm.weight"},
	SharedAttention: {"q_norm.weight", "q_proj.bias", "o_proj.bias", "k_proj.weight", "v_proj.weight", "k_norm.weight", "k_proj.bias", "v_proj.bias"},
	LayerNorm:       {"bias"},
	Router:          {"scale", "per_expert_scale"},
	StackedExperts:  {"switch_glu.gate_proj.weight"},
	ShortConv:       {"conv.bias", "in_proj.bias", "out_proj.bias"},
	// xIELU's parameters, one number each (Apertus's act_fn).
	PlainMLP: {"act_fn.alpha_n", "act_fn.alpha_p", "act_fn.beta", "act_fn.eps"},
	Mamba2:   {"conv1d.bias"},
	MLAttention: {"q_a_proj.weight", "q_a_layernorm.weight", "q_b_proj.weight", "q_proj.weight",
		"embed_q.weight", "unembed_out.weight", "kv_b_proj.weight"},
	// A bias on the scores that picks the experts (aux-loss-free routing:
	// the scores are sigmoids), and experts every token runs.
	// The router's bias and each expert's projections' (gpt-oss).
	RoutedExperts: {"gate.e_score_correction_bias", "shared_experts.gate_proj.weight", "shared_experts.up_proj.weight", "shared_experts.down_proj.weight", "shared_experts.gate_up_proj.weight",
		"gate.bias", "switch_mlp.gate_proj.bias", "switch_mlp.up_proj.bias", "switch_mlp.down_proj.bias",
		// No gate: the experts are ungated, down(act(up(x))) (Nemotron-H's).
		"switch_mlp.gate_proj.weight"},
}

// TokenBytes is the bytes the kind caches a token of a conversation.
func (k Kind) TokenBytes(d Dims) int64 {
	if k == Indexer { // a raw key, kept once (qwen.KVCache.UpdateKeys)
		return int64(d.IndexerDim) * int64(d.KVBytes)
	}
	if k.Attends() {
		return 2 * int64(d.KVHeads) * int64(d.HeadDim) * int64(d.KVBytes) // keys and values
	}
	return 0
}

// Attends: the kind is softmax attention over cached keys and values.
func (k Kind) Attends() bool {
	return k == Attention || k == FusedAttention || k == GatedAttention || k == MLAttention || k == SharedAttention || k == RankAttention
}

// StateBytes is the bytes the kind holds for a conversation whatever its
// length: the delta net's convolution tail and its state, f32.
func (k Kind) StateBytes(d Dims) int64 {
	if k == GatedDeltaNet {
		conv := int64(2*d.LinKHeads*d.LinKDim + d.LinVHeads*d.LinVDim)
		tail := int64(d.ConvKernel-1) * conv * 4
		state := int64(d.LinVHeads) * int64(d.LinVDim) * int64(d.LinKDim) * 4
		return tail + state
	}
	if k == Mamba2 { // the tail and the states, f32
		conv := int64(d.MambaHeads*d.MambaHeadDim + 2*d.MambaGroups*d.MambaState)
		return (int64(d.MambaKernel-1)*conv + int64(d.MambaHeads*d.MambaHeadDim*d.MambaState)) * 4
	}
	if k == NGramEmbedding { // the convolution's last rows, f32
		return int64(d.NGramTail) * int64(d.HCWidth) * 4
	}
	if k == ShortConv { // the tail, and a placeholder state a channel
		return int64(d.ShortConvKernel) * int64(d.ShortConvDim) * 4
	}
	return 0
}

// Block is a kind at a tensor path ("model.layers.3.linear_attn").
type Block struct {
	Kind Kind
	Path string
}

// Layer is a decoder layer: a norm, a mixer (attention or a recurrence)
// added to the stream, a norm, a feed-forward block added to the stream.
// The mixer's and the feed-forward block's outputs are normed before they
// are added when MixerOutNorm and FFNOutNorm are there (Kind "" when not:
// Gemma's "sandwich" norms). PostNorm is the norm before the feed-forward
// block, whatever the checkpoint calls it.
type Layer struct {
	InputNorm, Mixer, PostNorm, FFN Block
	MixerOutNorm, FFNOutNorm        Block
	// Window is the most recent keys the layer's attention reads (a
	// sliding window), 0 for all of them.
	Window int
	// RopeBase is the layer's RoPE base when it is not the model's (a
	// windowed layer's rope_local_base_freq), 0 otherwise.
	RopeBase float64
	// NoRope: the layer's attention rotates nothing (SmolLM3's every
	// fourth layer, no_rope_layers).
	NoRope bool
	// HeadDim and KVHeads are the layer's attention heads' width and
	// cached heads when not the model's (Gemma 4's global layers, from
	// their projections' shapes), 0 otherwise.
	HeadDim, KVHeads int
	// KeysAsValues: the layer has no v_proj, its values are k_proj's
	// output before the key norm (attention_k_eq_v).
	KeysAsValues bool
	// RopeProportional is the share of a head RoPE rotates in the layer's
	// proportional RoPE (Gemma 4's global layers): the whole head's halves
	// at the frequencies base^(-2i/head), those past the share none. 0 for
	// the model's RoPE.
	RopeProportional float64
	// RopePartial is the share of a head RoPE rotates when the layer's type
	// names its own (rope_parameters by layer type, its partial_rotary_factor
	// with no RoPE type): its first share at base^(-2i/share), transformers'
	// default RoPE; a port may rotate the whole head's halves as
	// RopeProportional does, which the engine's self-check reads. 0 for the
	// model's RoPE.
	RopePartial float64
	// Scalar is the layer's output multiplier (LayerScalar), Kind "" for
	// none.
	Scalar Block
	// Parallel: the mixer and the feed-forward block both read the input
	// norm's output, and both outputs are added to the stream (Cohere's
	// block): a layer with one norm, PostNorm empty.
	Parallel bool
	// Side is a second feed-forward branch beside FFN (Gemma 4's experts
	// beside its MLP): SideNorm norms the stream for Side, Router reads
	// the stream itself, FFNMidNorm and SideOutNorm norm the two
	// branches' outputs before they are added, and FFNOutNorm the sum.
	// Kind "" for none.
	Side, Router                      Block
	SideNorm, FFNMidNorm, SideOutNorm Block
	// Laurel, AltUp and PerLayer are the layer's Laurel, AltUp and
	// PerLayerGate blocks (Gemma 3n's), Kind "" for none.
	Laurel, AltUp, PerLayer Block
	// KVShared: the layer's attention reads the keys and values layer
	// KVFrom computed for the same tokens, not its own projections'
	// (num_kv_shared_layers: the last layers read those of the last layer
	// of their type before them), its mixer a SharedAttention. Each layer
	// still caches them, so a layer's cache is its own as in any other
	// model.
	KVShared bool
	KVFrom   int
	// ActSparsity: the MLP's gate keeps, of each row, the part above the
	// ActSparsity quantile of a normal distribution of the row's mean and
	// deviation, before its activation (Gemma 3n's
	// activation_sparsity_pattern); 0 for all of it.
	ActSparsity float64
	// MixerHC and FFNHC are the hyper-connections around the mixer and
	// the feed-forward block (Model.HC), in the norms' place; NGram the
	// n-gram embedding added before the layer; Indexer the attention's;
	// Shared a gated shared expert beside routed experts. Kind "" for
	// none.
	MixerHC, FFNHC, NGram, Indexer, Shared Block
	// Ratio, RowsFrom and PickFrom are a RankAttention layer's compressed
	// rows (Model.Rows): Ratio the tokens a row is made of, 0 for a layer
	// that reads its window alone; RowsFrom the layer whose rows it reads
	// and PickFrom the layer whose choice of them, each -1 for none and
	// the layer's own index where it makes or picks them. Compressor is
	// the block that makes the rows, Engram the lookup added to the streams
	// before the layer; Kind "" for none.
	Ratio, RowsFrom, PickFrom int
	Compressor, Engram        Block
}

// PerLayerInputs are a model's per-layer inputs (Gemma 3n's): a token's
// Width-wide input to each layer, its row of Embed (of Vocab rows; a token
// past them reads row 0) times √Width, plus the embedded stream through
// Proj times hidden^-½, each layer's part normed by Norm, the sum times
// 1/√2. Each layer's PerLayerGate reads its part.
type PerLayerInputs struct {
	Embed, Proj, Norm Block
	Width, Vocab      int
}

// Model is a description: the checkpoint's text root (Prefix, prepended to
// every path), the blocks in order, and Head nil when the head is the
// embedding's table (tied).
type Model struct {
	Type   string // config.json's model_type
	Prefix string
	Embed  Block
	Layers []Layer
	Norm   Block
	Head   *Block
	Dims   Dims
	// QKNorm: the attention norms each head's q and k (Qwen3); QKVBias:
	// q, k and v carry biases (Qwen2). Found from the tensors.
	QKNorm, QKVBias bool
	// QKNormWhole: the q and k norms run over the whole projection, not
	// over each head.
	QKNormWhole bool
	// QKNormPlain: each head's q and k normed by its RMS with no weight
	// (Muse Glimmer's, qk_scale_factor), the checkpoint holding no norms.
	QKNormPlain bool
	// OutNormEps is the epsilon of the norms after the mixer and the
	// feed-forward block (MixerOutNorm, FFNOutNorm: post_norm_eps), 0 for
	// NormEps.
	OutNormEps float64
	// MLA is a latent attention's widths (MLAttention), nil for none.
	MLA *MLADims
	// Experts and ExpertsPerToken size a RoutedExperts block; NormTopk
	// says whether the chosen experts' weights are renormalized: the
	// config's norm_topk_prob, true when it has none, as every transformers
	// model without one renormalizes (Mixtral, gpt-oss, GraniteMoE, JetMoE,
	// MiniMax, ERNIE 4.5). The self-check cannot read it: on gpt-oss-20b
	// it picked not renormalized, 235 against 439, where vLLM's own replies
	// read 1.27 and 2.61 renormalized, 2.98 and 28.8 not.
	Experts, ExpertsPerToken int
	NormTopk                 bool
	// ExpertSigmoid: the router's scores are sigmoids, not a softmax
	// (scoring_func, or a selection bias in the checkpoint); ExpertScale
	// multiplies the chosen experts' weights (routed_scaling_factor), 0
	// for 1.
	ExpertSigmoid bool
	ExpertScale   float64
	// ExpertGroups and ExpertTopGroups: group-limited routing (n_group,
	// topk_group), as transformers' DeepSeek V3 routes: the experts in
	// ExpertGroups groups, each scored by the sum of its two highest
	// selection scores, and the K chosen within the ExpertTopGroups best.
	// 0 for none.
	ExpertGroups, ExpertTopGroups int
	// SwiGLULimit: the experts' SwiGLU is clamped (swiglu_limit, gpt-oss's):
	// the gate at most the limit, the up projection within ±limit, and
	// (up + 1) · gate · σ(1.702 · gate). 0 for plain SwiGLU.
	SwiGLULimit float64
	// FP8Block is the side of a block of the checkpoint's fp8 weights one
	// f32 block scale covers (quantization_config: quant_method "fp8", fmt
	// "e4m3", weight_block_size [n, n]); 0 for a checkpoint whose weights
	// are not fp8. A weight stored F8_E4M3 beside its .weight_scale_inv is
	// read at them times their blocks' scales: the dtype of each tensor
	// decides, so a checkpoint that keeps some weights wide reads those as
	// they are.
	FP8Block int
	// Act is the MLPs' activation: "silu", or "gelu_tanh" (GELU's tanh
	// approximation). From the config.
	Act string
	// AttnScale is the attention's scale on q·k, 0 for 1/sqrt(head_dim):
	// 1/sqrt(query_pre_attn_scalar) or attention_multiplier when the
	// config has one.
	AttnScale float64
	// EmbedScale multiplies the embedding's rows (embedding_multiplier),
	// ResidualScale each block's output before it is added
	// (residual_multiplier), LogitScale the logits (1/logits_scaling): 0
	// when the config does not say (Granite's say).
	EmbedScale, ResidualScale, LogitScale float64
	// AttnSoftcap caps the attention's scores, c·tanh(s/c), before the
	// softmax; FinalSoftcap the logits (Gemma 2's attn_logit_softcapping
	// and final_logit_softcapping). 0 for none.
	AttnSoftcap, FinalSoftcap float64
	// RopeTheta is RoPE's base when the config's rope_theta is scaled
	// (NTK-alpha: rope_scaling's alpha), 0 for the config's.
	RopeTheta float64
	// RopeFactors divide RoPE's frequencies, one a pair of dimensions
	// (longrope's short_factor), and RopeMScale multiplies the rotated q
	// and k (longrope's attention factor): nil and 0 when the config has
	// no such scaling.
	RopeFactors []float64
	RopeMScale  float64
	// RotaryFraction is the share of a head RoPE rotates
	// (partial_rotary_factor), 0 for the whole head; NormEps the norms'
	// epsilon (rms_norm_eps or layer_norm_eps), 0 when the config has
	// neither.
	RotaryFraction, NormEps float64
	// Renames maps a tensor's name in the checkpoint to the one the
	// description reads it by (respell), only where they differ.
	Renames map[string]string
	// Stacks are tensors the description reads stacked from the
	// checkpoint's numbered experts' (stackExperts), by name.
	Stacks map[string][]string
	// Joins are tensors the description reads whole and the checkpoint
	// holds in parts, PlusOne the norms it holds as their weight less one
	// (published), by the checkpoint's names: before Renames and Stacks.
	Joins   map[string][]safetensors.Rows `json:",omitempty"`
	PlusOne []string                      `json:",omitempty"`
	// PerLayer are the per-layer inputs, nil for none.
	PerLayer *PerLayerInputs
	// AltUpStreams is the stream's parallel copies (altup_num_inputs, Gemma
	// 3n's), 0 for one: the first is the embedding, each other its
	// AltUpProj projection rescaled to the first's RMS; the layers' AltUp
	// blocks mix them; after the last layer each other goes through its
	// AltUpUnembed projection, rescaled to the first's RMS again, and the
	// mean of all is the stream the final norm reads. AltUpClip bounds the
	// AltUp blocks' coefficients' weights (altup_coef_clip, 0 for none);
	// AltUpScale: the first stream is multiplied by correct_output_scale
	// before a PerLayerGate reads it (altup_correct_scale).
	AltUpStreams            int
	AltUpProj, AltUpUnembed []Block
	AltUpClip               float64
	AltUpScale              bool
	// HC is the parallel streams the layers' hyper-connections read and
	// write (hc_count), 0 for one stream; HCLowRank their mix's rank
	// (hc_lowrank). The embedding is copied into each stream; HCMixer
	// mixes them into the stream the head reads, in Norm's place.
	HC, HCLowRank int
	HCMixer       Block
	// NGram sizes the n-gram embeddings (NGramEmbedding), nil for none.
	NGram *NGramDims
	// Indexer sizes the attention's indexers, nil for none.
	Indexer *IndexerDims
	// DeltaGate is the gated delta net's output gate: "sigmoid"
	// (output_gate_type), "" for Qwen3.5's SiLU.
	DeltaGate string
	// DeepSeek V4.1's blocks (rows.go). HCSinkhorn and HCEps size the
	// streams' mixes when the layers' hyper-connections are
	// SinkhornHyperConnection (HC streams, no HCMixer: the head reads the
	// streams through the last block's weights, then Norm). Rank sizes the
	// layers' RankAttention, Rows their compressed rows and indexers,
	// Engram the lookup, EngramTable its one table; nil and Kind "" for
	// none.
	HCSinkhorn  int
	HCEps       float64
	Rank        *RankDims
	Rows        *RowDims
	Engram      *EngramDims
	EngramTable Block
	// ExpertSqrtSoftplus: the router's scores are the square root of the
	// softplus of its logits (scoring_func sqrtsoftplus), neither sigmoids
	// nor a softmax. SwiGLUClamp: the experts' SwiGLU is clamped as
	// DeepSeek V4's is, the gate at most the limit, the up projection
	// within ±limit, silu(gate) · up; 0 for none. (SwiGLULimit is gpt-oss's
	// form of the same key.) SwiGLUClampShared is the shared expert's,
	// SwiGLUClamp unless a GGUF gives it its own.
	ExpertSqrtSoftplus             bool
	SwiGLUClamp, SwiGLUClampShared float64
}

// NGramDims are the n-gram embeddings' sizes: n-grams of 2..N tokens,
// PerN tables each, Width values a token in all, a convolution of Kernel
// taps N tokens apart. Tables are each table's rows, in order. Seed is the
// hash's (seed, the reference's 1234 when the config has none); layer
// NGram's i-th embedding hashes with Seed + a prime times i. EOS is the
// token an n-gram reads before a conversation's first.
type NGramDims struct {
	N, PerN, Width, Kernel int
	Tables                 []int
	Seed                   int64
	EOS                    int32
}

// IndexerDims are an indexer's sizes: Heads queries and one key, Dim
// wide; Budget tokens a query reads at most past which it picks blocks of
// Ratio keys.
type IndexerDims struct {
	Heads, Dim, Budget, Ratio int
}

// TokenBytes is the bytes a conversation caches a token: every layer's
// blocks (rule 7's one place for a described model).
func (m Model) TokenBytes() int64 {
	var n int64
	for i := range m.Layers {
		n += m.LayerTokenBytes(i)
	}
	return n
}

// LayerTokenBytes is layer i's part of TokenBytes: what the device that
// holds the layer caches a token (a model split over devices by layers).
func (m Model) LayerTokenBytes(i int) int64 {
	l, d := m.Layers[i], m.Dims
	if l.HeadDim > 0 {
		d.HeadDim, d.KVHeads = l.HeadDim, l.KVHeads
	}
	rows, keys := m.SlotWidths(i)
	return l.Mixer.Kind.TokenBytes(d) + l.FFN.Kind.TokenBytes(d) + l.Indexer.Kind.TokenBytes(d) + int64(rows+keys)*int64(d.KVBytes)
}

// StateBytes is the bytes a conversation holds whatever its length.
func (m Model) StateBytes() int64 {
	var n int64
	for i := range m.Layers {
		n += m.LayerStateBytes(i)
	}
	return n
}

// LayerStateBytes is layer i's part of StateBytes.
func (m Model) LayerStateBytes(i int) int64 {
	l := m.Layers[i]
	return l.Mixer.Kind.StateBytes(m.Dims) + l.FFN.Kind.StateBytes(m.Dims) + l.NGram.Kind.StateBytes(m.Dims)
}

// Blocks is every block in order, the embedding first and the head last.
func (m Model) Blocks() []Block {
	out := []Block{m.Embed}
	for i := range m.Layers {
		out = append(out, m.LayerBlocks(i)...)
	}
	if p := m.PerLayer; p != nil {
		out = append(out, p.Embed, p.Proj, p.Norm)
	}
	out = append(append(out, m.AltUpProj...), m.AltUpUnembed...)
	out = append(out, m.Norm)
	if m.EngramTable.Kind != "" {
		out = append(out, m.EngramTable)
	}
	if m.HCMixer.Kind != "" {
		out = append(out, m.HCMixer)
	}
	if m.Head != nil {
		out = append(out, *m.Head)
	}
	return out
}

// LayerBlocks is layer i's blocks, in Blocks' order: what the device that
// holds the layer holds of the weights.
func (m Model) LayerBlocks(i int) []Block {
	l := m.Layers[i]
	out := []Block{l.InputNorm, l.Mixer}
	if l.FFN.Kind != "" { // a mixer alone has none (Nemotron-H's)
		out = append(out, l.FFN)
	}
	if l.Scalar.Kind != "" {
		out = append(out, l.Scalar)
	}
	if l.PostNorm.Kind != "" {
		out = append(out, l.PostNorm)
	}
	for _, n := range []Block{l.MixerOutNorm, l.FFNOutNorm, l.Side, l.Router, l.SideNorm, l.FFNMidNorm, l.SideOutNorm, l.Laurel, l.AltUp, l.PerLayer,
		l.MixerHC, l.FFNHC, l.NGram, l.Indexer, l.Shared, l.Compressor, l.Engram} {
		if n.Kind != "" {
			out = append(out, n)
		}
	}
	if l.NGram.Kind != "" && m.NGram != nil {
		for i := range m.NGram.Tables {
			out = append(out, Block{Kind: Embedding, Path: fmt.Sprintf("%s.ple_embedding.ngram_embedding.%d", l.NGram.Path, i)})
		}
	}
	return out
}

// Check compares the description with a checkpoint's tensor names: every
// tensor a block owns is there, and every tensor under the text root
// (Prefix) belongs to a block, but those under a prefix in skip (a vision
// tower, a multi-token head). It returns what is missing and what no block
// claims, sorted; both empty when the description is the checkpoint.
func (m Model) Check(names []string, skip ...string) (missing, unclaimed []string) {
	have := make(map[string]bool, len(names))
	for _, n := range names {
		have[n] = true
	}
	claimed := map[string]bool{}
	for _, b := range m.Blocks() {
		for i, t := range append(append([]string(nil), tensors[b.Kind]...), optional[b.Kind]...) {
			n := m.Prefix + b.Path + "." + t
			if !have[n] {
				if i < len(tensors[b.Kind]) {
					missing = append(missing, n)
				}
				continue
			}
			claimed[n] = true
			if strings.HasSuffix(n, ".weight") {
				base := strings.TrimSuffix(n, ".weight")
				for _, q := range []string{".scales", ".biases", ".weight_scale_inv"} { // a quantized projection's, an fp8 one's block scales
					if have[base+q] {
						claimed[base+q] = true
					}
				}
			}
		}
	}
	for _, n := range names {
		if !strings.HasPrefix(n, m.Prefix) || claimed[n] {
			continue
		}
		skipped := false
		for _, s := range skip {
			skipped = skipped || strings.HasPrefix(n, m.Prefix+s)
		}
		if !skipped {
			unclaimed = append(unclaimed, n)
		}
	}
	sort.Strings(missing)
	sort.Strings(unclaimed)
	return missing, unclaimed
}

// String is the description, one block a line.
func (m Model) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s, root %q, %d layers\n", m.Type, m.Prefix, len(m.Layers))
	for _, bl := range m.Blocks() {
		fmt.Fprintf(&b, "  %-16s %s\n", bl.Kind, bl.Path)
	}
	return b.String()
}

// MLADims are a latent attention's widths: the queries' rank (0 for
// q_proj), the latent's, a head's unrotated and rotated key parts and its
// value. The cache holds a head's key and value Nope+Rope wide, the value
// padded with zeros.
type MLADims struct {
	QRank, KVRank, Nope, Rope, V int
}
