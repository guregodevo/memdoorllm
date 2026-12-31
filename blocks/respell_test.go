package blocks

import (
	"slices"
	"strconv"
	"strings"
	"testing"
)

// A checkpoint that spells its tensors otherwise (LFM2's names) is read by
// the library's names, from what each directory holds alone.
func TestATensorSpelledOtherwiseIsReadByItsBlocksName(t *testing.T) {
	shapes := map[string][]int{
		"model.embed_tokens.weight":                   {64, 16},
		"model.embedding_norm.weight":                 {16},
		"model.layers.0.operator_norm.weight":         {16},
		"model.layers.0.ffn_norm.weight":              {16},
		"model.layers.0.conv.in_proj.weight":          {48, 16},
		"model.layers.0.conv.conv.weight":             {16, 3, 1},
		"model.layers.0.conv.out_proj.weight":         {16, 16},
		"model.layers.0.feed_forward.w1.weight":       {32, 16},
		"model.layers.0.feed_forward.w2.weight":       {16, 32},
		"model.layers.0.feed_forward.w3.weight":       {32, 16},
		"model.layers.1.operator_norm.weight":         {16},
		"model.layers.1.ffn_norm.weight":              {16},
		"model.layers.1.self_attn.q_proj.weight":      {16, 16},
		"model.layers.1.self_attn.k_proj.weight":      {8, 16},
		"model.layers.1.self_attn.v_proj.weight":      {8, 16},
		"model.layers.1.self_attn.out_proj.weight":    {16, 16},
		"model.layers.1.self_attn.q_layernorm.weight": {4},
		"model.layers.1.self_attn.k_layernorm.weight": {4},
		"model.layers.1.feed_forward.w1.weight":       {32, 16},
		"model.layers.1.feed_forward.w2.weight":       {16, 32},
		"model.layers.1.feed_forward.w3.weight":       {32, 16},
		"model.layers.1.feed_forward.w1.scales":       {32, 1},
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 2.0, "norm_eps": 1e-5}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].Mixer.Kind != ShortConv || m.Layers[1].Mixer.Kind != Attention || !m.QKNorm {
		t.Fatalf("mixers %s and %s, q and k norms %v", m.Layers[0].Mixer.Kind, m.Layers[1].Mixer.Kind, m.QKNorm)
	}
	if m.Dims.ShortConvDim != 16 || m.Dims.ShortConvKernel != 3 || m.NormEps != 1e-5 {
		t.Fatalf("dims %+v, eps %v", m.Dims, m.NormEps)
	}
	for from, to := range map[string]string{
		"model.embedding_norm.weight":                 "model.norm.weight",
		"model.layers.1.self_attn.out_proj.weight":    "model.layers.1.self_attn.o_proj.weight",
		"model.layers.1.self_attn.q_layernorm.weight": "model.layers.1.self_attn.q_norm.weight",
		"model.layers.1.feed_forward.w1.scales":       "model.layers.1.feed_forward.gate_proj.scales",
		"model.layers.0.feed_forward.w3.weight":       "model.layers.0.feed_forward.up_proj.weight",
		"model.layers.0.operator_norm.weight":         "model.layers.0.input_layernorm.weight",
		"model.layers.0.ffn_norm.weight":              "model.layers.0.post_attention_layernorm.weight",
	} {
		if m.Renames[from] != to {
			t.Errorf("%s read as %q, want %s", from, m.Renames[from], to)
		}
	}
	if _, ok := m.Renames["model.layers.0.conv.out_proj.weight"]; ok {
		t.Error("the convolution's out_proj is not an attention's")
	}
}

// YaRN's frequencies are transformers' (5.17, ROPE_INIT_FUNCTIONS["yarn"])
// for Ministral 3's settings: the divisor of pairs 0, 10, …, 63 and the
// attention factor.
func TestYarnIsTransformersYarn(t *testing.T) {
	cfg := Config{"rope_theta": 1e6, "max_position_embeddings": 262144.0}
	rs := map[string]any{"rope_type": "yarn", "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0,
		"mscale_all_dim": 1.0, "original_max_position_embeddings": 16384.0, "llama_4_scaling_beta": 0.1}
	fs, att, err := yarn(cfg, rs, 128)
	if err != nil {
		t.Fatal(err)
	}
	want := map[int]float64{0: 1, 10: 1, 20: 1, 25: 1.380711, 30: 2.229508, 35: 5.787234, 40: 16.000002, 50: 16, 63: 16}
	for i, w := range want {
		if d := fs[i] - w; d > 1e-5 || d < -1e-5 {
			t.Errorf("pair %d: %v, transformers %v", i, fs[i], w)
		}
	}
	if att != 1 {
		t.Errorf("attention factor %v, transformers 1", att)
	}
}

// A layer with one norm runs its attention and its MLP side by side
// (Cohere's), a LayerNorm with no bias where the config gives only its
// epsilon; logit_scale scales the logits. Hunyuan's query_layernorm is a
// q norm, and its NTK-alpha scales RoPE's base by alpha^(d/(d-2)).
func TestALayerWithOneNormRunsItsBlocksSideBySide(t *testing.T) {
	layer := func(norm, qn, kn string) map[string][]int {
		s := map[string][]int{
			"model.embed_tokens.weight":              {64, 16},
			"model.norm.weight":                      {16},
			"model.layers.0.input_layernorm.weight":  {16},
			"model.layers.0.self_attn.q_proj.weight": {16, 16},
			"model.layers.0.self_attn.k_proj.weight": {8, 16},
			"model.layers.0.self_attn.v_proj.weight": {8, 16},
			"model.layers.0.self_attn.o_proj.weight": {16, 16},
			"model.layers.0.mlp.gate_proj.weight":    {32, 16},
			"model.layers.0.mlp.up_proj.weight":      {32, 16},
			"model.layers.0.mlp.down_proj.weight":    {16, 32},
		}
		if norm != "" {
			s["model.layers.0."+norm+".weight"] = []int{16}
		}
		if qn != "" {
			s["model.layers.0.self_attn."+qn+".weight"] = []int{4}
			s["model.layers.0.self_attn."+kn+".weight"] = []int{4}
		}
		return s
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 1.0,
		"layer_norm_eps": 1e-5, "logit_scale": 0.25, "use_parallel_block": true}
	m, err := Infer(cfg, layer("", "", ""))
	if err != nil {
		t.Fatal(err)
	}
	if l := m.Layers[0]; !l.Parallel || l.InputNorm.Kind != LayerNorm || m.LogitScale != 0.25 {
		t.Fatalf("parallel %v, norm %s, logit scale %v", l.Parallel, l.InputNorm.Kind, m.LogitScale)
	}
	if _, err := Infer(Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_hidden_layers": 1.0, "use_parallel_block": true},
		layer("post_attention_layernorm", "", "")); err == nil {
		t.Error("use_parallel_block with a norm before the MLP")
	}
	cfg = Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 1.0,
		"rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rope_scaling": map[string]any{"type": "dynamic", "alpha": 1000.0, "factor": 1.0}}
	m, err = Infer(cfg, layer("post_attention_layernorm", "query_layernorm", "key_layernorm"))
	if err != nil {
		t.Fatal(err)
	}
	// d = 4: 10000 * 1000^(4/2).
	if !m.QKNorm || m.Layers[0].Parallel || m.RopeTheta < 1e10*(1-1e-9) || m.RopeTheta > 1e10*(1+1e-9) {
		t.Fatalf("q and k norms %v, parallel %v, RoPE base %v", m.QKNorm, m.Layers[0].Parallel, m.RopeTheta)
	}
}

// A router's selection bias beside it (LFM2-MoE's expert_bias) is the
// gate's, and makes the scores sigmoids; routed_scaling_factor scales the
// weights; a dense layer before the experts is an MLP.
func TestASelectionBiasMakesTheRoutersScoresSigmoids(t *testing.T) {
	shapes := map[string][]int{
		"model.embed_tokens.weight":                               {64, 16},
		"model.norm.weight":                                       {16},
		"model.layers.0.input_layernorm.weight":                   {16},
		"model.layers.0.post_attention_layernorm.weight":          {16},
		"model.layers.0.self_attn.q_proj.weight":                  {16, 16},
		"model.layers.0.self_attn.k_proj.weight":                  {8, 16},
		"model.layers.0.self_attn.v_proj.weight":                  {8, 16},
		"model.layers.0.self_attn.o_proj.weight":                  {16, 16},
		"model.layers.0.feed_forward.w1.weight":                   {32, 16},
		"model.layers.0.feed_forward.w2.weight":                   {16, 32},
		"model.layers.0.feed_forward.w3.weight":                   {32, 16},
		"model.layers.1.input_layernorm.weight":                   {16},
		"model.layers.1.post_attention_layernorm.weight":          {16},
		"model.layers.1.self_attn.q_proj.weight":                  {16, 16},
		"model.layers.1.self_attn.k_proj.weight":                  {8, 16},
		"model.layers.1.self_attn.v_proj.weight":                  {8, 16},
		"model.layers.1.self_attn.o_proj.weight":                  {16, 16},
		"model.layers.1.feed_forward.gate.weight":                 {4, 16},
		"model.layers.1.feed_forward.expert_bias":                 {4},
		"model.layers.1.feed_forward.switch_mlp.gate_proj.weight": {4, 8, 16},
		"model.layers.1.feed_forward.switch_mlp.up_proj.weight":   {4, 8, 16},
		"model.layers.1.feed_forward.switch_mlp.down_proj.weight": {4, 16, 8},
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 2.0,
		"rms_norm_eps": 1e-5, "num_experts": 4.0, "num_experts_per_tok": 2.0, "norm_topk_prob": true,
		"use_expert_bias": true, "routed_scaling_factor": 2.5}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].FFN.Kind != MLP || m.Layers[1].FFN.Kind != RoutedExperts || !m.ExpertSigmoid || m.ExpertScale != 2.5 {
		t.Fatalf("feed-forward blocks %s and %s, sigmoid %v, scale %v", m.Layers[0].FFN.Kind, m.Layers[1].FFN.Kind, m.ExpertSigmoid, m.ExpertScale)
	}
	if to := m.Renames["model.layers.1.feed_forward.expert_bias"]; to != "model.layers.1.feed_forward.gate.e_score_correction_bias" {
		t.Errorf("expert_bias read as %q", to)
	}
	cfg["use_expert_bias"] = false
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("use_expert_bias false beside a selection bias")
	}
	// ERNIE 4.5's spellings: its experts' count and top-k, and a selection
	// bias over a softmax.
	ernie := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 2.0,
		"rms_norm_eps": 1e-5, "moe_num_experts": 4.0, "moe_k": 2.0, "moe_use_aux_free": true, "moe_layer_start_index": 1.0}
	if m, err = Infer(ernie, shapes); err != nil {
		t.Fatal(err)
	}
	if m.ExpertSigmoid || m.ExpertsPerToken != 2 || !m.NormTopk {
		t.Errorf("ERNIE's keys: sigmoid %v, %d experts a token, renormalized %v", m.ExpertSigmoid, m.ExpertsPerToken, m.NormTopk)
	}
	ernie["moe_gate_act"] = "sigmoid"
	if m, err = Infer(ernie, shapes); err != nil || !m.ExpertSigmoid {
		t.Errorf("moe_gate_act sigmoid: sigmoid %v, %v", m.ExpertSigmoid, err)
	}
	ernie["moe_num_experts"] = 8.0
	if _, err := Infer(ernie, shapes); err == nil {
		t.Error("moe_num_experts 8 for 4 stacked experts")
	}
}

// A latent attention (GLM-4.7-Flash's, MLX's names) is described by its
// tensors: heads nope+rope wide, every head its own key head, the rotated
// part a fraction of the head.
func TestALatentAttentionIsDescribedByItsTensors(t *testing.T) {
	shapes := map[string][]int{
		"model.embed_tokens.weight":                          {64, 16},
		"model.norm.weight":                                  {16},
		"model.layers.0.input_layernorm.weight":              {16},
		"model.layers.0.post_attention_layernorm.weight":     {16},
		"model.layers.0.self_attn.q_a_proj.weight":           {8, 16},
		"model.layers.0.self_attn.q_a_layernorm.weight":      {8},
		"model.layers.0.self_attn.q_b_proj.weight":           {24, 8},
		"model.layers.0.self_attn.kv_a_proj_with_mqa.weight": {6, 16},
		"model.layers.0.self_attn.kv_a_layernorm.weight":     {4},
		"model.layers.0.self_attn.embed_q.weight":            {2, 4, 8},
		"model.layers.0.self_attn.unembed_out.weight":        {2, 12, 4},
		"model.layers.0.self_attn.o_proj.weight":             {16, 24},
		"model.layers.0.mlp.gate_proj.weight":                {32, 16},
		"model.layers.0.mlp.up_proj.weight":                  {32, 16},
		"model.layers.0.mlp.down_proj.weight":                {16, 32},
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 2.0, "num_key_value_heads": 2.0, "num_hidden_layers": 1.0,
		"rms_norm_eps": 1e-5, "q_lora_rank": 8.0, "kv_lora_rank": 4.0, "qk_nope_head_dim": 10.0, "qk_rope_head_dim": 2.0,
		"v_head_dim": 12.0, "partial_rotary_factor": 1.0}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].Mixer.Kind != MLAttention || m.MLA == nil || *m.MLA != (MLADims{8, 4, 10, 2, 12}) ||
		m.Dims.HeadDim != 12 || m.Dims.KVHeads != 2 || m.RotaryFraction != 2.0/12 {
		t.Fatalf("mixer %s, widths %+v, head %d, key heads %d, rotary %v", m.Layers[0].Mixer.Kind, m.MLA, m.Dims.HeadDim, m.Dims.KVHeads, m.RotaryFraction)
	}
	// qk_head_dim published beside the parts, and a class default's
	// head_dim 64: the parts say the head's width, and the summed
	// qk_head_dim is read as it is.
	cfg["qk_head_dim"] = 12.0
	cfg["head_dim"] = 64.0
	if m, err = Infer(cfg, shapes); err != nil {
		t.Fatalf("qk_head_dim 12 beside the parts: %v", err)
	}
	if m.Dims.HeadDim != 12 {
		t.Errorf("head %d, the parts 12", m.Dims.HeadDim)
	}
	cfg["qk_head_dim"] = 14.0
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("qk_head_dim unlike the parts")
	}
	delete(cfg, "qk_head_dim")
	delete(cfg, "head_dim")
	// fp8 weights with block scales: the description reads the block's
	// side from quantization_config, square only, and refuses another
	// format.
	cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": []any{128.0, 128.0}}
	if m, err = Infer(cfg, shapes); err != nil {
		t.Fatalf("fp8 weights with block scales: %v", err)
	}
	if m.FP8Block != 128 {
		t.Errorf("fp8 block %d, the config's 128", m.FP8Block)
	}
	cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": []any{64.0, 64.0}}
	if m, err = Infer(cfg, shapes); err != nil || m.FP8Block != 64 {
		t.Errorf("fp8 block 64: %v, %d", err, m.FP8Block)
	}
	cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "fmt": "e5m2"}
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("fp8 weights in e5m2")
	}
	cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "weight_block_size": []any{128.0, 64.0}}
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("fp8 weights with blocks 128 by 64")
	}
	// No block size in the config: not assumed from another checkpoint's.
	cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "fmt": "e4m3"}
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("fp8 weights with no weight_block_size")
	}
	delete(cfg, "quantization_config")
	cfg["v_head_dim"] = 13.0
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("values wider than the keys")
	}
}

// Granite 4.0's MoE layer: a router whose linear is its child, stacked
// experts, and beside them a shared MLP whose gate and up are one
// projection: the experts block with its shared expert.
func TestGranitesRouterAndSharedMLPAreTheExpertsBlocks(t *testing.T) {
	shapes := map[string][]int{
		"model.embed_tokens.weight":                                   {64, 16},
		"model.norm.weight":                                           {16},
		"model.layers.0.input_layernorm.weight":                       {16},
		"model.layers.0.post_attention_layernorm.weight":              {16},
		"model.layers.0.self_attn.q_proj.weight":                      {16, 16},
		"model.layers.0.self_attn.k_proj.weight":                      {8, 16},
		"model.layers.0.self_attn.v_proj.weight":                      {8, 16},
		"model.layers.0.self_attn.o_proj.weight":                      {16, 16},
		"model.layers.0.block_sparse_moe.router.layer.weight":         {4, 16},
		"model.layers.0.block_sparse_moe.switch_mlp.gate_proj.weight": {4, 8, 16},
		"model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight":   {4, 8, 16},
		"model.layers.0.block_sparse_moe.switch_mlp.down_proj.weight": {4, 16, 8},
		"model.layers.0.shared_mlp.input_linear.weight":               {24, 16},
		"model.layers.0.shared_mlp.output_linear.weight":              {16, 12},
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 1.0,
		"rms_norm_eps": 1e-5, "num_local_experts": 4.0, "num_experts_per_tok": 2.0}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if f := m.Layers[0].FFN; f.Kind != RoutedExperts || f.Path != "model.layers.0.block_sparse_moe" {
		t.Fatalf("feed-forward block %s at %s", f.Kind, f.Path)
	}
	for from, to := range map[string]string{
		"model.layers.0.block_sparse_moe.router.layer.weight": "model.layers.0.block_sparse_moe.gate.weight",
		"model.layers.0.shared_mlp.input_linear.weight":       "model.layers.0.block_sparse_moe.shared_experts.gate_up_proj.weight",
		"model.layers.0.shared_mlp.output_linear.weight":      "model.layers.0.block_sparse_moe.shared_experts.down_proj.weight",
	} {
		if got := m.Renames[from]; got != to {
			t.Errorf("%s read as %q, want %q", from, got, to)
		}
	}
	// Without experts, the block is an MLP of its own.
	for n := range shapes {
		if strings.Contains(n, "block_sparse_moe") {
			delete(shapes, n)
		}
	}
	delete(cfg, "num_local_experts")
	delete(cfg, "num_experts_per_tok")
	if m, err = Infer(cfg, shapes); err != nil {
		t.Fatal(err)
	}
	if f := m.Layers[0].FFN; f.Kind != FusedMLP || f.Path != "model.layers.0.shared_mlp" {
		t.Errorf("a shared MLP alone: %s at %s", f.Kind, f.Path)
	}
}

// Nemotron-H: each layer one block under one norm, as its
// hybrid_override_pattern says (M Mamba-2, - an MLP, * attention, E routed
// experts); a feed-forward layer joins the mixer before it, a mixer before
// a mixer stays alone. Its MLPs and experts are ungated, relu².
func TestNemotronHsLayersOfOneBlockPairInto(t *testing.T) {
	shapes := map[string][]int{
		"backbone.embeddings.weight": {64, 16},
		"backbone.norm_f.weight":     {16},
		"lm_head.weight":             {64, 16},
	}
	mamba := func(i int) {
		p := "backbone.layers." + strconv.Itoa(i) + ".mixer."
		for n, sh := range map[string][]int{"A_log": {4}, "D": {4}, "dt_bias": {4}, "conv1d.bias": {48}, "conv1d.weight": {48, 4, 1},
			"in_proj.weight": {68, 16}, "norm.weight": {16}, "out_proj.weight": {16, 16}} {
			shapes[p+n] = sh
		}
	}
	for i := 0; i < 5; i++ {
		shapes["backbone.layers."+strconv.Itoa(i)+".norm.weight"] = []int{16}
	}
	mamba(0)
	shapes["backbone.layers.1.mixer.up_proj.weight"] = []int{32, 16}
	shapes["backbone.layers.1.mixer.down_proj.weight"] = []int{16, 32}
	mamba(2)
	for n, sh := range map[string][]int{"q_proj.weight": {16, 16}, "k_proj.weight": {8, 16}, "v_proj.weight": {8, 16}, "o_proj.weight": {16, 16}} {
		shapes["backbone.layers.3.mixer."+n] = sh
	}
	for n, sh := range map[string][]int{"gate.weight": {4, 16}, "gate.e_score_correction_bias": {4}, "switch_mlp.fc1.weight": {4, 8, 16},
		"switch_mlp.fc2.weight": {4, 16, 8}, "shared_experts.up_proj.weight": {8, 16}, "shared_experts.down_proj.weight": {16, 8}} {
		shapes["backbone.layers.4.mixer."+n] = sh
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "head_dim": 4.0, "num_hidden_layers": 5.0,
		"rms_norm_eps": 1e-5, "layer_norm_epsilon": 1e-5, "n_groups": 2.0, "mamba_num_heads": 4.0, "mamba_head_dim": 4.0,
		"ssm_state_size": 8.0, "conv_kernel": 4.0, "mlp_hidden_act": "relu2", "mamba_hidden_act": "silu", "hybrid_override_pattern": "M-M*E",
		"n_routed_experts": 4.0, "num_experts_per_tok": 2.0, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
		"time_step_limit": []any{0.0, 1.7976931348623157e308}, "tie_word_embeddings": false}
	if u := cfg.Unread(); len(u) > 0 {
		t.Errorf("keys no block reads: %v", u)
	}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Layers) != 3 {
		t.Fatalf("%d layers, want 3: %+v", len(m.Layers), m.Layers)
	}
	for i, want := range []struct {
		mixer, ffn Kind
		post       string
	}{{Mamba2, PlainMLP, "backbone.layers.1.input_layernorm"}, {Mamba2, "", ""}, {Attention, RoutedExperts, "backbone.layers.4.input_layernorm"}} {
		l := m.Layers[i]
		if l.Mixer.Kind != want.mixer || l.FFN.Kind != want.ffn || l.PostNorm.Path != want.post {
			t.Errorf("layer %d: %s, %s, its second norm %q; want %s, %s, %q", i, l.Mixer.Kind, l.FFN.Kind, l.PostNorm.Path, want.mixer, want.ffn, want.post)
		}
	}
	if m.Act != "relu2" || !m.ExpertSigmoid || m.Dims.MambaGroups != 2 || m.Embed.Path != "backbone.embed_tokens" || m.Norm.Path != "backbone.norm" {
		t.Errorf("act %s, sigmoid %v, groups %d, embedding %s, norm %s", m.Act, m.ExpertSigmoid, m.Dims.MambaGroups, m.Embed.Path, m.Norm.Path)
	}
	if to := m.Renames["backbone.layers.4.mixer.switch_mlp.fc1.weight"]; to != "backbone.layers.4.mixer.switch_mlp.up_proj.weight" {
		t.Errorf("fc1 read as %q", to)
	}
	cfg["hybrid_override_pattern"] = "MM-*E"
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("a pattern the tensors do not have")
	}
}

// Gemma 4's: its global layers' heads twice as wide and fewer, no v_proj
// there (attention_k_eq_v), RoPE proportional over a quarter of them; a
// scalar on every layer's output.
func TestGemma4sGlobalLayersReadTheirOwnHeads(t *testing.T) {
	shapes := map[string][]int{
		"language_model.model.embed_tokens.weight": {64, 16},
		"language_model.model.norm.weight":         {16},
	}
	for i, global := range []bool{false, true} {
		p := "language_model.model.layers." + strconv.Itoa(i) + "."
		hd, kv := 4, 2
		if global {
			hd, kv = 8, 1
		}
		for n, sh := range map[string][]int{"input_layernorm.weight": {16}, "post_attention_layernorm.weight": {16}, "pre_feedforward_layernorm.weight": {16},
			"post_feedforward_layernorm.weight": {16}, "layer_scalar": {1}, "mlp.gate_proj.weight": {32, 16}, "mlp.up_proj.weight": {32, 16},
			"mlp.down_proj.weight": {16, 32}, "self_attn.q_proj.weight": {4 * hd, 16}, "self_attn.k_proj.weight": {kv * hd, 16},
			"self_attn.o_proj.weight": {16, 4 * hd}, "self_attn.q_norm.weight": {hd}, "self_attn.k_norm.weight": {hd}} {
			shapes[p+n] = sh
		}
		if !global {
			shapes[p+"self_attn.v_proj.weight"] = []int{kv * hd, 16}
		}
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "head_dim": 4.0, "num_hidden_layers": 2.0,
		"global_head_dim": 8.0, "num_global_key_value_heads": 1.0, "attention_k_eq_v": true, "rms_norm_eps": 1e-6,
		"hidden_activation": "gelu_pytorch_tanh", "sliding_window": 8.0, "layer_types": []any{"sliding_attention", "full_attention"},
		"rope_theta": 1e6, "rope_local_base_freq": 1e4, "rope_scaling": map[string]any{"rope_type": "proportional", "partial_rotary_factor": 0.25},
		"num_kv_shared_layers": 0.0, "hidden_size_per_layer_input": 0.0, "use_bidirectional_attention": "vision", "tie_word_embeddings": true}
	if u := cfg.Unread(); len(u) > 0 {
		t.Errorf("keys no block reads: %v", u)
	}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	g, s := m.Layers[1], m.Layers[0]
	if s.HeadDim != 0 || s.KeysAsValues || s.RopeProportional != 0 || s.Window != 8 {
		t.Errorf("the sliding layer: heads %d wide, keys as values %v, proportional %v, window %d", s.HeadDim, s.KeysAsValues, s.RopeProportional, s.Window)
	}
	if g.HeadDim != 8 || g.KVHeads != 1 || !g.KeysAsValues || g.RopeProportional != 0.25 || g.Window != 0 || g.Scalar.Kind != LayerScalar {
		t.Errorf("the global layer: heads %d wide, %d cached, keys as values %v, proportional %v, window %d, scalar %v", g.HeadDim, g.KVHeads, g.KeysAsValues, g.RopeProportional, g.Window, g.Scalar)
	}
	// Per layer: the sliding one 2 heads of 4, the global one 1 of 8.
	if got, want := m.TokenBytes(), int64(2*2*4*2+2*1*8*2); got != want {
		t.Errorf("%d bytes a token, want %d", got, want)
	}
	names := make([]string, 0, len(shapes))
	for n := range shapes {
		names = append(names, n)
	}
	if missing, unclaimed := m.Check(names); len(missing)+len(unclaimed) > 0 {
		t.Errorf("missing %v, unclaimed %v", missing, unclaimed)
	}
	cfg["attention_k_eq_v"] = false
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("a layer without v_proj, attention_k_eq_v false")
	}
}

// Gemma 4 26B-A4B's layer: experts beside the MLP, a router reading the
// stream, each branch normed before and after.
func TestExpertsBesideTheMLPAreASecondBranch(t *testing.T) {
	shapes := map[string][]int{
		"language_model.model.embed_tokens.weight": {64, 16},
		"language_model.model.norm.weight":         {16},
	}
	p := "language_model.model.layers.0."
	for n, sh := range map[string][]int{"input_layernorm.weight": {16}, "post_attention_layernorm.weight": {16}, "pre_feedforward_layernorm.weight": {16},
		"post_feedforward_layernorm.weight": {16}, "pre_feedforward_layernorm_2.weight": {16}, "post_feedforward_layernorm_1.weight": {16},
		"post_feedforward_layernorm_2.weight": {16}, "mlp.gate_proj.weight": {32, 16}, "mlp.up_proj.weight": {32, 16}, "mlp.down_proj.weight": {16, 32},
		"router.proj.weight": {4, 16}, "router.scale": {16}, "router.per_expert_scale": {4},
		"experts.switch_glu.gate_proj.weight": {4, 8, 16}, "experts.switch_glu.up_proj.weight": {4, 8, 16}, "experts.switch_glu.down_proj.weight": {4, 16, 8},
		"self_attn.q_proj.weight": {16, 16}, "self_attn.k_proj.weight": {8, 16}, "self_attn.v_proj.weight": {8, 16},
		"self_attn.o_proj.weight": {16, 16}, "self_attn.q_norm.weight": {4}, "self_attn.k_norm.weight": {4}} {
		shapes[p+n] = sh
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "head_dim": 4.0, "num_hidden_layers": 1.0,
		"rms_norm_eps": 1e-6, "hidden_activation": "gelu_pytorch_tanh", "rope_theta": 1e6, "tie_word_embeddings": true,
		"enable_moe_block": true, "num_experts": 4.0, "top_k_experts": 2.0, "moe_intermediate_size": 8.0}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	l := m.Layers[0]
	if l.Side.Kind != StackedExperts || l.Router.Kind != Router || l.FFN.Kind != MLP || l.SideNorm.Kind == "" || l.FFNMidNorm.Kind == "" || l.SideOutNorm.Kind == "" {
		t.Errorf("the layer: %+v", l)
	}
	if m.Experts != 4 || m.ExpertsPerToken != 2 || !m.NormTopk {
		t.Errorf("%d experts, %d a token, renormalized %v", m.Experts, m.ExpertsPerToken, m.NormTopk)
	}
	names := make([]string, 0, len(shapes))
	for n := range shapes {
		names = append(names, n)
	}
	if missing, unclaimed := m.Check(names); len(missing)+len(unclaimed) > 0 {
		t.Errorf("missing %v, unclaimed %v", missing, unclaimed)
	}
	cfg["enable_moe_block"] = false
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("experts beside the MLP, enable_moe_block false")
	}
}

// Which norm is which, by the names beside it: OLMo 2's and EXAONE 4's
// post-norm layer, GLM-4's four norms, AFMoE's.
func TestNormsAreReadByTheNamesBesideThem(t *testing.T) {
	for _, c := range []struct {
		name                       string
		norms                      []string
		in, post, mixerOut, ffnOut string
	}{
		{"post-norm", []string{"post_attention_layernorm", "post_feedforward_layernorm"}, "", "", "post_attention_layernorm", "post_feedforward_layernorm"},
		{"glm4", []string{"input_layernorm", "post_self_attn_layernorm", "post_attention_layernorm", "post_mlp_layernorm"}, "input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm"},
		{"afmoe", []string{"input_layernorm", "post_attention_layernorm", "pre_mlp_layernorm", "post_mlp_layernorm"}, "input_layernorm", "pre_mlp_layernorm", "post_attention_layernorm", "post_mlp_layernorm"},
		{"llama", []string{"input_layernorm", "post_attention_layernorm"}, "input_layernorm", "post_attention_layernorm", "", ""},
		{"lfm3", []string{"operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"}, "input_layernorm", "post_attention_layernorm", "post_self_attn_layernorm", "post_feedforward_layernorm"},
	} {
		shapes := map[string][]int{"model.embed_tokens.weight": {64, 16}, "model.norm.weight": {16}, "lm_head.weight": {64, 16}}
		p := "model.layers.0."
		for n, sh := range map[string][]int{"mlp.gate_proj.weight": {32, 16}, "mlp.up_proj.weight": {32, 16}, "mlp.down_proj.weight": {16, 32},
			"self_attn.q_proj.weight": {16, 16}, "self_attn.k_proj.weight": {8, 16}, "self_attn.v_proj.weight": {8, 16}, "self_attn.o_proj.weight": {16, 16}} {
			shapes[p+n] = sh
		}
		for _, n := range c.norms {
			shapes[p+n+".weight"] = []int{16}
		}
		cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 1.0,
			"rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1e4}
		m, err := Infer(cfg, shapes)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		l := m.Layers[0]
		path := func(b Block) string {
			if b.Kind == "" {
				return ""
			}
			return strings.TrimPrefix(b.Path, "model.layers.0.")
		}
		if got := []string{path(l.InputNorm), path(l.PostNorm), path(l.MixerOutNorm), path(l.FFNOutNorm)}; !slices.Equal(got, []string{c.in, c.post, c.mixerOut, c.ffnOut}) {
			t.Errorf("%s: input, before the feed-forward, after the mixer, after the feed-forward: %q", c.name, got)
		}
	}
}

// A layer type's own partial_rotary_factor in rope_parameters (LFM3's
// full_attention) is that type's layers' share; the other type rotates the
// whole head.
func TestALayerTypeRotatesItsOwnShare(t *testing.T) {
	shapes := map[string][]int{"model.embed_tokens.weight": {64, 16}, "model.norm.weight": {16}, "lm_head.weight": {64, 16}}
	for i := 0; i < 2; i++ {
		p := "model.layers." + strconv.Itoa(i) + "."
		for n, sh := range map[string][]int{"mlp.gate_proj.weight": {32, 16}, "mlp.up_proj.weight": {32, 16}, "mlp.down_proj.weight": {16, 32},
			"self_attn.q_proj.weight": {16, 16}, "self_attn.k_proj.weight": {8, 16}, "self_attn.v_proj.weight": {8, 16}, "self_attn.o_proj.weight": {16, 16},
			"input_layernorm.weight": {16}, "post_attention_layernorm.weight": {16}} {
			shapes[p+n] = sh
		}
	}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 2.0,
		"rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 1e6, "rope_local_base_freq": 1e4, "sliding_window": 8.0,
		"layer_types": []any{"sliding_attention", "full_attention"},
		"rope_parameters": map[string]any{
			"full_attention":    map[string]any{"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
			"sliding_attention": map[string]any{"rope_type": "default", "rope_theta": 1e4},
		}}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if got := []float64{m.Layers[0].RopePartial, m.Layers[1].RopePartial}; !slices.Equal(got, []float64{0, 0.5}) {
		t.Errorf("each layer's share: %v, want [0 0.5]", got)
	}
	if m.RotaryFraction != 0 {
		t.Errorf("the model's share %v, want the whole head", m.RotaryFraction)
	}
	cfg["rope_parameters"].(map[string]any)["full_attention"].(map[string]any)["partial_rotary_factor"] = 0.3
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("a share of 1.2 dimensions of 4 was read")
	}
}

// Ling 2.0's names (word_embeddings, a fused query_key_value with dense,
// query_layernorm, a gate holding the router's gate_proj and expert_bias)
// are read as its blocks', and its groups route as DeepSeek V3's.
func TestLingsNamesAndGroupsAreRead(t *testing.T) {
	shapes := map[string][]int{
		"model.word_embeddings.weight": {64, 16},
		"model.norm.weight":            {16},
		"lm_head.weight":               {64, 16},
	}
	for i := 0; i < 2; i++ {
		l := "model.layers." + strconv.Itoa(i) + "."
		shapes[l+"input_layernorm.weight"] = []int{16}
		shapes[l+"post_attention_layernorm.weight"] = []int{16}
		shapes[l+"attention.query_key_value.weight"] = []int{32, 16}
		shapes[l+"attention.dense.weight"] = []int{16, 16}
		shapes[l+"attention.query_layernorm.weight"] = []int{4}
		shapes[l+"attention.key_layernorm.weight"] = []int{4}
	}
	shapes["model.layers.0.mlp.gate_proj.weight"] = []int{32, 16}
	shapes["model.layers.0.mlp.up_proj.weight"] = []int{32, 16}
	shapes["model.layers.0.mlp.down_proj.weight"] = []int{16, 32}
	shapes["model.layers.1.mlp.gate.gate_proj.weight"] = []int{8, 16}
	shapes["model.layers.1.mlp.gate.expert_bias"] = []int{8}
	for _, p := range []string{"gate_proj", "up_proj", "down_proj"} {
		shapes["model.layers.1.mlp.switch_mlp."+p+".weight"] = []int{8, 8, 16}
		shapes["model.layers.1.mlp.shared_experts."+p+".weight"] = []int{8, 16}
	}
	shapes["model.layers.1.mlp.switch_mlp.down_proj.weight"] = []int{8, 16, 8}
	shapes["model.layers.1.mlp.shared_experts.down_proj.weight"] = []int{16, 8}
	cfg := Config{"hidden_size": 16.0, "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "num_hidden_layers": 2.0, "head_dim": 4.0,
		"rms_norm_eps": 1e-6, "num_experts": 8.0, "num_experts_per_tok": 2.0, "norm_topk_prob": true, "first_k_dense_replace": 1.0,
		"moe_router_enable_expert_bias": true, "score_function": "sigmoid", "routed_scaling_factor": 2.5, "n_group": 4.0, "topk_group": 2.0,
		"use_qk_norm": true, "partial_rotary_factor": 0.5}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].Mixer.Kind != FusedAttention || m.Layers[1].FFN.Kind != RoutedExperts || !m.ExpertSigmoid {
		t.Fatalf("mixer %s, feed-forward %s, sigmoid %v", m.Layers[0].Mixer.Kind, m.Layers[1].FFN.Kind, m.ExpertSigmoid)
	}
	if m.ExpertGroups != 4 || m.ExpertTopGroups != 2 {
		t.Errorf("groups %d, top groups %d", m.ExpertGroups, m.ExpertTopGroups)
	}
	for from, to := range map[string]string{
		"model.word_embeddings.weight":                    "model.embed_tokens.weight",
		"model.layers.1.mlp.gate.gate_proj.weight":        "model.layers.1.mlp.gate.weight",
		"model.layers.1.mlp.gate.expert_bias":             "model.layers.1.mlp.gate.e_score_correction_bias",
		"model.layers.0.attention.dense.weight":           "model.layers.0.attention.o_proj.weight",
		"model.layers.0.attention.query_key_value.weight": "model.layers.0.attention.qkv_proj.weight",
		"model.layers.0.attention.key_layernorm.weight":   "model.layers.0.attention.k_norm.weight",
	} {
		if got := m.Renames[from]; got != to {
			t.Errorf("%s read as %q, want %q", from, got, to)
		}
	}
	cfg["score_function"] = "softmax"
	cfg["moe_router_enable_expert_bias"] = nil
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("groups over a softmax's scores")
	}
}

// Gemma 3n's stack: four parallel streams mixed by each layer, a low-rank
// branch beside the attention, per-layer inputs, the last layers reading the
// keys and values of the last of their type before them, and sparse MLP
// gates.
func TestGemma3nsStreamsAndSharedLayersAreRead(t *testing.T) {
	const L, H, W, n = 6, 16, 4, 4
	r := "model.language_model."
	shapes := map[string][]int{
		r + "embed_tokens.weight": {64, H}, r + "norm.weight": {H},
		r + "embed_tokens_per_layer.weight": {60, L * W}, r + "per_layer_model_projection.weight": {L * W, H},
		r + "per_layer_projection_norm.weight": {W},
	}
	for i := 0; i < n-1; i++ {
		shapes[r+"altup_projections."+strconv.Itoa(i)+".weight"] = []int{H, H}
		shapes[r+"altup_unembed_projections."+strconv.Itoa(i)+".weight"] = []int{H, H}
	}
	types := []any{"sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"}
	for i := 0; i < L; i++ {
		p := r + "layers." + strconv.Itoa(i) + "."
		for name, sh := range map[string][]int{"input_layernorm.weight": {H}, "post_attention_layernorm.weight": {H}, "pre_feedforward_layernorm.weight": {H},
			"post_feedforward_layernorm.weight": {H}, "mlp.gate_proj.weight": {32, H}, "mlp.up_proj.weight": {32, H}, "mlp.down_proj.weight": {H, 32},
			"self_attn.q_proj.weight": {16, H}, "self_attn.k_proj.weight": {8, H}, "self_attn.v_proj.weight": {8, H}, "self_attn.o_proj.weight": {H, 16},
			"self_attn.q_norm.weight": {4}, "self_attn.k_norm.weight": {4},
			"laurel.linear_left.weight": {2, H}, "laurel.linear_right.weight": {H, 2}, "laurel.post_laurel_norm.weight": {H},
			"altup.correct_output_scale": {H}, "altup.correction_coefs.weight": {n, n}, "altup.prediction_coefs.weight": {n * n, n},
			"altup.modality_router.weight": {n, H}, "altup.router_norm.weight": {H},
			"per_layer_input_gate.weight": {W, H}, "per_layer_projection.weight": {H, W}, "post_per_layer_input_norm.weight": {H}} {
			shapes[p+name] = sh
		}
	}
	cfg := Config{"hidden_size": float64(H), "num_attention_heads": 4.0, "num_key_value_heads": 2.0, "head_dim": 4.0, "num_hidden_layers": float64(L),
		"rms_norm_eps": 1e-6, "hidden_activation": "gelu_pytorch_tanh", "sliding_window": 8.0, "layer_types": types,
		"rope_theta": 1e6, "rope_local_base_freq": 1e4, "query_pre_attn_scalar": 4.0, "final_logit_softcapping": 30.0, "vocab_size": 64.0,
		"num_kv_shared_layers": 3.0, "hidden_size_per_layer_input": float64(W), "vocab_size_per_layer_input": 60.0,
		"altup_num_inputs": float64(n), "altup_active_idx": 0.0, "altup_coef_clip": 120.0, "altup_correct_scale": true, "altup_lr_multiplier": 1.0,
		"laurel_rank": 2.0, "activation_sparsity_pattern": []any{0.95, 0.95, 0.0, 0.0, 0.0, 0.0}}
	if u := cfg.Unread(); len(u) > 0 {
		t.Errorf("keys no block reads: %v", u)
	}
	m, err := Infer(cfg, shapes)
	if err != nil {
		t.Fatal(err)
	}
	if p := m.PerLayer; p == nil || p.Width != W || p.Vocab != 60 || p.Proj.Path != "model.per_layer_model_projection" {
		t.Errorf("per-layer inputs %+v", p)
	}
	if m.AltUpStreams != n || len(m.AltUpProj) != n-1 || len(m.AltUpUnembed) != n-1 || m.AltUpClip != 120 || !m.AltUpScale {
		t.Errorf("streams %d, projections %d and %d, clip %v, scale %v", m.AltUpStreams, len(m.AltUpProj), len(m.AltUpUnembed), m.AltUpClip, m.AltUpScale)
	}
	// Layers 3 to 5 share: the sliding ones layer 1's, the full one layer 2's.
	for i, want := range []int{-1, -1, -1, 1, 1, 2} {
		l := m.Layers[i]
		if l.KVShared != (want >= 0) || want >= 0 && l.KVFrom != want {
			t.Errorf("layer %d: shared %v from %d, want from %d", i, l.KVShared, l.KVFrom, want)
		}
		if l.Laurel.Kind != Laurel || l.AltUp.Kind != AltUp || l.PerLayer.Kind != PerLayerGate || l.PerLayer.Path != "model.layers."+strconv.Itoa(i) {
			t.Errorf("layer %d: laurel %v, altup %v, per-layer %v", i, l.Laurel, l.AltUp, l.PerLayer)
		}
		if sp := []float64{0.95, 0.95, 0, 0, 0, 0}[i]; l.ActSparsity != sp {
			t.Errorf("layer %d: sparsity %v, want %v", i, l.ActSparsity, sp)
		}
	}
	names := make([]string, 0, len(shapes))
	for n := range shapes {
		names = append(names, n)
	}
	if missing, unclaimed := m.Check(names); len(missing)+len(unclaimed) > 0 {
		t.Errorf("missing %v, unclaimed %v", missing, unclaimed)
	}
	// Streams without the layers' mixing, or the layers' without the streams.
	cfg["altup_num_inputs"] = 1.0
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("layers mixing streams, altup_num_inputs 1")
	}
	cfg["altup_num_inputs"], cfg["num_kv_shared_layers"] = float64(n), 6.0
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("every layer shared")
	}
	cfg["num_kv_shared_layers"] = 3.0

	// The shared layers' keys' and values' projections dropped (MLX's Gemma
	// 4 E2B and E4B), on one stream: the same layers, each the source's heads.
	for i := 3; i < L; i++ {
		for _, name := range []string{"k_proj", "v_proj", "k_norm"} {
			delete(shapes, r+"layers."+strconv.Itoa(i)+".self_attn."+name+".weight")
		}
	}
	for k := range shapes {
		if strings.Contains(k, "altup") || strings.Contains(k, "laurel") {
			delete(shapes, k)
		}
	}
	for _, k := range []string{"altup_num_inputs", "altup_active_idx", "altup_coef_clip", "altup_correct_scale", "altup_lr_multiplier", "laurel_rank"} {
		delete(cfg, k)
	}
	if m, err = Infer(cfg, shapes); err != nil {
		t.Fatal(err)
	}
	for i, want := range []int{-1, -1, -1, 1, 1, 2} {
		l := m.Layers[i]
		if l.KVShared != (want >= 0) || want >= 0 && (l.KVFrom != want || l.Mixer.Kind != SharedAttention) {
			t.Errorf("layer %d: %s, shared %v from %d, want from %d", i, l.Mixer.Kind, l.KVShared, l.KVFrom, want)
		}
	}
	if m.AltUpStreams > 1 || m.PerLayer == nil {
		t.Errorf("streams %d, per-layer inputs %v", m.AltUpStreams, m.PerLayer)
	}
	names = names[:0]
	for n := range shapes {
		names = append(names, n)
	}
	if missing, unclaimed := m.Check(names); len(missing)+len(unclaimed) > 0 {
		t.Errorf("one stream: missing %v, unclaimed %v", missing, unclaimed)
	}
	// Without num_kv_shared_layers, a layer with no keys is no mixer.
	delete(cfg, "num_kv_shared_layers")
	if _, err := Infer(cfg, shapes); err == nil {
		t.Error("layers with queries only, and no num_kv_shared_layers")
	}
}
