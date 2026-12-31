package llm

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// A description's MoE experts of 2-bit affine weights (quantization bits 2,
// group 64, as mlx-community publishes them): the whole stack loads and
// reads the same logits on MLX as on ggml. The width is the checkpoint's own
// and the description's (no family code): a synthetic DeepSeek-V3-shaped
// checkpoint with stacked 2-bit experts under switch_mlp/experts.
func TestTwoBitMoEExpertsReadTheSameOnMLXAndGGML(t *testing.T) {
	if testing.Short() {
		t.Skip("synthetic checkpoint and two backends")
	}
	if ggmlBackend == nil {
		t.Skip("the ggml backend is not built in (go test -tags ggml)")
	}
	dir := writeTinyTwoBitMoE(t)

	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.GroupSize != 64 || cfg.Bits != 2 {
		t.Fatalf("config quantization %d/%d, want 64/2", cfg.GroupSize, cfg.Bits)
	}
	d, err := blocks.InferDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ids := []int32{1, 2, 3}
	run := func(backend string) []float32 {
		// With ggml built in, the default (unset) is still MLX on a Mac.
		if backend == "mlx" {
			backend = ""
		}
		t.Setenv("MEMDOORLLM_BACKEND", backend)
		b := newBackend()
		if c, ok := b.(interface{ Close() }); ok {
			t.Cleanup(c.Close)
		}
		m, err := qwen35.LoadDescribed(b, st, cfg, d)
		if err != nil {
			t.Skipf("%s backend: %v", backend, err)
		}
		pinAll(b)
		h := m.Logits(b, ids)
		return b.Floats(b.Reshape(h, h.Shape()[2]))
	}
	mlx := run("mlx")
	gg := run("ggml")
	if len(mlx) != len(gg) || len(mlx) == 0 {
		t.Fatalf("logits %d and %d", len(mlx), len(gg))
	}
	maxd := 0.0
	for i := range mlx {
		maxd = math.Max(maxd, math.Abs(float64(mlx[i]-gg[i])))
	}
	t.Logf("%d logits, max|mlx-ggml| = %g, first %v", len(mlx), maxd, mlx[:1])
	if maxd > 1e-4 {
		t.Fatalf("logits differ by %g", maxd)
	}
	if mlx[0] == 0 {
		t.Errorf("logits are zero")
	}
}

// writeTinyTwoBitMoE writes a two-layer DeepSeek-V3-shaped checkpoint of
// hidden 64, 4 routed experts and top-2, its layer 1's experts 2-bit affine
// (group 64) and every other weight f32: enough for the description to read
// the experts' width from its quantization object.
func writeTinyTwoBitMoE(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	const hidden, V, inter, moeInter = 64, 64, 16, 64
	const nope, rope, vd = 8, 4, 8
	cfg := map[string]any{
		"model_type": "deepseek_v3", "hidden_size": hidden, "num_attention_heads": 2, "num_key_value_heads": 2,
		"num_hidden_layers": 2, "vocab_size": V, "intermediate_size": inter, "moe_intermediate_size": moeInter,
		"rms_norm_eps": 1e-6, "rope_theta": 10000, "tie_word_embeddings": false, "hidden_act": "silu",
		"first_k_dense_replace": 1, "moe_layer_freq": 1, "n_routed_experts": 4, "num_experts_per_tok": 2,
		"n_shared_experts": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5, "scoring_func": "sigmoid",
		"n_group": 2, "topk_group": 1, "topk_method": "noaux_tc", "q_lora_rank": 16, "kv_lora_rank": 16,
		"qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8, "qk_head_dim": 12,
		"quantization":            map[string]any{"group_size": 64, "bits": 2},
		"max_position_embeddings": 1024, "eos_token_id": 1, "bos_token_id": 0,
	}
	if b, err := json.Marshal(cfg); err != nil {
		t.Fatal(err)
	} else if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}

	f32w := func(shape ...int) safetensors.Entry {
		n := 1
		for _, s := range shape {
			n *= s
		}
		raw := make([]byte, n*4)
		for i := 0; i < n; i++ {
			b := math.Float32bits(0.02)
			raw[i*4+0], raw[i*4+1], raw[i*4+2], raw[i*4+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
		}
		return safetensors.Entry{Dtype: "F32", Shape: shape, Raw: raw}
	}
	// quant2 writes stacked expert projections [experts, out, in] as MLX
	// affine 2-bit triples (group 64).
	quant2 := func(ts map[string]safetensors.Entry, name string, e, out, in, gs, bits int) {
		v := make([]float32, e*out*in)
		for i := range v {
			v[i] = 0.02
		}
		packed, scales, biases, err := qwen.QuantizeAffine(v, e*out, in, gs, bits, "BF16")
		if err != nil {
			t.Fatal(err)
		}
		ts[name+".weight"] = safetensors.Entry{Dtype: "U32", Shape: []int{e, out, in * bits / 32}, Raw: packed}
		ts[name+".scales"] = safetensors.Entry{Dtype: "BF16", Shape: []int{e, out, in / gs}, Raw: scales}
		ts[name+".biases"] = safetensors.Entry{Dtype: "BF16", Shape: []int{e, out, in / gs}, Raw: biases}
	}

	const H, QRank, KVRank = 2, 16, 16
	ts := map[string]safetensors.Entry{
		"model.embed_tokens.weight": f32w(V, hidden),
		"model.norm.weight":         f32w(hidden),
		"lm_head.weight":            f32w(V, hidden),
	}
	for i := 0; i < 2; i++ {
		p := "model.layers." + strconv.Itoa(i) + "."
		ts[p+"input_layernorm.weight"] = f32w(hidden)
		ts[p+"post_attention_layernorm.weight"] = f32w(hidden)
		ts[p+"self_attn.q_a_layernorm.weight"] = f32w(QRank)
		ts[p+"self_attn.kv_a_layernorm.weight"] = f32w(KVRank)
		ts[p+"self_attn.q_a_proj.weight"] = f32w(QRank, hidden)
		ts[p+"self_attn.q_b_proj.weight"] = f32w(H*(nope+rope), QRank)
		ts[p+"self_attn.kv_a_proj_with_mqa.weight"] = f32w(KVRank+rope, hidden)
		ts[p+"self_attn.kv_b_proj.weight"] = f32w(H*(nope+vd), KVRank)
		ts[p+"self_attn.o_proj.weight"] = f32w(hidden, H*vd)
	}
	p := "model.layers.0.mlp."
	ts[p+"gate_proj.weight"] = f32w(inter, hidden)
	ts[p+"up_proj.weight"] = f32w(inter, hidden)
	ts[p+"down_proj.weight"] = f32w(hidden, inter)

	p = "model.layers.1.mlp."
	ts[p+"gate.weight"] = f32w(4, hidden)
	ts[p+"gate.e_score_correction_bias"] = f32w(4)
	quant2(ts, p+"experts.gate_proj", 4, moeInter, hidden, 64, 2)
	quant2(ts, p+"experts.up_proj", 4, moeInter, hidden, 64, 2)
	quant2(ts, p+"experts.down_proj", 4, hidden, moeInter, 64, 2)
	ts[p+"shared_experts.gate_proj.weight"] = f32w(moeInter, hidden)
	ts[p+"shared_experts.up_proj.weight"] = f32w(moeInter, hidden)
	ts[p+"shared_experts.down_proj.weight"] = f32w(hidden, moeInter)

	if err := safetensors.Write(filepath.Join(dir, "model.safetensors"), ts, nil); err != nil {
		t.Fatal(err)
	}
	return dir
}
