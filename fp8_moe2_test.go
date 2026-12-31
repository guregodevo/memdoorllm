package llm

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// A description's MoE experts of 2-bit affine weights (quantization bits 2,
// group 64): the whole stack loads and reads the same logits on MLX as on
// ggml. The width is the checkpoint's own and the description's (no family
// code): a synthetic checkpoint with stacked 2-bit experts, each expert's
// weights its own and the router's too, so a weight read at another width or
// a token sent to another expert changes the logits.
func TestTwoBitMoEExpertsReadTheSameOnMLXAndGGML(t *testing.T) {
	if testing.Short() {
		t.Skip("synthetic checkpoint and two backends")
	}
	if ggmlBackend == nil {
		t.Skip("the ggml backend is not built in (go test -tags ggml)")
	}
	dir := writeTinyMoE(t, "2bit")
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.GroupSize != 64 || cfg.Bits != 2 {
		t.Fatalf("config quantization %d/%d, want 64/2", cfg.GroupSize, cfg.Bits)
	}
	mlx := tinyMoELogits(t, dir, "")
	gg := tinyMoELogits(t, dir, "ggml")
	sameLogits(t, "mlx and ggml", mlx, gg, 1e-4)
	// The same values kept dense: what the 2-bit words must decode to.
	sameLogits(t, "2-bit and the values it holds", mlx, tinyMoELogits(t, writeTinyMoE(t, "2bit-dense"), ""), 1e-4)
}

// A checkpoint's fp8 experts with block scales (numbered, F8_E4M3 beside a
// .weight_scale_inv, quantization_config naming the block's side) read the
// logits of the same values kept in bf16, on every backend built in that
// routes experts (engine.LoopOps: MLX, and ggml with -tags ggml; the
// portable one does not). The values are exact in bf16 (e4m3 times a power
// of two), so on one backend the two checkpoints hold the same weights and
// give the same logits.
func TestFP8ExpertsReadAsTheirValuesOnEveryBackend(t *testing.T) {
	if testing.Short() {
		t.Skip("synthetic checkpoints on every backend")
	}
	backends := []string{}
	t.Setenv("MEMDOORLLM_BACKEND", "")
	b := newBackend()
	if _, ok := b.(engine.LoopOps); ok {
		backends = append(backends, "")
	}
	if c, ok := b.(interface{ Close() }); ok {
		c.Close()
	}
	if ggmlBackend != nil {
		backends = append(backends, "ggml")
	}
	if len(backends) == 0 {
		t.Skip("no backend built in routes experts")
	}
	fp8, wide := writeTinyMoE(t, "fp8"), writeTinyMoE(t, "bf16")
	// Other experts under the same router, embedding and head give other
	// logits: the experts' weights show in what is compared below.
	other := tinyMoELogits(t, writeTinyMoE(t, "2bit-dense"), backends[0])
	var first []float32
	for _, backend := range backends {
		got := tinyMoELogits(t, fp8, backend)
		sameLogits(t, "fp8 and its values in bf16 on backend "+strconv.Quote(backend), got, tinyMoELogits(t, wide, backend), 0)
		if first == nil {
			first = got
		}
		sameLogits(t, "backend "+strconv.Quote(backend)+" and the first", got, first, 1e-4)
	}
	far := 0.0
	for i := range first {
		far = math.Max(far, math.Abs(float64(first[i]-other[i])))
	}
	if far < 1e-3 { // ten times what the backends may differ by
		t.Errorf("other experts move the logits by %g only: the experts do not show in them", far)
	}
}

// tinyMoELogits is the last token's logits of the checkpoint in dir, read
// from its description on a backend ("" the default, "ggml").
func tinyMoELogits(t *testing.T, dir, backend string) []float32 {
	t.Helper()
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	d, err := blocks.InferDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	t.Setenv("MEMDOORLLM_BACKEND", backend)
	b := newBackend()
	if c, ok := b.(interface{ Close() }); ok {
		t.Cleanup(c.Close)
	}
	m, err := qwen35.LoadDescribed(b, st, cfg, d)
	if err != nil {
		t.Fatalf("backend %q: %v", backend, err)
	}
	pinAll(b)
	h := m.Logits(b, []int32{1, 2, 3})
	return b.Floats(b.Reshape(h, h.Shape()[2]))
}

// sameLogits fails unless a and b are as many logits, not all one value,
// within tol of each other.
func sameLogits(t *testing.T, what string, a, b []float32, tol float64) {
	t.Helper()
	if len(a) != len(b) || len(a) == 0 {
		t.Fatalf("%s: %d and %d logits", what, len(a), len(b))
	}
	maxd, lo, hi := 0.0, a[0], a[0]
	for i := range a {
		maxd = math.Max(maxd, math.Abs(float64(a[i]-b[i])))
		lo, hi = min(lo, a[i]), max(hi, a[i])
	}
	t.Logf("%s: %d logits from %g to %g, max difference %g", what, len(a), lo, hi, maxd)
	if maxd > tol || math.IsNaN(maxd) {
		t.Fatalf("%s: logits differ by %g", what, maxd)
	}
	if hi-lo < 1e-3 {
		t.Errorf("%s: the logits are all %g", what, lo)
	}
}

// writeTinyMoE writes a two-layer synthetic checkpoint of hidden 64, 4
// routed experts and top-2, its layer 1's experts in the form asked and
// every other weight f32. Each expert's weights are its own, and the
// router's and the embedding's are random, so the experts chosen and the
// values read both show in the logits.
//
//	"2bit"        stacked, 2-bit affine in groups of 64 (config quantization)
//	"2bit-dense"  the same values, stacked f32
//	"fp8"         numbered, F8_E4M3 with a .weight_scale_inv a block of 48
//	              (the last block of a row and a column short)
//	"bf16"        the fp8 ones' values, numbered bf16
func writeTinyMoE(t *testing.T, form string) string {
	t.Helper()
	dir := t.TempDir()
	const hidden, V, inter, moeInter, E = 64, 64, 16, 64, 4
	const nope, rope, vd = 8, 4, 8
	const block = 48
	cfg := map[string]any{
		"model_type": "synthetic_moe", "hidden_size": hidden, "num_attention_heads": 2, "num_key_value_heads": 2,
		"num_hidden_layers": 2, "vocab_size": V, "intermediate_size": inter, "moe_intermediate_size": moeInter,
		"rms_norm_eps": 1e-6, "rope_theta": 10000, "tie_word_embeddings": false, "hidden_act": "silu",
		"first_k_dense_replace": 1, "moe_layer_freq": 1, "n_routed_experts": E, "num_experts_per_tok": 2,
		"n_shared_experts": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5, "scoring_func": "sigmoid",
		"n_group": 2, "topk_group": 1, "topk_method": "noaux_tc", "q_lora_rank": 16, "kv_lora_rank": 16,
		"qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8, "qk_head_dim": 12,
		"max_position_embeddings": 1024, "eos_token_id": 1, "bos_token_id": 0,
	}
	switch form {
	case "2bit":
		cfg["quantization"] = map[string]any{"group_size": 64, "bits": 2}
	case "fp8":
		cfg["quantization_config"] = map[string]any{"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": []int{block, block}}
	}
	if b, err := json.Marshal(cfg); err != nil {
		t.Fatal(err)
	} else if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}

	numel := func(shape []int) int {
		n := 1
		for _, s := range shape {
			n *= s
		}
		return n
	}
	f32raw := func(v []float32) []byte {
		raw := make([]byte, 4*len(v))
		for i, f := range v {
			b := math.Float32bits(f)
			raw[i*4+0], raw[i*4+1], raw[i*4+2], raw[i*4+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
		}
		return raw
	}
	f32w := func(shape ...int) safetensors.Entry {
		v := make([]float32, numel(shape))
		for i := range v {
			v[i] = 0.02
		}
		return safetensors.Entry{Dtype: "F32", Shape: shape, Raw: f32raw(v)}
	}
	ones := func(n int) safetensors.Entry { // a norm that scales nothing
		v := make([]float32, n)
		for i := range v {
			v[i] = 1
		}
		return safetensors.Entry{Dtype: "F32", Shape: []int{n}, Raw: f32raw(v)}
	}
	rng := rand.New(rand.NewSource(568))
	rnd := func(scale float32, shape ...int) safetensors.Entry {
		v := make([]float32, numel(shape))
		for i := range v {
			v[i] = scale * float32(rng.NormFloat64())
		}
		return safetensors.Entry{Dtype: "F32", Shape: shape, Raw: f32raw(v)}
	}

	const H, QRank, KVRank = 2, 16, 16
	ts := map[string]safetensors.Entry{
		"model.embed_tokens.weight": rnd(1, V, hidden),
		"model.norm.weight":         ones(hidden),
		"lm_head.weight":            rnd(0.1, V, hidden),
	}
	for i := 0; i < 2; i++ {
		p := "model.layers." + strconv.Itoa(i) + "."
		ts[p+"input_layernorm.weight"] = ones(hidden)
		ts[p+"post_attention_layernorm.weight"] = ones(hidden)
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
	ts[p+"gate.weight"] = rnd(1, E, hidden)
	ts[p+"gate.e_score_correction_bias"] = f32w(E)
	ts[p+"shared_experts.gate_proj.weight"] = f32w(moeInter, hidden)
	ts[p+"shared_experts.up_proj.weight"] = f32w(moeInter, hidden)
	ts[p+"shared_experts.down_proj.weight"] = f32w(hidden, moeInter)
	for _, proj := range []struct {
		name    string
		out, in int
	}{{"gate_proj", moeInter, hidden}, {"up_proj", moeInter, hidden}, {"down_proj", hidden, moeInter}} {
		out, in := proj.out, proj.in
		switch form {
		case "2bit", "2bit-dense":
			// A group's values are its four levels, -2/64 to 1/64, each of
			// them there: the words hold them exactly, and so does f16.
			v := make([]float32, E*out*in)
			for i := range v {
				code := rng.Intn(4)
				if i%64 < 4 {
					code = i % 64
				}
				v[i] = float32(code-2) / 64
			}
			name := p + "experts." + proj.name
			if form == "2bit-dense" {
				ts[name+".weight"] = safetensors.Entry{Dtype: "F32", Shape: []int{E, out, in}, Raw: f32raw(v)}
				continue
			}
			packed, scales, biases, err := qwen.QuantizeAffine(v, E*out, in, 64, 2, "BF16")
			if err != nil {
				t.Fatal(err)
			}
			ts[name+".weight"] = safetensors.Entry{Dtype: "U32", Shape: []int{E, out, in * 2 / 32}, Raw: packed}
			ts[name+".scales"] = safetensors.Entry{Dtype: "BF16", Shape: []int{E, out, in / 64}, Raw: scales}
			ts[name+".biases"] = safetensors.Entry{Dtype: "BF16", Shape: []int{E, out, in / 64}, Raw: biases}
		case "fp8", "bf16":
			bo, bi := (out+block-1)/block, (in+block-1)/block
			for e := 0; e < E; e++ {
				name := p + "experts." + strconv.Itoa(e) + "." + proj.name
				q := make([]byte, out*in)
				for i := range q { // ±0.25 to ±1.875
					q[i] = byte(rng.Intn(2))<<7 | byte(5+rng.Intn(3))<<3 | byte(rng.Intn(8))
				}
				scales := make([]float32, bo*bi)
				for i := range scales {
					scales[i] = float32(math.Ldexp(1, -5-rng.Intn(3)))
				}
				if form == "fp8" {
					ts[name+".weight"] = safetensors.Entry{Dtype: "F8_E4M3", Shape: []int{out, in}, Raw: q}
					ts[name+".weight_scale_inv"] = safetensors.Entry{Dtype: "F32", Shape: []int{bo, bi}, Raw: f32raw(scales)}
					continue
				}
				raw := make([]byte, 2*len(q))
				for i, c := range q {
					h := math.Float32bits(safetensors.E4M3(c)*scales[(i/in/block)*bi+i%in/block]) >> 16 // exact in bf16
					raw[2*i], raw[2*i+1] = byte(h), byte(h>>8)
				}
				ts[name+".weight"] = safetensors.Entry{Dtype: "BF16", Shape: []int{out, in}, Raw: raw}
			}
		default:
			t.Fatalf("no such form %q", form)
		}
	}
	if err := safetensors.Write(filepath.Join(dir, "model.safetensors"), ts, nil); err != nil {
		t.Fatal(err)
	}
	return dir
}
