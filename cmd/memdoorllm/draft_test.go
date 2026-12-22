package main

import (
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// THE DRAFT LAYERS ARE WRITTEN AS THE CONVERSION WRITES THE MODEL'S OWN.
//
// A norm is stored plus one, a hyper-connection's block inject as the last
// rows of its down projection, the experts' gate_up_proj as gate_proj (its
// first half of rows) and up_proj, the router as it is, and the rest
// quantized: what Qwen4-35B-A3B's MLX conversion holds of its layer 3
// against the base checkpoint's.
func TestTheDraftLayersAreWrittenAsTheConversionWritesTheModelsOwn(t *testing.T) {
	enc := func(v []float32) []byte {
		raw, err := safetensors.EncodeFloats("BF16", v)
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	seq := func(n int, f func(i int) float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = f(i)
		}
		return v
	}
	const E, I, H = 2, 4, 64
	src := map[string]safetensors.Entry{
		"mtp.layers.0.self_attn.q_norm.weight":                            {Dtype: "BF16", Shape: []int{4}, Raw: enc([]float32{0, 0.5, -0.25, 1})},
		"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": {Dtype: "BF16", Shape: []int{2, H}, Raw: enc(seq(2*H, func(i int) float32 { return 0 }))},
		"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight":   {Dtype: "BF16", Shape: []int{4, H}, Raw: enc(seq(4*H, func(i int) float32 { return 1 }))},
		"mtp.layers.0.mlp.gate.weight":                                    {Dtype: "BF16", Shape: []int{E, H}, Raw: enc(seq(E*H, func(i int) float32 { return 0.5 }))},
		"mtp.layers.0.mlp.experts.gate_up_proj":                           {Dtype: "BF16", Shape: []int{E, 2 * I, H}, Raw: enc(seq(E*2*I*H, func(i int) float32 { return float32((i / H) % (2 * I) / I) }))},
		"mtp.layers.0.mlp.experts.down_proj":                              {Dtype: "BF16", Shape: []int{E, H, H}, Raw: enc(seq(E*H*H, func(i int) float32 { return 0.25 }))},
		"mtp.pre_fc_norm_hidden.weight":                                   {Dtype: "BF16", Shape: []int{2}, Raw: enc([]float32{-1, 2})},
	}
	out, err := mtpLayout(src, 64, 4)
	if err != nil {
		t.Fatal(err)
	}
	norm, _ := safetensors.DecodeFloats("BF16", out["mtp.layers.0.self_attn.q_norm.weight"].Raw)
	if !slices.Equal(norm, []float32{1, 1.5, 0.75, 2}) {
		t.Errorf("the norm: %v, want its weights plus one", norm)
	}
	if h, _ := safetensors.DecodeFloats("BF16", out["mtp.pre_fc_norm_hidden.weight"].Raw); !slices.Equal(h, []float32{0, 3}) {
		t.Errorf("the hidden norm: %v", h)
	}
	if s := out["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"].Shape; !slices.Equal(s, []int{6, H / 8}) {
		t.Errorf("the down projection with its inject: %v, want [6 %d]", s, H/8)
	}
	if _, ok := out["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"]; ok {
		t.Error("the block inject is written apart")
	}
	if e := out["mtp.layers.0.mlp.gate.weight"]; e.Dtype != "BF16" || !slices.Equal(e.Shape, []int{E, H}) {
		t.Errorf("the router: %s %v, want as it was", e.Dtype, e.Shape)
	}
	for name, want := range map[string]float32{"gate_proj": 0, "up_proj": 1} {
		p := "mtp.layers.0.mlp.switch_mlp." + name
		w, s, bi := out[p+".weight"], out[p+".scales"], out[p+".biases"]
		if !slices.Equal(w.Shape, []int{E, I, H / 8}) || !slices.Equal(s.Shape, []int{E, I, 1}) {
			t.Fatalf("%s: %v %v", name, w.Shape, s.Shape)
		}
		sc, _ := safetensors.DecodeFloats("BF16", s.Raw)
		bv, _ := safetensors.DecodeFloats("BF16", bi.Raw)
		if got := sc[0]*float32(w.Raw[0]&15) + bv[0]; got != want {
			t.Errorf("%s's first value: %v, want %v (the first half of gate_up_proj's rows is the gate)", name, got, want)
		}
	}
	if _, ok := out["mtp.layers.0.mlp.switch_mlp.down_proj.scales"]; !ok {
		t.Error("the experts' down projection is not quantized")
	}
}
