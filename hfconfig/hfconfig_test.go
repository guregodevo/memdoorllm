package hfconfig

import (
	"encoding/json"
	"testing"
)

// A multimodal checkpoint that left its text sizes at their defaults
// (Gemma 3 4B's) reads them from its class; RoPE written by layer type
// reads as transformers 4's keys.
func TestAConfigReadsItsClassDefaults(t *testing.T) {
	raw := []byte(`{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","hidden_size":2560,"num_hidden_layers":34,
		"rope_scaling":{"factor":8.0,"rope_type":"linear"},"sliding_window":1024}}`)
	out, err := Complete(raw)
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Text map[string]any `json:"text_config"`
	}
	if err := json.Unmarshal(out, &c); err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]any{"rope_theta": 1e6, "rope_local_base_freq": 1e4, "num_attention_heads": 8.0, "num_key_value_heads": 4.0, "head_dim": 256.0,
		"query_pre_attn_scalar": 256.0, "sliding_window": 1024.0, "sliding_window_pattern": 6.0, "hidden_size": 2560.0} {
		if c.Text[k] != want {
			t.Errorf("%s = %v, want %v", k, c.Text[k], want)
		}
	}
	if _, ok := c.Text["layer_types"]; ok {
		t.Error("layer_types filled for 26 layers in a model of 34")
	}
	if _, ok := c.Text["rope_parameters"]; ok {
		t.Error("the class's rope_parameters laid over the config's own rope_scaling")
	}
	// Gemma 2's windows, which its class derives: every other layer.
	out, _ = Complete([]byte(`{"model_type":"gemma2","num_hidden_layers":42}`))
	var g map[string]any
	_ = json.Unmarshal(out, &g)
	if g["sliding_window_pattern"] != 2.0 {
		t.Errorf("Gemma 2's sliding_window_pattern %v, want 2", g["sliding_window_pattern"])
	}
	out, _ = Complete([]byte(`{"model_type":"qwen2","num_hidden_layers":28}`))
	g = nil
	_ = json.Unmarshal(out, &g)
	if p, ok := g["sliding_window_pattern"]; ok {
		t.Errorf("Qwen2's every layer full, given a pattern %v", p)
	}
	// transformers 5's RoPE by layer type.
	raw = []byte(`{"model_type":"gemma3_text","rope_parameters":{"full_attention":{"rope_theta":1000000.0,"rope_type":"default"},
		"sliding_attention":{"rope_theta":10000.0,"rope_type":"default"}}}`)
	out, _ = Complete(raw)
	var flat map[string]any
	_ = json.Unmarshal(out, &flat)
	if flat["rope_theta"] != 1e6 || flat["rope_local_base_freq"] != 1e4 || flat["rope_scaling"] != nil {
		t.Errorf("rope_theta %v, rope_local_base_freq %v, rope_scaling %v", flat["rope_theta"], flat["rope_local_base_freq"], flat["rope_scaling"])
	}
}

// A setting the config gives under one name takes no default under
// another: Qwen3-VL-MoE's num_experts 128, its class's num_local_experts 60.
func TestASettingGivenByOneNameTakesNoDefaultByAnother(t *testing.T) {
	out, err := Complete([]byte(`{"model_type":"qwen3_vl_moe","text_config":{"model_type":"qwen3_vl_moe_text","num_experts":128,"num_experts_per_tok":8}}`))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Text map[string]any `json:"text_config"`
	}
	if err := json.Unmarshal(out, &c); err != nil {
		t.Fatal(err)
	}
	if v, ok := c.Text["num_local_experts"]; ok {
		t.Errorf("num_local_experts %v beside num_experts 128", v)
	}
	if c.Text["num_experts"] != 128.0 {
		t.Errorf("num_experts %v", c.Text["num_experts"])
	}
}

// Python's non-finite numbers read as JSON, strings left as they are.
func TestPythonsInfinityReadsAsJSON(t *testing.T) {
	got := string(Finite([]byte(`{"time_step_limit": [0.0, Infinity], "a": -Infinity, "b": NaN, "c": "NaN \"Infinity\""}`)))
	want := `{"time_step_limit": [0.0, 1.7976931348623157e308], "a": -1.7976931348623157e308, "b": null, "c": "NaN \"Infinity\""}`
	if got != want {
		t.Errorf("got %s\nwant %s", got, want)
	}
	var v map[string]any
	if err := json.Unmarshal([]byte(got), &v); err != nil {
		t.Error(err)
	}
}
