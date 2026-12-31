package llm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// tinyOf writes a tiny checkpoint of another architecture from the tiny
// Qwen4's tensors: its embedding and head, and for each of from a layer of
// that layer's mixer (its attention without the index and the gate, or its
// delta net), the shared expert as its MLP and norms of ones.
func tinyOf(t *testing.T, from []int, cfg map[string]any) string {
	t.Helper()
	st, err := safetensors.OpenModel(filepath.Join("qwen35", "testdata", "qwen4", "tiny-f32"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	out := map[string]safetensors.Entry{}
	ones := make([]float32, 64)
	for i := range ones {
		ones[i] = 1
	}
	raw, err := safetensors.EncodeFloats("F32", ones)
	if err != nil {
		t.Fatal(err)
	}
	norm := safetensors.Entry{Dtype: "F32", Shape: []int{64}, Raw: raw}
	out["model.norm.weight"] = norm
	gated := cfg["full_attention_interval"] != nil // Qwen3.5's attention is
	for _, n := range st.Names() {
		get := func() safetensors.Entry {
			dt, shape, raw, err := st.Get(n)
			if err != nil {
				t.Fatal(err)
			}
			return safetensors.Entry{Dtype: dt, Shape: shape, Raw: raw}
		}
		if strings.HasPrefix(n, "lm_head.") || strings.HasPrefix(n, "model.embed_tokens.") {
			out[n] = get()
		}
		for i, l := range from {
			rest, ok := strings.CutPrefix(n, fmt.Sprintf("model.layers.%d.", l))
			if !ok {
				continue
			}
			to := fmt.Sprintf("model.layers.%d.", i)
			out[to+"input_layernorm.weight"], out[to+"post_attention_layernorm.weight"] = norm, norm
			switch {
			case strings.Contains(rest, ".indexer."):
			case strings.HasPrefix(rest, "self_attn.q_proj.") && !gated:
				e := get() // the queries' rows, without the gate's
				e.Shape, e.Raw = []int{e.Shape[0] / 2, e.Shape[1]}, e.Raw[:len(e.Raw)/2]
				out[to+rest] = e
			case strings.HasPrefix(rest, "self_attn."), strings.HasPrefix(rest, "linear_attn."):
				out[to+rest] = get()
			case strings.HasPrefix(rest, "mlp.shared_expert."):
				out[to+strings.Replace(rest, "shared_expert.", "", 1)] = get()
			}
		}
	}
	for k, v := range map[string]any{
		"hidden_size": 64, "num_hidden_layers": len(from), "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
		"intermediate_size": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "eos_token_id": 120, "hidden_act": "silu",
		"tie_word_embeddings": false, "quantization": map[string]any{"group_size": 64, "bits": 4, "mode": "affine"},
	} {
		cfg[k] = v
	}
	dir := t.TempDir()
	if err := safetensors.Write(filepath.Join(dir, "model.safetensors"), out, nil); err != nil {
		t.Fatal(err)
	}
	j, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), j, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// Every architecture in the store of cells shares a prefix's blocks and
// gives the replies of prompts read whole: Qwen4's test, on attention alone
// (Llama, Qwen3, Muse Glimmer), on attention of which a layer sees a window,
// and on delta net layers between attention ones (Qwen3.5).
func TestAConversationFromASharedPrefixIsReadInTheStoreOfEachArchitecture(t *testing.T) {
	for name, c := range map[string]struct {
		from []int
		cfg  func() map[string]any
	}{
		"attention": {[]int{3, 7}, func() map[string]any {
			return map[string]any{"model_type": "qwen3", "rope_theta": 10000.0}
		}},
		"a window": {[]int{3, 7}, func() map[string]any {
			return map[string]any{"model_type": "qwen3", "rope_theta": 10000.0, "sliding_window": 200, "use_sliding_window": true,
				"layer_types": []string{"sliding_attention", "full_attention"}}
		}},
		"delta net": {[]int{0, 1, 2, 3}, func() map[string]any {
			return map[string]any{"model_type": "qwen3_5_text", "full_attention_interval": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
				"linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
				"rope_parameters": map[string]any{"rope_theta": 10000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"}}
		}},
	} {
		t.Run(name, func(t *testing.T) {
			dir := tinyOf(t, c.from, c.cfg())
			checkSharedPrefixInTheStore(t, func(t *testing.T) *Engine { return describedEngine(t, dir) })
		})
	}
}

// A prompt of 1,500 tokens on a model of which a layer sees the last 200:
// that layer is given its window's keys alone (engine.WindowFrom), and the
// reply is the one of every key read under a mask, the conversation in the
// store of cells or in caches of its own.
func TestAPromptPastItsWindowGivesTheReplyOfEveryKeyMasked(t *testing.T) {
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	withParallel(t, 2)
	oldMove, oldFixed, oldBudget, oldState, oldHeld := engine.MoveRows, fixedRows, tokenBudget, stateTokens, cellsHeld
	t.Cleanup(func() {
		engine.MoveRows, fixedRows, tokenBudget, stateTokens, cellsHeld = oldMove, oldFixed, oldBudget, oldState, oldHeld
	})
	engine.MoveRows, fixedRows = true, false
	dir := tinyOf(t, []int{3, 7}, map[string]any{"model_type": "qwen3", "rope_theta": 10000.0, "sliding_window": 200, "use_sliding_window": true,
		"layer_types": []string{"sliding_attention", "full_attention"}})
	ids := make([]int32, 1500)
	for i := range ids {
		ids[i] = int32((i*i*7 + i*13 + 5) % 120)
	}
	for _, store := range []bool{false, true} {
		run := func(cut bool) []int32 {
			defer engine.SetCutWindow(engine.SetCutWindow(cut))
			e := describedEngine(t, dir)
			tokenBudget, stateTokens, cellsHeld, e.inCells = 0, 0, store, store
			if store {
				if !e.q35.SetCells(e.bk, 20*engine.CellBlock) {
					t.Skip("this backend keeps no store of cells")
				}
				pinAll(e.bk)
			}
			mlxComputeMu.Lock()
			e.slotSessions()
			r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: 40}, nil)
			mlxComputeMu.Unlock()
			if err != nil {
				t.Fatal(err)
			}
			for n := 0; !r.Done(); n++ {
				if n > 100 {
					t.Fatal("the reply did not end in 100 steps")
				}
				e.StepChats([]Reply{r})
			}
			return e.finishSlot(r.(*chatGen))
		}
		want, got := run(false), run(true)
		if len(want) == 0 || !slices.Equal(got, want) {
			t.Errorf("store %v: %v with the window's keys, %v with every key", store, got, want)
		}
	}
}

// A delta net's filters stored as PyTorch stores them, [C, 1, K], give the
// reply of the same filters as MLX's conversions store them, [C, K, 1]:
// the publisher's own Marlin-4B (bf16, PyTorch's layout) ended the server
// in the first prompt's convolution, where its MLX conversion ran.
func TestADeltaNetsFiltersLoadAsPyTorchStoresThem(t *testing.T) {
	onCPU(t)
	t.Setenv("MEMDOORLLM_GGML_JIT_TUNE", "0")
	withParallel(t, 1)
	mlxDir := tinyOf(t, []int{0, 1, 2, 3}, map[string]any{"model_type": "qwen3_5_text", "full_attention_interval": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
		"linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
		"rope_parameters": map[string]any{"rope_theta": 10000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"}})
	st, err := safetensors.OpenModel(mlxDir)
	if err != nil {
		t.Fatal(err)
	}
	out, turned := map[string]safetensors.Entry{}, 0
	for _, n := range st.Names() {
		dt, shape, raw, err := st.Get(n)
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasSuffix(n, ".conv1d.weight") {
			if len(shape) != 3 || shape[2] != 1 || shape[1] < 2 {
				t.Fatalf("%s is %v: the tiny model no longer stores its filters as MLX does", n, shape)
			}
			shape, turned = []int{shape[0], 1, shape[1]}, turned+1
		}
		out[n] = safetensors.Entry{Dtype: dt, Shape: shape, Raw: raw}
	}
	if turned == 0 {
		t.Fatal("the tiny model has no delta net filters")
	}
	torchDir := t.TempDir()
	if err := safetensors.Write(filepath.Join(torchDir, "model.safetensors"), out, nil); err != nil {
		t.Fatal(err)
	}
	st.Close()
	cfg, err := os.ReadFile(filepath.Join(mlxDir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(torchDir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	ids := make([]int32, 60)
	for i := range ids {
		ids[i] = int32((i*i*7 + i*13 + 5) % 120)
	}
	reply := func(dir string) []int32 {
		e := describedEngine(t, dir)
		mlxComputeMu.Lock()
		e.slotSessions()
		r, err := e.beginEncoded(encodedChat{ids: ids, maxTok: 24}, nil)
		mlxComputeMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		for n := 0; !r.Done(); n++ {
			if n > 60 {
				t.Fatal("the reply did not end in 60 steps")
			}
			e.StepChats([]Reply{r})
		}
		return e.finishSlot(r.(*chatGen))
	}
	want, got := reply(mlxDir), reply(torchDir)
	if len(want) == 0 || !slices.Equal(got, want) {
		t.Errorf("%v with the filters as [C, 1, K], %v as [C, K, 1]", got, want)
	}
}
