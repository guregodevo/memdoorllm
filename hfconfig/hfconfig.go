// Package hfconfig reads a checkpoint's config.json as its config class
// reads it. (Python's json writes an infinite default, Mamba's
// time_step_limit upper bound, as Infinity, which is not JSON: the table
// has null there, no limit.) transformers saves a config without the keys at their class's
// default (to_diff_dict), so a key that is absent means the default:
// defaults.json holds every config class's defaults, by model_type, taken
// once from transformers (5.17) and read here as data. Derived lists
// (layer_types) are not filled: they follow the layer count.
//
// RoPE is written two ways: rope_theta, rope_scaling and
// rope_local_base_freq (transformers 4), or rope_parameters, flat or by
// layer type (transformers 5). Complete gives the first form from the
// second where the first is absent.
package hfconfig

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"sync"
)

//go:embed defaults.json
var defaultsJSON []byte

var (
	once     sync.Once
	defaults map[string]map[string]any
)

// Defaults is a model type's config class defaults, nil when unknown.
func Defaults(modelType string) map[string]any {
	once.Do(func() { _ = json.Unmarshal(defaultsJSON, &defaults) })
	return defaults[modelType]
}

// Read is dir's config.json, completed (Complete).
func Read(dir string) ([]byte, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	return Complete(Finite(raw))
}

// Finite is a JSON text with Python's non-finite numbers, which JSON has
// not, as JSON: Infinity and -Infinity the largest float64 and its
// negative, NaN null (Nemotron-H's time_step_limit [0.0, Infinity]).
func Finite(raw []byte) []byte {
	var out bytes.Buffer
	in := false // inside a string
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		switch {
		case in && c == '\\' && i+1 < len(raw):
			out.WriteByte(c)
			i++
			c = raw[i]
		case in:
			in = c != '"'
		case c == '"':
			in = true
		default:
			for _, r := range [...]struct{ from, to string }{{"-Infinity", "-1.7976931348623157e308"}, {"Infinity", "1.7976931348623157e308"}, {"NaN", "null"}} {
				if bytes.HasPrefix(raw[i:], []byte(r.from)) {
					out.WriteString(r.to)
					i += len(r.from) - 1
					c = 0
					break
				}
			}
			if c == 0 {
				continue
			}
		}
		out.WriteByte(c)
	}
	return out.Bytes()
}

// derived are default keys computed from others in a class's constructor
// (GLM-4.7-Flash's mlp_layer_types from first_k_dense_replace, Nemotron-H's
// layers_block_type from hybrid_override_pattern).
var derived = map[string]bool{"layer_types": true, "mlp_layer_types": true, "layers_block_type": true, "architectures": true, "model_type": true}

// synonyms are keys one setting goes by: a config that gives one takes
// no default for the others. Qwen3-VL-MoE's class has num_local_experts
// 60 beside a config's num_experts 128.
var synonyms = [][]string{
	{"num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"},
	{"num_experts_per_tok", "experts_per_token", "moe_k", "top_k_experts"},
}

// given reports whether text sets k or another name of its setting.
func given(text map[string]any, k string) bool {
	if _, ok := text[k]; ok {
		return true
	}
	for _, g := range synonyms {
		if slices.Contains(g, k) {
			for _, s := range g {
				if _, ok := text[s]; ok {
					return true
				}
			}
		}
	}
	return false
}

// ropeKeys are the transformers 4 RoPE keys.
var ropeKeys = []string{"rope_theta", "rope_scaling", "rope_local_base_freq"}

// Complete fills the text part of a config (text_config when there is
// one, else the top level) with its class's defaults and writes its RoPE
// in transformers 4's keys. A config that is not a JSON object is
// returned as it is.
func Complete(raw []byte) ([]byte, error) {
	var top map[string]any
	if err := json.Unmarshal(raw, &top); err != nil {
		return raw, nil
	}
	text, nested := top, false
	if tc, ok := top["text_config"].(map[string]any); ok {
		text, nested = tc, true
	}
	t, _ := text["model_type"].(string)
	if t == "" {
		if tt, _ := top["model_type"].(string); tt != "" {
			t = tt + "_text"
		}
	}
	if d := Defaults(t); d != nil {
		hasRope := false
		for _, k := range ropeKeys {
			if _, ok := text[k]; ok {
				hasRope = true
			}
		}
		_, hasParams := text["rope_parameters"]
		for k, v := range d {
			if given(text, k) || derived[k] {
				continue
			}
			if k == "rope_parameters" && hasRope {
				// The config's own RoPE keys (transformers 4) say its
				// scaling, none when absent; the frequency bases it leaves
				// out are the class's (Gemma 3 4B gives rope_scaling and
				// no rope_theta).
				if p, ok := v.(map[string]any); ok {
					bases := map[string]any{"rope_parameters": p}
					ropeV4(bases)
					for _, b := range []string{"rope_theta", "rope_local_base_freq"} {
						if _, has := text[b]; !has && bases[b] != nil {
							text[b] = bases[b]
						}
					}
				}
				continue
			}
			if k == "rope_scaling" && hasParams {
				continue
			}
			if k == "tie_word_embeddings" && nested {
				if _, ok := top[k]; ok {
					continue
				}
			}
			text[k] = v
		}
	}
	ropeV4(text)
	if _, ok := text["layer_types"]; !ok {
		if _, ok := text["sliding_window_pattern"]; !ok {
			if p := windowPeriod(Defaults(t)["layer_types"]); p > 0 {
				text["sliding_window_pattern"] = float64(p)
			}
		}
	}
	if p, ok := text["_sliding_window_pattern"]; ok {
		if _, has := text["sliding_window_pattern"]; !has {
			text["sliding_window_pattern"] = p
		}
		delete(text, "_sliding_window_pattern")
	}
	return json.Marshal(top)
}

// windowPeriod is p when a class's default layer_types windows layer i
// unless i+1 is a multiple of p (Gemma 2's p = 2: its constructor derives
// them so for any layer count, and a saved config leaves them out); 0 when
// the list is not of that form or not of both kinds.
func windowPeriod(v any) int {
	types, _ := v.([]any)
	for p := 2; p <= len(types); p++ {
		ok := true
		for i, t := range types {
			if (t == "sliding_attention") != ((i+1)%p != 0) || t != "sliding_attention" && t != "full_attention" {
				ok = false
				break
			}
		}
		if ok {
			return p
		}
	}
	return 0
}

// ropeV4 sets rope_theta, rope_scaling and rope_local_base_freq from
// rope_parameters where they are absent (rope_parameters stays, for a
// reader of its other fields).
func ropeV4(c map[string]any) {
	rp, ok := c["rope_parameters"].(map[string]any)
	if !ok {
		return
	}
	set := func(k string, v any) {
		if _, has := c[k]; !has && v != nil {
			c[k] = v
		}
	}
	scaling := func(p map[string]any) {
		set("rope_theta", p["rope_theta"])
		if rt, _ := p["rope_type"].(string); rt != "" && rt != "default" {
			s := map[string]any{}
			for k, v := range p {
				if k != "rope_theta" {
					s[k] = v
				}
			}
			set("rope_scaling", s)
		}
	}
	full, byType := rp["full_attention"].(map[string]any)
	if byType {
		scaling(full)
		if sl, ok := rp["sliding_attention"].(map[string]any); ok {
			set("rope_local_base_freq", sl["rope_theta"])
		}
	} else if _, nested := rp["sliding_attention"]; !nested {
		scaling(rp)
	}
	if _, ok := c["partial_rotary_factor"]; !ok {
		if f, ok := rp["partial_rotary_factor"]; ok {
			c["partial_rotary_factor"] = f
		}
	}
}
