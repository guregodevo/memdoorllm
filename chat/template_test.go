package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/hostfit"
)

var templateCases = map[string][]Message{
	"one question": {{Role: "user", Content: "What is the capital of France?"}},
	"a system message": {{Role: "system", Content: "You answer in one word."},
		{Role: "user", Content: "Capital of Italy?"}},
	"turns": {{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello! How can I help?"},
		{Role: "user", Content: "Name a color.\nJust one."}},
	"a past turn that thought": {{Role: "user", Content: "2+2?"},
		{Role: "assistant", Content: "4", Reasoning: "Two and two make four."}, {Role: "user", Content: "And 3+3?"}},
}

// A checkpoint's own chat template, rendered in Go, is the prompt the
// family wrote by hand for it, for every installed Qwen3 and Qwen3.5, but
// one deliberate difference: the family writes past assistant turns with
// the empty think block their reply was prompted with, so the next prompt
// extends the cached tokens (chatml's noThink); the template leaves it out.
func TestTheModelsOwnTemplateIsTheFamilysPrompt(t *testing.T) {
	for typ, pat := range map[string]string{"qwen3": "models--mlx-community--Qwen3-*", "qwen3_5": "models--mlx-community--Qwen3.5-*"} {
		dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), pat, "snapshots/*"))
		for _, dir := range dirs {
			// Only the family's own type: Qwen3-VL's name matches too.
			var c struct {
				ModelType string `json:"model_type"`
			}
			if raw, err := os.ReadFile(filepath.Join(dir, "config.json")); err != nil || json.Unmarshal(raw, &c) != nil || c.ModelType != typ && c.ModelType != typ+"_text" {
				continue
			}
			mt, err := LoadModelTemplate(dir)
			if err != nil {
				t.Fatal(err)
			}
			for name, msgs := range templateCases {
				got, err := mt.Render(msgs, "")
				if err != nil {
					t.Errorf("%s, %s: %v", dir, name, err)
					continue
				}
				want := ApplyTemplateEffort(typ, msgs, "")
				primed := "<|im_start|>assistant\n<think>\n\n</think>\n\n"
				if k := strings.LastIndex(want, primed); k >= 0 {
					want = strings.ReplaceAll(want[:k], primed, "<|im_start|>assistant\n") + want[k:]
				}
				if got != want {
					t.Errorf("%s, %s:\ntemplate %q\nfamily   %q", filepath.Base(filepath.Dir(filepath.Dir(dir))), name, got, want)
				}
			}
		}
	}
}

// Models with no family: the prompt their template writes, worked out by
// reading it.
func TestTemplatesOfModelsWithNoFamily(t *testing.T) {
	want := map[string]map[string]string{
		"Mistral-7B-Instruct-v0.3-4bit": {
			"one question":     "<s> [INST] What is the capital of France? [/INST]",
			"a system message": "<s> [INST] You answer in one word.\n\nCapital of Italy? [/INST]",
			"turns":            "<s> [INST] Hi [/INST] Hello! How can I help? </s> [INST] Name a color.\nJust one. [/INST]",
		},
		"ERNIE-4.5-0.3B-PT-4bit": {
			"one question":     "<|begin_of_sentence|>User: What is the capital of France?\nAssistant: ",
			"a system message": "<|begin_of_sentence|>You answer in one word.\nUser: Capital of Italy?\nAssistant: ",
			"turns":            "<|begin_of_sentence|>User: Hi\nAssistant: Hello! How can I help?<|end_of_sentence|>User: Name a color.\nJust one.\nAssistant: ",
		},
	}
	ran := 0
	for model, cases := range want {
		dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+model, "snapshots/*"))
		if len(dirs) == 0 {
			continue
		}
		mt, err := LoadModelTemplate(dirs[0])
		if err != nil {
			t.Fatal(err)
		}
		for name, w := range cases {
			got, err := mt.Render(templateCases[name], "")
			if err != nil {
				t.Errorf("%s, %s: %v", model, name, err)
			} else if got != w {
				t.Errorf("%s, %s:\ngot  %q\nwant %q", model, name, got, w)
			}
		}
		ran++
	}
	if ran == 0 {
		t.Skip("neither model installed")
	}
}

func TestATemplateThatRefusesTheMessagesSaysWhy(t *testing.T) {
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--Mistral-7B-Instruct-v0.3-4bit", "snapshots/*"))
	if len(dirs) == 0 {
		t.Skip("Mistral not installed")
	}
	mt, err := LoadModelTemplate(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	_, err = mt.Render([]Message{{Role: "user", Content: "a"}, {Role: "user", Content: "b"}}, "")
	if err == nil || !strings.Contains(err.Error(), "alternate") {
		t.Fatalf("two user turns in a row: %v, want the template's refusal", err)
	}
}

// The end of a turn is read from the template: the special token it writes
// after an assistant's reply.
func TestTheEndOfATurnIsTheTemplates(t *testing.T) {
	for model, want := range map[string]string{
		"Qwen3-0.6B-4bit": "<|im_end|>", "Qwen3.5-0.8B-MLX-4bit": "<|im_end|>",
		"Mistral-7B-Instruct-v0.3-4bit": "</s>", "ERNIE-4.5-0.3B-PT-4bit": "<|end_of_sentence|>",
	} {
		dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+model, "snapshots/*"))
		if len(dirs) == 0 {
			continue
		}
		mt, err := LoadModelTemplate(dirs[0])
		if err != nil {
			t.Fatal(err)
		}
		if got := mt.EndOfTurn(); got != want {
			t.Errorf("%s: end of turn %q, want %q", model, got, want)
		}
	}
}

// A request with no tools renders as transformers renders it: tools is
// None, not undefined (OLMo 3's template asks "tools is none").
func TestARequestWithoutToolsGivesTheTemplateNone(t *testing.T) {
	dir := t.TempDir()
	tpl := `{%- if tools is none -%}none{%- else -%}{{ tools | tojson }}{%- endif -%}|{{ messages[0]['content'] }}`
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(tpl), 0o644); err != nil {
		t.Fatal(err)
	}
	mt, err := LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	got, err := mt.Render([]Message{{Role: "user", Content: "hi"}}, "")
	if err != nil || got != "none|hi" {
		t.Errorf("%q, %v", got, err)
	}
}
