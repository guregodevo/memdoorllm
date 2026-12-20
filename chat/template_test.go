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
// family wrote by hand for it, the past replies primed as the family
// primes them (ModelTemplate.Prompt) and the think block opened or closed
// as the engine composes a turn (OpensThinking, ThinkOpenFor,
// ThinkSkipped), with no effort, none and high and a forced tool call:
// for every installed Qwen3, Qwen3.5 and Qwen4. Qwen2's and Llama 3's
// templates write a system turn their family's prompt left out (Qwen2.5's
// "You are Qwen", Llama 3.2's dates): the differences are logged.
func TestTheModelsOwnTemplateIsTheFamilysPrompt(t *testing.T) {
	same := map[string]bool{"qwen3": true, "qwen3_moe": true, "qwen3_5": true, Qwen4: true}
	types := map[string]bool{"qwen2": true, "llama": true}
	for typ := range same {
		types[typ] = true
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--*", "snapshots/*"))
	for _, dir := range dirs {
		var c struct {
			ModelType string `json:"model_type"`
		}
		if raw, err := os.ReadFile(filepath.Join(dir, "config.json")); err != nil || json.Unmarshal(raw, &c) != nil {
			continue
		}
		typ := strings.TrimSuffix(c.ModelType, "_text")
		if !types[typ] {
			continue
		}
		mt, err := LoadModelTemplate(dir)
		if err != nil {
			t.Fatal(err)
		}
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		for _, effort := range []string{"", "none", "high"} {
			for _, forced := range []bool{false, true} {
				for cname, msgs := range templateCases {
					turn := func(own bool) string {
						if own {
							UseModelTemplate(typ, mt)
						} else {
							UseModelTemplate(typ, nil)
						}
						defer UseModelTemplate(typ, nil)
						s := ApplyTemplateEffort(typ, msgs, effort)
						if !forced && OpensThinking(typ, effort) {
							return s + ThinkOpenFor(typ)
						}
						return s + ThinkSkipped(typ, effort)
					}
					got, want := turn(true), turn(false)
					if got == want {
						continue
					}
					k := 0
					for k < len(got) && k < len(want) && got[k] == want[k] {
						k++
					}
					// Qwen3.5's template closes the think block for a tool
					// call forced while it thinks (effort high), so the reply
					// opens on the call; its family wrote nothing there (only
					// Qwen4's closed it), and the model could think first.
					closes := typ == "qwen3_5" && forced && qwenThinks(effort) && got[k:] == "<think>\n\n</think>\n\n" && want[k:] == ""
					f := t.Logf
					if same[typ] && !closes {
						f = t.Errorf
					}
					f("%s, effort %q, forced %v, %s: from byte %d\ntemplate %q\nfamily   %q", name, effort, forced, cname, k, got[k:], want[k:])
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
