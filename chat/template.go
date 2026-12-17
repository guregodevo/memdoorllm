package chat

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/guregodevo/memdoorllm/jinja"
)

// ModelTemplate is a checkpoint's own chat template, rendered in Go
// (package jinja): the prompt of a model with no family written for it.
type ModelTemplate struct {
	tpl, tools *jinja.Template
	// BOS and EOS are tokenizer_config.json's bos_token and eos_token: the
	// template writes them, and EOS ends a reply.
	BOS, EOS string
	// specials are tokenizer_config.json's special tokens.
	specials []string
	// Thinks: the template writes a <think>…</think> block (SmolLM3's), so
	// a reply's thinking is inline, as Qwen3's is.
	Thinks bool
	// ThinkSwitch: the template reads enable_thinking (Qwen3's), whose
	// false writes the empty think block a family primes a reply with.
	// Qwen3-30B-A3B-Instruct-2507's has none: it never thinks.
	ThinkSwitch bool
}

// LoadModelTemplate reads dir's chat_template.jinja, else the
// chat_template of its tokenizer_config.json: a text, or named texts
// ("default", "tool_use").
func LoadModelTemplate(dir string) (*ModelTemplate, error) {
	var cfg struct {
		ChatTemplate json.RawMessage `json:"chat_template"`
		BOS          json.RawMessage `json:"bos_token"`
		EOS          json.RawMessage `json:"eos_token"`
		Added        map[string]struct {
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens_decoder"`
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("tokenizer_config.json: %w", err)
		}
	}
	mt := &ModelTemplate{BOS: tokenText(cfg.BOS), EOS: tokenText(cfg.EOS)}
	for _, a := range cfg.Added {
		if a.Special && a.Content != "" {
			mt.specials = append(mt.specials, a.Content)
		}
	}
	for _, t := range []string{mt.BOS, mt.EOS} {
		if t != "" {
			mt.specials = append(mt.specials, t)
		}
	}
	var src, toolSrc string
	if raw, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja")); err == nil {
		src = string(raw)
	} else if len(cfg.ChatTemplate) > 0 {
		var one string
		var named []struct{ Name, Template string }
		switch {
		case json.Unmarshal(cfg.ChatTemplate, &one) == nil:
			src = one
		case json.Unmarshal(cfg.ChatTemplate, &named) == nil:
			for _, n := range named {
				switch n.Name {
				case "default":
					src = n.Template
				case "tool_use":
					toolSrc = n.Template
				}
			}
		}
	}
	if src == "" {
		return nil, fmt.Errorf("%s: no chat template (chat_template.jinja, or chat_template in tokenizer_config.json)", dir)
	}
	mt.Thinks = strings.Contains(src, "</think>")
	mt.ThinkSwitch = strings.Contains(src, "enable_thinking")
	var err error
	if mt.tpl, err = jinja.Parse(src); err != nil {
		return nil, fmt.Errorf("%s: chat template: %w", dir, err)
	}
	if toolSrc != "" {
		if mt.tools, err = jinja.Parse(toolSrc); err != nil {
			return nil, fmt.Errorf("%s: tool_use chat template: %w", dir, err)
		}
	}
	return mt, nil
}

// tokenText is a special token as tokenizer_config.json gives it: a text,
// or an object with its content.
func tokenText(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var o struct{ Content string }
	if json.Unmarshal(raw, &o) == nil {
		return o.Content
	}
	return ""
}

// Render is the prompt for msgs with the assistant's turn opened. Thinking
// is off unless effort asks for it (as ApplyTemplateEffort does for the
// families): enable_thinking false, which templates without it ignore. A
// template that refuses a system message (Mistral's: "Only user and
// assistant roles are supported!") gets it at the head of the first user
// message, as such models were trained.
func (mt *ModelTemplate) Render(msgs []Message, effort string) (string, error) {
	out, err := mt.render(msgs, effort)
	var refused *jinja.Exception
	if err != nil && errors.As(err, &refused) && hasSystem(msgs) {
		if out2, err2 := mt.render(foldSystemIntoUser(msgs), effort); err2 == nil {
			return out2, nil
		}
	}
	return out, err
}

func (mt *ModelTemplate) render(msgs []Message, effort string) (string, error) {
	list := make([]jinja.Value, len(msgs))
	for i, m := range msgs {
		d := jinja.NewDict()
		d.Set("role", m.Role)
		d.Set("content", m.Content)
		if m.Reasoning != "" {
			d.Set("reasoning_content", m.Reasoning)
		}
		list[i] = d
	}
	return mt.tpl.Render(map[string]jinja.Value{
		"messages":              list,
		"add_generation_prompt": true,
		"bos_token":             mt.BOS,
		"eos_token":             mt.EOS,
		"enable_thinking":       effort != "" && effort != "none",
		// None, as transformers passes them when a request has none: a
		// template may ask "tools is none" (OLMo 3's), false of undefined.
		"tools":     nil,
		"documents": nil,
	})
}

// Opening is what the template writes before a user's first message's
// text (Gemma's "<bos><start_of_turn>user\n", ERNIE's
// "<|begin_of_sentence|>User: "): how the model is shown a text. "" when
// the template writes nothing before it or cannot render one message.
func (mt *ModelTemplate) Opening() string {
	const marker = "\x00memdoorllm-opening\x00"
	out, err := mt.Render([]Message{{Role: "user", Content: marker}}, "")
	if err != nil {
		return ""
	}
	before, _, found := strings.Cut(out, marker)
	if !found {
		return ""
	}
	return before
}

// ReplyOpening is what the template writes before the model's reply to a
// request for a text like the self-check's: the prompt the model answers.
// An instruction model that reads text in a user's turn as unlikely
// (Gemma 4: "The" after its user opener at 17.8 nats, in MLX too) reads
// it there as its own. "" when the template cannot render it.
func (mt *ModelTemplate) ReplyOpening() string {
	out, err := mt.Render([]Message{{Role: "user", Content: "Write a few paragraphs about a town by a river."}}, "")
	if err != nil {
		return ""
	}
	return out
}

// EndOfTurn is the special token the template writes right after an
// assistant's reply (ChatML's <|im_end|>, Mistral's </s>, ERNIE's
// <|end_of_sentence|>): the model writes it to end its turn. "" when the
// template writes none.
func (mt *ModelTemplate) EndOfTurn() string {
	const mark = "\x00reply\x00"
	out, err := mt.Render([]Message{{Role: "user", Content: "a"}, {Role: "assistant", Content: mark}, {Role: "user", Content: "b"}}, "")
	k := strings.Index(out, mark)
	if err != nil || k < 0 {
		return ""
	}
	after := out[k+len(mark):]
	best, at := "", len(after)
	for _, s := range mt.specials {
		if i := strings.Index(after, s); i >= 0 && (i < at || i == at && len(s) > len(best)) {
			best, at = s, i
		}
	}
	return best
}

func hasSystem(msgs []Message) bool {
	for _, m := range msgs {
		if m.Role == "system" {
			return true
		}
	}
	return false
}

// foldSystemIntoUser puts the system messages' text at the head of the first user
// message.
func foldSystemIntoUser(msgs []Message) []Message {
	var sys []string
	var out []Message
	for _, m := range msgs {
		if m.Role == "system" {
			sys = append(sys, m.Content)
			continue
		}
		out = append(out, m)
	}
	for i := range out {
		if out[i].Role == "user" {
			out[i].Content = strings.Join(append(sys, out[i].Content), "\n\n")
			break
		}
	}
	return out
}

var (
	modelTemplatesMu sync.RWMutex
	modelTemplates   = map[string]*ModelTemplate{}
)

// UseModelTemplate makes ApplyTemplate render modelType's prompts with
// the checkpoint's own template: a model with no family (engine.Open).
func UseModelTemplate(modelType string, mt *ModelTemplate) {
	modelTemplatesMu.Lock()
	defer modelTemplatesMu.Unlock()
	modelTemplates[modelType] = mt
}

func modelTemplate(modelType string) *ModelTemplate {
	modelTemplatesMu.RLock()
	defer modelTemplatesMu.RUnlock()
	return modelTemplates[modelType]
}

// renderModel renders with modelType's own template when one is in use.
func renderModel(modelType string, msgs []Message, effort string) (string, bool) {
	mt := modelTemplate(modelType)
	if mt == nil {
		return "", false
	}
	out, err := mt.Render(msgs, effort)
	if err != nil {
		// ApplyTemplate returns no error: the reply is prompted as the
		// families' default (ChatML), and the log says why.
		fmt.Fprintf(os.Stderr, "memdoorllm: %s chat template: %v; prompting as ChatML\n", modelType, err)
		return chatml(msgs, false, false), true
	}
	return out, true
}
