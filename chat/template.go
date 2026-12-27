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
	// Channels: a reply is a run of messages to recipients (Muse Glimmer's:
	// to=self, to=user, a tool), and the template writes the tools, the
	// calls and their results itself (channels.go).
	Channels bool
	// strength: the template reads reasoning_strength (Muse Glimmer's: low,
	// medium, high).
	strength bool
	// levels: the template reads reasoning_effort (Qwen4's: xhigh, high,
	// low, off).
	levels bool
	// openings are opening's results by effort.
	openingsMu sync.Mutex
	openings   map[string][3]string
}

// LoadModelTemplate reads dir's chat_template.jinja, else the
// chat_template of its tokenizer_config.json: a text, or named texts
// ("default", "tool_use"); else the one built in for it (Builtin).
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
		src = Builtin(dir)
	}
	if src == "" {
		return nil, fmt.Errorf("%s: no chat template (chat_template.jinja, or chat_template in tokenizer_config.json)", dir)
	}
	mt.Thinks = strings.Contains(src, "</think>")
	mt.ThinkSwitch = strings.Contains(src, "enable_thinking")
	mt.levels = strings.Contains(src, "reasoning_effort")
	mt.Channels = WritesChannels(src)
	mt.strength = strings.Contains(src, "reasoning_strength")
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
// is on unless effort is "none", or MLX_ENABLE_THINKING=0 with no effort:
// enable_thinking, which templates without it ignore. A template
// that reads reasoning_effort gets the effort, else the nearest one it
// takes, the higher first (efforts), else none: Qwen4's takes xhigh, high,
// low and off. A template that refuses a system message (Mistral's: "Only
// user and assistant roles are supported!") gets it at the head of the
// first user message, as such models were trained.
func (mt *ModelTemplate) Render(msgs []Message, effort string) (string, error) {
	var out string
	var err error
	for _, level := range mt.levelsFor(effort) {
		if out, err = mt.renderFolding(msgs, effort, level); err == nil || !refusedBy(err) {
			break
		}
	}
	return out, err
}

// efforts are the OpenAI reasoning efforts, least first.
var efforts = []string{"minimal", "low", "medium", "high", "xhigh", "max"}

// levelsFor is the reasoning_effort values to try for effort, in order,
// "" for none.
func (mt *ModelTemplate) levelsFor(effort string) []string {
	k := -1
	for i, e := range efforts {
		if e == effort {
			k = i
		}
	}
	if !mt.levels || !qwenThinks(effort) || k < 0 {
		return []string{""}
	}
	var out []string
	out = append(out, efforts[k:]...)
	for i := k - 1; i >= 0; i-- {
		out = append(out, efforts[i])
	}
	return append(out, "")
}

func refusedBy(err error) bool {
	var refused *jinja.Exception
	return errors.As(err, &refused)
}

func (mt *ModelTemplate) renderFolding(msgs []Message, effort, level string) (string, error) {
	out, err := mt.render(msgs, effort, level)
	if err != nil && refusedBy(err) && hasSystem(msgs) {
		if out2, err2 := mt.render(foldSystemIntoUser(msgs), effort, level); err2 == nil {
			return out2, nil
		}
	}
	return out, err
}

func (mt *ModelTemplate) render(msgs []Message, effort, level string) (string, error) {
	list := make([]jinja.Value, 0, len(msgs))
	var tools jinja.Value // none, unless a message carries them
	for _, m := range msgs {
		if len(m.Tools) > 0 {
			var ts []jinja.Value
			for _, raw := range m.Tools {
				if t, ok := jinja.FromJSON(raw); ok {
					ts = append(ts, t)
				}
			}
			tools = ts
		}
		d := jinja.NewDict()
		d.Set("role", m.Role)
		if m.ToolName != "" {
			d.Set("name", m.ToolName)
		}
		if len(m.Calls) > 0 && m.Content != "" {
			// A template that writes a turn's calls leaves its text out: the
			// text is a message before them, the turn not ended.
			said := jinja.NewDict()
			said.Set("role", m.Role)
			said.Set("content", m.Content)
			said.Set("end_turn", false)
			if m.Reasoning != "" {
				said.Set("reasoning_content", m.Reasoning)
			}
			list = append(list, said)
			m.Content, m.Reasoning = "", ""
		}
		if len(m.Calls) > 0 {
			d.Set("tool_calls", templateCalls(m.Calls))
		}
		d.Set("content", m.Content)
		if m.Reasoning != "" {
			d.Set("reasoning_content", m.Reasoning)
		}
		list = append(list, d)
	}
	vars := map[string]jinja.Value{
		"messages":              list,
		"add_generation_prompt": true,
		"bos_token":             mt.BOS,
		"eos_token":             mt.EOS,
		"enable_thinking":       qwenThinks(effort),
		// None, as transformers passes them when a request has none: a
		// template may ask "tools is none" (OLMo 3's), false of undefined.
		"tools":     tools,
		"documents": nil,
	}
	if level != "" {
		vars["reasoning_effort"] = level
	}
	if s := strengthOf(effort); mt.strength && s != "" {
		vars["reasoning_strength"] = s
	}
	return mt.tpl.Render(vars)
}

// strengthOf is effort as a reasoning_strength: "" keeps the template's own.
// A model that always thinks has no off: "none" is its least.
func strengthOf(effort string) string {
	switch effort {
	case "none", "minimal", "low":
		return "low"
	case "medium":
		return "medium"
	case "high", "xhigh", "max":
		return "high"
	}
	return ""
}

// templateCalls is calls as OpenAI's messages have them, the arguments an
// object: Muse Glimmer's template refuses a text. Arguments that are no JSON
// object are kept under one key.
func templateCalls(calls []Call) jinja.Value {
	out := make([]jinja.Value, len(calls))
	for i, c := range calls {
		v, _ := jinja.FromJSON([]byte(c.Arguments))
		args, ok := v.(*jinja.Dict)
		if !ok {
			args = jinja.NewDict()
			if strings.TrimSpace(c.Arguments) != "" {
				args.Set("arguments", c.Arguments)
			}
		}
		fn, d := jinja.NewDict(), jinja.NewDict()
		fn.Set("name", c.Name)
		fn.Set("arguments", args)
		d.Set("type", "function")
		d.Set("function", fn)
		out[i] = d
	}
	return out
}

// Opening is how the template opens a reply for effort, past the end of
// the user's turn: header before a past reply (Qwen3's
// "<|im_end|>\n<|im_start|>assistant\n"), and prompt before the reply asked
// for, which may go on with a think block (Qwen3's empty one with thinking
// off, Qwen3.5's opened "<think>\n" with it on). ok false when the template
// cannot render a turn.
func (mt *ModelTemplate) opening(effort string) (header, prompt string, ok bool) {
	mt.openingsMu.Lock()
	defer mt.openingsMu.Unlock()
	if o, seen := mt.openings[effort]; seen {
		return o[0], o[1], o[2] != ""
	}
	header, prompt, ok = mt.openingOf(effort)
	if mt.openings == nil {
		mt.openings = map[string][3]string{}
	}
	o := [3]string{header, prompt, ""}
	if ok {
		o[2] = "ok"
	}
	mt.openings[effort] = o
	return header, prompt, ok
}

func (mt *ModelTemplate) openingOf(effort string) (header, prompt string, ok bool) {
	const q1, q2, r = "\x00q1\x00", "\x00q2\x00", "\x00r\x00"
	past, err1 := mt.Render([]Message{{Role: "user", Content: q1}, {Role: "assistant", Content: r}, {Role: "user", Content: q2}}, effort)
	one, err2 := mt.Render([]Message{{Role: "user", Content: q1}}, effort)
	i, j, k := strings.Index(past, q1), strings.Index(past, r), strings.Index(one, q1)
	if err1 != nil || err2 != nil || i < 0 || j < i || k < 0 {
		return "", "", false
	}
	return past[i+len(q1) : j], one[k+len(q1):], true
}

// opensThink reports whether s ends inside a think block.
func opensThink(s string) bool {
	return strings.LastIndex(s, "<think>") > strings.LastIndex(s, "</think>")
}

// OpensThinking reports whether the template's prompt for effort ends
// inside a think block (Qwen3.5's and Qwen4's with thinking on): the reply
// starts in it.
func (mt *ModelTemplate) OpensThinking(effort string) bool {
	_, prompt, ok := mt.opening(effort)
	return ok && opensThink(prompt)
}

// Closing is what closes the think block a prompt for effort opened when
// the reply must not think (a forced tool call): the rest of the template's
// empty block, as it writes it with thinking off (Qwen3.5's "\n</think>\n\n",
// Qwen4's "</think>"). "" when it opens none or writes no such block.
func (mt *ModelTemplate) Closing(effort string) string {
	_, on, ok1 := mt.opening(effort)
	_, off, ok2 := mt.opening("none")
	if !ok1 || !ok2 || !opensThink(on) || !strings.HasPrefix(off, on) || opensThink(off) {
		return ""
	}
	return off[len(on):]
}

// priming is what the template writes after a reply's header in a prompt
// and not before a past reply, when it is a whole block (Qwen3's empty
// think block with thinking off), and the header's own turn from its turn
// opener on (ChatML's "<|im_start|>assistant\n"). "" otherwise.
func (mt *ModelTemplate) priming(effort string) (p, header string) {
	header, prompt, ok := mt.opening(effort)
	if !ok || !strings.HasPrefix(prompt, header) || opensThink(prompt) {
		return "", ""
	}
	p = prompt[len(header):]
	if o := mt.TurnOpener(); o != "" {
		if k := strings.LastIndex(header, o); k >= 0 {
			header = header[k:]
		}
	}
	return p, header
}

// Prompt is Render with the past replies the template writes right after
// their header written as they were prompted: after the block the template
// primes a reply with (priming), as the model read it then, so a prompt
// extends the tokens of the one before and its reply, and a conversation's
// cache is read on. Qwen3's template leaves the empty block out of a past
// reply. A reply whose thinking the template writes keeps it. Where the
// template changes a reply's text (Qwen4's trims it), the replies are as
// it writes them.
func (mt *ModelTemplate) Prompt(msgs []Message, effort string) (string, error) {
	out, err := mt.Render(msgs, effort)
	if err != nil {
		return out, err
	}
	p, header := mt.priming(effort)
	if p == "" {
		return out, nil
	}
	marked := append([]Message(nil), msgs...)
	var marks []int
	for i, m := range marked {
		if m.Role == "assistant" {
			marked[i].Content = fmt.Sprintf("\x00reply%d\x00", i)
			marks = append(marks, i)
		}
	}
	with, err := mt.Render(marked, effort)
	if err != nil || len(marks) == 0 {
		return out, nil
	}
	plain, primed := with, with
	for _, i := range marks {
		mark := fmt.Sprintf("\x00reply%d\x00", i)
		k := strings.Index(primed, mark)
		if k < 0 || strings.Count(primed, mark) != 1 {
			return out, nil
		}
		plain = strings.Replace(plain, mark, msgs[i].Content, 1)
		if !strings.HasSuffix(primed[:k], header) {
			primed = strings.Replace(primed, mark, msgs[i].Content, 1)
		} else {
			primed = strings.Replace(primed, mark, p+msgs[i].Content, 1)
		}
	}
	if plain != out {
		return out, nil
	}
	return primed, nil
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

// TurnOpener is the special token the template writes to open a user's
// turn (ChatML's <|im_start|>, Llama 3's <|start_header_id|>, Gemma's
// <start_of_turn>): never the model's to write, so it stops a reply.
// Qwen3-Coder drew one under sampling in place of a one-word answer and
// opened a new turn. "" when the template writes none.
func (mt *ModelTemplate) TurnOpener() string {
	if mt.Channels {
		return "" // it opens each message of the model's own reply too
	}
	o := mt.Opening()
	k := strings.LastIndex(o, "user")
	if k < 0 {
		return ""
	}
	best := ""
	for _, s := range mt.specials {
		if strings.HasSuffix(o[:k], s) && len(s) > len(best) {
			best = s
		}
	}
	return best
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
	if mt == nil {
		delete(modelTemplates, modelType)
		return
	}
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
	out, err := mt.Prompt(msgs, effort)
	if err != nil {
		// ApplyTemplate returns no error: the reply is prompted as the
		// families' default (ChatML), and the log says why.
		fmt.Fprintf(os.Stderr, "memdoorllm: %s chat template: %v; prompting as ChatML\n", modelType, err)
		return chatml(msgs, false, false), true
	}
	return out, true
}
