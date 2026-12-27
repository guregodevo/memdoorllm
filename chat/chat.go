// Package chat renders OpenAI-style messages into each model family's prompt
// format (the strings then tokenize into the right special-token IDs).
package chat

import (
	"encoding/json"
	"strings"
	"sync"

	"github.com/guregodevo/memdoorllm/envvar"
)

// thinkingEnabled reports whether a turn whose request names no
// reasoning_effort thinks. On by default, as Qwen4's own template has it
// (effort high). MLX_ENABLE_THINKING=0 turns it off for the server;
// reasoning_effort "none" turns it off for one request.
func thinkingEnabled() bool { return envvar.Getenv("MLX_ENABLE_THINKING") != "0" }

// qwenThinks reports whether a Qwen3 turn thinks: as the request's
// reasoning_effort says ("none" off, any level on), else as
// MLX_ENABLE_THINKING says.
var (
	noThinkSwitchMu sync.RWMutex
	noThinkSwitch   = map[string]bool{}
)

// NoThinkSwitch says modelType's checkpoint has a chat template with no
// enable_thinking (ModelTemplate.ThinkSwitch): a model that never thinks,
// whose reply its family does not prime with an empty think block.
// Qwen3-30B-A3B-Instruct-2507 primed so began "New chat" before its
// answer (RTX 5090, 2026-12-17).
func NoThinkSwitch(modelType string) {
	noThinkSwitchMu.Lock()
	defer noThinkSwitchMu.Unlock()
	noThinkSwitch[modelType] = true
}

func hasThinkSwitch(modelType string) bool {
	noThinkSwitchMu.RLock()
	defer noThinkSwitchMu.RUnlock()
	return !noThinkSwitch[modelType]
}

func qwenThinks(effort string) bool {
	switch effort {
	case "":
		return thinkingEnabled()
	case "none":
		return false
	}
	return true
}

// ThinkOpen is how Qwen3.5's own template ends the prompt of a turn that
// thinks: the think block opened, so the reply starts inside it.
const ThinkOpen = "<think>\n"

// OpensThinking reports whether a turn's prompt ends with ThinkOpen, as the
// family's chat_template.jinja writes it (Qwen3.5, a turn that thinks).
// Left to the model, the 4B skipped the block in about half its replies.
// MEMDOORLLM_OPEN_THINK=0 leaves it to the model.
func OpensThinking(modelType, effort string) bool {
	if mt := modelTemplate(modelType); mt != nil {
		return mt.OpensThinking(effort)
	}
	if modelType == Qwen4 {
		return qwenThinks(effort) // its template always opens the block
	}
	return modelType == "qwen3_5" && qwenThinks(effort) && envvar.Getenv("MEMDOORLLM_OPEN_THINK") != "0"
}

// PastTurnsThink reports whether the assistant turns after the last user
// query open with a think block, as Qwen3.5's chat_template.jinja writes
// them in a turn that thinks: the turn's reasoning when the request carries
// it, an empty block when it does not. Without the block the model sees its
// own earlier turns of a tool loop go straight to a call, then a prompt that
// opens a think block. Qwen3.8-27B-4bit on an RTX 5090, one agent request of
// 16 messages sent with 6 seeds, max_tokens 5000 (2026-12-01): 1 of 6
// replies ended in a tool call without the blocks and 3 of 6 with them; the
// other replies were all thinking. MEMDOORLLM_PAST_THINK=0 leaves them out.
func PastTurnsThink(modelType, effort string) bool {
	return modelType == "qwen3_5" && qwenThinks(effort) && envvar.Getenv("MEMDOORLLM_PAST_THINK") != "0"
}

// SplitOpenedThinking is SplitThinking for a reply to a prompt that ended
// with ThinkOpen: the reply starts inside the block.
func SplitOpenedThinking(modelType, reply string) (text, reasoning string) {
	return SplitThinking(modelType, "<think>"+reply)
}

// thinksInline reports whether a family writes its thinking in the reply,
// as <think>…</think> before the answer (Qwen3, Qwen3.5), or a model run
// on its own template that writes the block (ModelTemplate.Thinks).
func thinksInline(modelType string) bool {
	switch modelType {
	case "qwen3", "qwen3_moe", "qwen3_5", Qwen4:
		return true
	}
	mt := modelTemplate(modelType)
	return mt != nil && mt.Thinks
}

// SplitThinking parts a reply of a family that thinks inline into the answer
// and the thinking: the text inside <think>…</think>, or after an open
// <think> a cut reply never closed. Leading whitespace is dropped from each,
// so both only grow as the reply does. Another family's reply is the answer.
func SplitThinking(modelType, reply string) (text, reasoning string) {
	if writesChannels(modelType) {
		return splitChannels(reply)
	}
	if !thinksInline(modelType) {
		return reply, ""
	}
	rest := strings.TrimLeft(reply, " \t\r\n")
	if !strings.HasPrefix(rest, "<think>") {
		return reply, ""
	}
	rest = rest[len("<think>"):]
	think, answer, closed := strings.Cut(rest, "</think>")
	if !closed {
		return "", strings.TrimLeft(rest, " \t\r\n")
	}
	return strings.TrimLeft(answer, " \t\r\n"), strings.TrimLeft(think, " \t\r\n")
}

// Message is one chat turn.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// Images are the message's pictures, as the files' bytes (PNG, JPEG or
	// GIF), for a family that sees (Inkling 2). They come before the text.
	Images [][]byte `json:"-"`
	// Reasoning is an assistant turn's thinking, when the client sends it
	// back (reasoning_content). Qwen3.5's template writes it in the turn's
	// think block.
	Reasoning string `json:"-"`
	// Tools are the request's tools, each {"type":"function","function":…},
	// on the first message, Calls an assistant turn's calls and ToolName the
	// tool a "tool" message answers for: a template that writes them itself
	// (ModelTemplate.Channels) gets them as they are.
	Tools    []json.RawMessage `json:"-"`
	Calls    []Call            `json:"-"`
	ToolName string            `json:"-"`
}

// Call is one call an assistant turn made, its arguments a JSON object.
type Call struct{ Name, Arguments string }

// ApplyTemplate renders messages into the prompt for the given model_type, with
// the assistant turn opened.
func ApplyTemplate(modelType string, msgs []Message) string {
	if out, ok := renderModel(modelType, msgs, ""); ok {
		return out
	}
	switch modelType {
	case "gemma2":
		return gemma(msgs)
	case "llama":
		return llama3(msgs)
	case "inkling2_loop":
		return inkling(msgs, "")
	case Qwen4:
		return qwen4(msgs, "")
	case "qwen3", "qwen3_moe", "qwen3_5":
		// Qwen3/3.5 (dense, MoE, hybrid) are reasoning families: prime the
		// assistant turn with an empty think block to skip the <think>…</think>
		// generation (the official enable_thinking=false behavior — Qwen3.5's
		// chat_template.jinja emits the same '<think>\n\n</think>\n\n' priming)
		// unless thinking is explicitly enabled. Without this, a 30B-A3B agent
		// turn spent its entire decode budget inside <think>, the provider
		// stripped it, and the agent went silent ("empty final text").
		return chatml(msgs, !qwenThinks("") && hasThinkSwitch(modelType), PastTurnsThink(modelType, ""))
	default: // qwen2 -> ChatML (no reasoning)
		return chatml(msgs, false, false)
	}
}

// ControlMarkers are the family's tokens that may never be generated as
// text, so they count as stops: the end-of-text token the base model was
// trained to stop on, and the marker that opens a turn. A chat model draws
// them under sampling (Qwen3-Coder opened a new turn, <|im_start|>, in
// place of a one-word answer); both decode to nothing, and as stops the
// first-token guard resamples instead of answering with an empty word.
func ControlMarkers(modelType string) []string {
	switch modelType {
	case "gemma2":
		return []string{"<eos>", "<start_of_turn>"}
	case "llama":
		return []string{"<|end_of_text|>", "<|start_header_id|>"}
	case "inkling2_loop":
		// The model opens its own messages (<|message_model|>); the other
		// roles' are never its to write.
		return []string{"<|endoftext|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>"}
	default:
		return []string{"<|endoftext|>", "<|im_start|>"}
	}
}

// StopMarker is the string that ends an assistant turn for the model family;
// the server tokenizes it to derive the stop token id.
func StopMarker(modelType string) string {
	switch modelType {
	case "gemma2":
		return "<end_of_turn>"
	case "llama":
		return "<|eot_id|>"
	case "inkling2_loop":
		return "<|content_model_end_sampling|>"
	default:
		return "<|im_end|>"
	}
}

// lastQuery is the index of the last user message that is not a tool's
// result, -1 for none: the turns after it are one tool loop.
func lastQuery(msgs []Message) int {
	last := -1
	for i, m := range msgs {
		if m.Role == "user" && !strings.HasPrefix(strings.TrimSpace(m.Content), "<tool_response>") {
			last = i
		}
	}
	return last
}

func chatml(msgs []Message, noThink, pastThink bool) string {
	var b strings.Builder
	query := len(msgs)
	if pastThink {
		query = lastQuery(msgs)
	}
	for i, m := range msgs {
		b.WriteString("<|im_start|>")
		b.WriteString(m.Role)
		b.WriteByte('\n')
		if pastThink && query >= 0 && i > query && m.Role == "assistant" && !strings.Contains(m.Content, "<think>") {
			b.WriteString("<think>\n")
			b.WriteString(strings.TrimSpace(m.Reasoning))
			b.WriteString("\n</think>\n\n")
		}
		if noThink && m.Role == "assistant" && !strings.Contains(m.Content, "<think>") {
			// HISTORY assistant turns carry the same empty think block the live
			// turn was primed with, so a follow-up prompt EXTENDS the cached
			// token sequence instead of diverging at the first assistant turn.
			// Without this, every multi-turn prompt truncated the KV prefix back
			// to turn 1 — and a hybrid (qwen3_5) session, whose recurrent state
			// cannot truncate at all, re-prefilled the whole conversation every
			// turn (measured: turn 2 "reused=0" instead of the full prefix).
			b.WriteString("<think>\n\n</think>\n\n")
		}
		b.WriteString(m.Content)
		b.WriteString("<|im_end|>\n")
	}
	b.WriteString("<|im_start|>assistant\n")
	if noThink {
		// An empty, already-closed think block tells Qwen3 reasoning is done, so
		// it generates the answer directly.
		b.WriteString("<think>\n\n</think>\n\n")
	}
	return b.String()
}

func gemma(msgs []Message) string {
	var b strings.Builder
	b.WriteString("<bos>")
	for _, m := range foldSystem(msgs) {
		role := m.Role
		if role == "assistant" {
			role = "model"
		}
		b.WriteString("<start_of_turn>")
		b.WriteString(role)
		b.WriteByte('\n')
		b.WriteString(m.Content)
		b.WriteString("<end_of_turn>\n")
	}
	b.WriteString("<start_of_turn>model\n")
	return b.String()
}

func llama3(msgs []Message) string {
	var b strings.Builder
	b.WriteString("<|begin_of_text|>")
	for _, m := range msgs {
		b.WriteString("<|start_header_id|>")
		b.WriteString(m.Role)
		b.WriteString("<|end_header_id|>\n\n")
		b.WriteString(m.Content)
		b.WriteString("<|eot_id|>")
	}
	b.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
	return b.String()
}

// foldSystem merges a leading system message into the first user turn (Gemma has
// no system role).
func foldSystem(msgs []Message) []Message {
	if len(msgs) == 0 || msgs[0].Role != "system" {
		return msgs
	}
	sys, rest := msgs[0].Content, msgs[1:]
	out := make([]Message, 0, len(rest))
	if len(rest) > 0 && rest[0].Role == "user" {
		out = append(out, Message{Role: "user", Content: sys + "\n\n" + rest[0].Content})
		out = append(out, rest[1:]...)
	} else {
		out = append(out, Message{Role: "user", Content: sys})
		out = append(out, rest...)
	}
	return out
}
