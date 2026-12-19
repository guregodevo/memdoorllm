package chat

import "strings"

// Qwen4 is Qwen4's model_type.
const Qwen4 = "qwen4_moe"

// qwen4Effort is the effort Qwen4's template names in its system turn for
// a request's reasoning_effort: xhigh, high, low or off. "" is off unless
// thinking is enabled (MLX_ENABLE_THINKING), as for Qwen3; a level the
// template does not know is its default, high.
func qwen4Effort(effort string) string {
	if !qwenThinks(effort) {
		return "off"
	}
	switch effort {
	case "xhigh", "low":
		return effort
	case "max":
		return "xhigh"
	case "minimal":
		return "low"
	}
	return "high"
}

// qwen4 renders Qwen4's chat template (chat_template.jinja of the published
// checkpoints) for text messages: a system turn that states the reasoning
// effort, then the messages, a developer's as the system's, every assistant
// turn opened with a think block that holds its reasoning, a tool's result
// with a newline before its end. The assistant turn is left opened; with
// the effort off its think block is written and closed, else the caller
// opens it (ThinkOpenFor) or skips it (ThinkSkipped).
//
// Tools reach it in the Hermes text the server renders for every family,
// not in the template's own <tools> block.
func qwen4(msgs []Message, effort string) string {
	level := qwen4Effort(effort)
	var b strings.Builder
	b.WriteString("<|im_start|>system\nReasoning effort is set to " + level + ".<|im_end|>\n")
	for _, m := range msgs {
		switch m.Role {
		case "assistant":
			b.WriteString("<|im_start|>assistant\n<think>")
			b.WriteString(strings.TrimSpace(m.Reasoning))
			b.WriteString("</think>")
			b.WriteString(strings.TrimSpace(m.Content))
			b.WriteString("<|im_end|>\n")
		case "tool":
			b.WriteString("<|im_start|>tool\n" + m.Content + "\n<|im_end|>\n")
		default:
			role := m.Role
			if role == "developer" {
				role = "system"
			}
			b.WriteString("<|im_start|>" + role + "\n" + m.Content + "<|im_end|>\n")
		}
	}
	b.WriteString("<|im_start|>assistant\n")
	if level == "off" {
		b.WriteString("<think></think>")
	}
	return b.String()
}

// ThinkOpenFor is how the family's template ends the prompt of a turn that
// thinks: Qwen3.5's opens the block and a line, Qwen4's the block alone.
func ThinkOpenFor(modelType string) string {
	if modelTemplate(modelType) != nil {
		return "" // its prompt opened it (ModelTemplate.OpensThinking)
	}
	if modelType == Qwen4 {
		return "<think>"
	}
	return ThinkOpen
}

// ThinkSkipped is what a prompt that does not open the think block of a
// turn that would think ends with (a forced tool call, whose first token
// opens the call): Qwen4's template opens every assistant turn with a think
// block, so an empty one; nothing for the other families.
func ThinkSkipped(modelType, effort string) string {
	if mt := modelTemplate(modelType); mt != nil {
		return mt.Closing(effort)
	}
	if modelType == Qwen4 && qwenThinks(effort) {
		return "<think></think>"
	}
	return ""
}
