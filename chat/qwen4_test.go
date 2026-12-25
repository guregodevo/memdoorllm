package chat

import "testing"

// QWEN4'S PROMPT IS ITS OWN TEMPLATE'S.
//
// The strings are chat_template.jinja of mlx-community/Qwen4-35B-A3B-4bit-text
// rendered by transformers for this conversation, the assistant turn opened:
// with no effort (the template's default, high), with low, and with off.
func TestQwen4MatchesItsTemplate(t *testing.T) {
	t.Setenv("MLX_ENABLE_THINKING", "")
	msgs := []Message{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello.", Reasoning: "greet"},
		{Role: "user", Content: "2+2?"},
	}
	body := "<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n" +
		"<|im_start|>assistant\n<think>greet</think>Hello.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"
	for _, c := range []struct{ effort, level, tail string }{
		{"", "high", "<think>"},
		{"high", "high", "<think>"},
		{"low", "low", "<think>"},
		{"none", "off", "<think></think>"},
	} {
		got := ApplyTemplateEffort(Qwen4, msgs, c.effort)
		if OpensThinking(Qwen4, c.effort) {
			got += ThinkOpenFor(Qwen4)
		} else {
			got += ThinkSkipped(Qwen4, c.effort)
		}
		want := "<|im_start|>system\nReasoning effort is set to " + c.level + "." + body + c.tail
		if got != want {
			t.Errorf("effort %q:\n got %q\nwant %q", c.effort, got, want)
		}
	}
}

// A reply to a prompt that opened the think block parts into its thinking
// and its answer.
func TestQwen4SplitsItsThinking(t *testing.T) {
	text, reasoning := SplitOpenedThinking(Qwen4, "add them</think>4")
	if text != "4" || reasoning != "add them" {
		t.Errorf("got %q and %q", text, reasoning)
	}
}
