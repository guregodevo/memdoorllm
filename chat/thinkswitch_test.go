package chat

import (
	"strings"
	"testing"
)

// A Qwen3 checkpoint whose template has no enable_thinking (the 2507
// Instruct models') gets its reply opened as its template opens it, with
// no empty think block; one with the switch keeps the block.
func TestATemplateWithNoThinkSwitchOpensThePlainReply(t *testing.T) {
	msgs := []Message{{Role: "user", Content: "Hi"}}
	if !strings.HasSuffix(ApplyTemplateEffort("qwen3_moe", msgs, "none"), "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Fatalf("with the switch: %q", ApplyTemplateEffort("qwen3_moe", msgs, "none"))
	}
	NoThinkSwitch("qwen3_moe")
	defer func() {
		noThinkSwitchMu.Lock()
		delete(noThinkSwitch, "qwen3_moe")
		noThinkSwitchMu.Unlock()
	}()
	for _, got := range []string{ApplyTemplate("qwen3_moe", msgs), ApplyTemplateEffort("qwen3_moe", msgs, ""), ApplyTemplateEffort("qwen3_moe", msgs, "none")} {
		if !strings.HasSuffix(got, "<|im_start|>assistant\n") {
			t.Errorf("without the switch: %q", got)
		}
	}
}
