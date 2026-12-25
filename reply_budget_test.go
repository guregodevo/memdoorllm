package llm

import "testing"

func TestAToWindowReplyGetsWhatThePromptLeavesOfTheWindow(t *testing.T) {
	told := 0
	e := &Engine{window: 100}
	if got := e.replyBudget(Options{ToWindow: true, OnBudget: func(n int) { told = n }}, 512, 30); got != 70 || told != 70 {
		t.Fatalf("budget %d, told %d, want 70", got, told)
	}
	if got := e.replyBudget(Options{ToWindow: true}, 512, 100); got != 1 {
		t.Fatalf("a prompt that fills the window: %d, want 1", got)
	}
	if got := e.replyBudget(Options{ToWindow: true, MaxTokens: 50}, 50, 30); got != 50 {
		t.Fatalf("a named max_tokens is kept: %d", got)
	}
	if got := (&Engine{}).replyBudget(Options{ToWindow: true}, 512, 30); got != windowlessBudget {
		t.Fatalf("no window in the config: %d, want %d", got, windowlessBudget)
	}
	if got := e.replyBudget(Options{}, 512, 30); got != 512 {
		t.Fatalf("an internal call without ToWindow: %d, want 512", got)
	}
}

// A REPLY IS HELD TO WHAT THE DEVICE HOLDS OF ONE CONVERSATION.
//
// A budget of 100 tokens and 20 a reply's states: a prompt of 30 leaves 50.
// A reply to the window (1,000) and one that named 400 both get 50; one
// that named 40 keeps it. With no budget set (0) nothing is held back.
// Qwen4-35B-A3B on an RTX 3090 decoded a reply with no max_tokens for
// 93,696 tokens under a budget of 82,901, and the engine failed (#515).
func TestAReplyIsHeldToWhatTheDeviceHoldsOfOneConversation(t *testing.T) {
	oldBudget, oldState := tokenBudget, stateTokens
	t.Cleanup(func() { tokenBudget, stateTokens = oldBudget, oldState })
	e := &Engine{window: 1000}
	tokenBudget, stateTokens = 100, 20
	told := 0
	if got := e.replyBudget(Options{ToWindow: true, OnBudget: func(n int) { told = n }}, 512, 30); got != 50 || told != 50 {
		t.Errorf("to the window: %d, told %d, want 50", got, told)
	}
	if got := e.replyBudget(Options{MaxTokens: 400}, 400, 30); got != 50 {
		t.Errorf("a named max_tokens of 400: %d, want 50", got)
	}
	if got := e.replyBudget(Options{MaxTokens: 40}, 40, 30); got != 40 {
		t.Errorf("a named max_tokens of 40: %d, want 40", got)
	}
	if got := e.replyBudget(Options{MaxTokens: 40}, 40, 90); got != 40 {
		t.Errorf("a prompt past the budget is beginEncoded's to refuse: %d, want 40", got)
	}
	tokenBudget, stateTokens = 0, 0
	if got := e.replyBudget(Options{ToWindow: true}, 512, 30); got != 970 {
		t.Errorf("no budget set: %d, want 970", got)
	}
}

// A REPLY WITH NO MAX_TOKENS IS SEATED WITH THE SHARE OF THE PLAN A SLOT
// HAS, NOT WITH THE WHOLE WINDOW (memdoorllm#516).
//
// A budget of 100 tokens, 8 streams, 5 a reply's states: the share is
// 100 - 8*5 = 60 tokens, and a prompt of 30 leaves 30 of that. The window
// (1,000) is what the reply would otherwise take. A named max_tokens is
// kept to the one-conversation room as before, and with no budget set
// (0) the seat share does not apply.
func TestANoMaxTokensReplyIsSeatedWithThePlanShare(t *testing.T) {
	oldBudget, oldState, oldParallel := tokenBudget, stateTokens, parallel
	t.Cleanup(func() { tokenBudget, stateTokens, parallel = oldBudget, oldState, oldParallel })
	parallel = 8
	tokenBudget, stateTokens = 100, 5
	e := &Engine{window: 1000}
	if got := e.replyBudget(Options{ToWindow: true}, 512, 30); got != 30 {
		t.Errorf("no max_tokens, prompt of 30: %d, want the share's rest 30", got)
	}
	if got := e.replyBudget(Options{ToWindow: true}, 512, 10); got != 50 {
		t.Errorf("no max_tokens, prompt of 10: %d, want 50", got)
	}
	// A named max_tokens is not the seat share: only the one-conversation room.
	if got := e.replyBudget(Options{MaxTokens: 400}, 400, 30); got != 65 {
		t.Errorf("a named max_tokens of 400: %d, want the one-conversation room 65", got)
	}
	tokenBudget, stateTokens = 0, 0
	if got := e.replyBudget(Options{ToWindow: true}, 512, 30); got != 970 {
		t.Errorf("no budget set: %d, want 970", got)
	}
}
