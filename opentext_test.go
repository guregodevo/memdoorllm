//go:build cgo

package llm

import (
	"encoding/base64"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/chat"
)

// A CHECKPOINT'S TEXT SIDE IS OPENED FROM ITS OWN FILES, BEFORE THE DEVICE.
// Qwen4 as Qwen publishes it has a rank file and its chat as Python: with
// those alone, a conversation becomes tokens and comes back. One with no
// tokenizer at all is refused by name, before a weight is read (2026-12-26:
// it was refused after the weights were loaded and measured, and only once
// the published files were tried as they are).
func TestTextOpensFromThePublishedFiles(t *testing.T) {
	dir := t.TempDir()
	write := func(name, text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("config.json", `{"model_type": "qwen4_moe"}`)
	if _, _, err := openText(dir, "qwen4_moe", true); err == nil || !strings.Contains(err.Error(), "tiktoken.model") {
		t.Fatalf("no tokenizer: %v, want the files looked for", err)
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("opened with no tokenizer")
	}
	var ranks strings.Builder
	for b := 0; b < 256; b++ {
		fmt.Fprintf(&ranks, "%s %d\n", base64.StdEncoding.EncodeToString([]byte{byte(b)}), b)
	}
	write("tiktoken.model", ranks.String())
	write("tokenizer_config.json", `{"bos_token": null, "eos_token": "<|im_end|>", "pretokenize_regex": "\\s+|\\S+", "added_tokens_decoder": {
		"256": {"content": "<|im_start|>", "special": true}, "257": {"content": "<|im_end|>", "special": true}}}`)
	if _, _, err := openText(dir, "qwen4_moe", true); err == nil || !strings.Contains(err.Error(), "chat template") {
		t.Fatalf("no chat template: %v", err)
	}
	write("encoding_qwen4.py", "")
	tok, mt, err := openText(dir, "qwen4_moe", true)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	prompt, err := mt.Render([]chat.Message{{Role: "user", Content: "héllo 会儿"}}, "")
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(prompt)
	marks := 0
	for _, id := range ids {
		if id == 256 || id == 257 {
			marks++
		}
	}
	if marks != 5 {
		t.Errorf("%d chat marks read as their tokens in %q, want 5", marks, prompt)
	}
	if got := tok.Decode(ids); !strings.Contains(got, "héllo 会儿") {
		t.Errorf("decoded as %q", got)
	}
}

// A REPLY KEEPS THE TAGS IT IS READ BY when the tokenizer marks them special,
// as Qwen4's does: Decode skips special tokens, and the server finds a tool
// call by its tags (serve/xmltools.go).
func TestAReplyKeepsItsTagsWhenTheTokenizerMarksThemSpecial(t *testing.T) {
	dir := t.TempDir()
	var ranks strings.Builder
	for b := 0; b < 256; b++ {
		fmt.Fprintf(&ranks, "%s %d\n", base64.StdEncoding.EncodeToString([]byte{byte(b)}), b)
	}
	for name, text := range map[string]string{
		"config.json":       `{"model_type": "qwen4_moe"}`,
		"tiktoken.model":    ranks.String(),
		"encoding_qwen4.py": "",
		"tokenizer_config.json": `{"bos_token": null, "eos_token": "<|im_end|>", "pretokenize_regex": "\\s+|\\S+", "added_tokens_decoder": {
			"256": {"content": "<|im_start|>", "special": true}, "257": {"content": "<|im_end|>", "special": true},
			"258": {"content": "<tool_call>", "special": true}, "259": {"content": "</tool_call>", "special": true},
			"260": {"content": "<think>", "special": true}, "261": {"content": "</think>", "special": true}}}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tok, _, err := openText(dir, "qwen4_moe", true)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	e := &Engine{tok: tok}
	const reply = "<think>\nlook\n</think>\n\nReading.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
	ids := tok.Encode(reply)
	if got := tok.Decode(ids); strings.Contains(got, "tool_call>") {
		t.Fatalf("the tokenizer keeps its special tokens, so this proves nothing: %q", got)
	}
	if got := e.decodeReply(append(ids, tok.Encode("<|im_end|>")...)); got != reply {
		t.Fatalf("got %q, want %q", got, reply)
	}
}
