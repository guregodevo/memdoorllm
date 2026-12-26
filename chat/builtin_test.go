package chat

import (
	"os"
	"path/filepath"
	"testing"
)

// A QWEN4 THAT SHIPS ITS CHAT AS CODE IS PROMPTED IN QWEN4'S FORMAT; a
// checkpoint with neither a template nor that code is still refused.
func TestBuiltinTemplate(t *testing.T) {
	dir := t.TempDir()
	if _, err := LoadModelTemplate(dir); err == nil {
		t.Fatal("no template, and no error")
	}
	if err := os.WriteFile(filepath.Join(dir, "encoding_qwen4.py"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	mt, err := LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "Hello."}}
	for effort, level := range map[string]string{"": "high", "low": "low"} {
		got, err := mt.Render(msgs, effort)
		if err != nil {
			t.Fatal(err)
		}
		want := "<|im_start|>system\nReasoning effort is set to " + level + ".<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n"
		if len(got) < len(want) || got[:len(want)] != want {
			t.Errorf("effort %q: %q, want %q", effort, got, want)
		}
	}
}
