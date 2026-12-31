//go:build ggml

package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A BUILD IN GGUF IN THE CACHE IS SERVED BY ITS NAME: the snapshot of
// acme/tiny-rows-GGUF holds DeepSeek V4.1's tiny model and a tokenizer of
// one word a token; the server lists it, loads it and answers a chat
// completion with the tokens the host pass picks (llm's
// TestAServerOpensAGGUFAndRepliesAsTheHostPass holds them to that pass).
func TestAnInstalledGGUFIsServedByItsName(t *testing.T) {
	const vocab = 40
	cache := t.TempDir()
	dir := filepath.Join(cache, "models--acme--tiny-rows-GGUF", "snapshots", "main")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("../deepseek41/testdata/rows/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	words := make([]string, vocab)
	for i := range words {
		words[i] = fmt.Sprintf("%q: %d", fmt.Sprintf("t%d", i), i)
	}
	tok := `{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
"pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null, "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
"model": {"type": "WordLevel", "vocab": {` + strings.Join(words, ", ") + `}, "unk_token": "t0"}}`
	cfg := `{"chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"}`
	for f, body := range map[string][]byte{"model-00001-of-00001.gguf": raw, "tokenizer.json": []byte(tok), "tokenizer_config.json": []byte(cfg)} {
		if err := os.WriteFile(filepath.Join(dir, f), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("MEMDOORLLM_BACKEND", "ggml")
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	t.Setenv("HF_HUB_CACHE", cache)
	t.Setenv("MEMDOORLLM_PARALLEL", "1")
	s, err := New("acme/tiny-rows-GGUF")
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(s.Handler())
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(
		`{"model": "acme/tiny-rows-GGUF", "messages": [{"role": "user", "content": "t3 t17 t8 t29 t11"}], "max_tokens": 8, "temperature": 0}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) != 1 {
		t.Fatalf("status %d, %v, error %s", resp.StatusCode, err, out.Error)
	}
	const want = "t13 t5 t27 t12 t6 t1 t31 t25"
	if got := strings.Join(strings.Fields(out.Choices[0].Message.Content), " "); got != want {
		t.Errorf("the reply %q, want the host pass's %q", got, want)
	}
}
