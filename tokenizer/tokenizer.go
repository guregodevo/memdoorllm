//go:build cgo

// Package tokenizer wraps the HuggingFace tokenizers library (via cgo) so the
// engine can convert between text and token IDs exactly as the reference does.
//
// The wrapped library is Rust behind cgo, with linker flags for darwin and
// linux only. That made this package — and therefore local inference, and
// therefore the whole binary — impossible to build for Windows or without
// cgo. tokenizer_nocgo.go is the fallback that keeps the binary buildable
// where the library cannot go; see it for what stops working.
package tokenizer

/*
// lib/ in a checkout first; then the system library dir (`make install-lib`
// puts it there), which is what a build from Go's module cache finds — the
// module ships without the archive, the way mlx-c comes from Homebrew.
#cgo darwin LDFLAGS: -L${SRCDIR}/../lib -L/opt/homebrew/lib
#cgo linux,amd64 LDFLAGS: -L${SRCDIR}/../lib/linux-amd64 -L/usr/local/lib
#cgo linux,arm64 LDFLAGS: -L${SRCDIR}/../lib/linux-arm64 -L/usr/local/lib
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/daulet/tokenizers"
)

// Tokenizer encodes text to token IDs and back.
type Tokenizer struct {
	tk *tokenizers.Tokenizer
	sp *spTokenizer // a checkpoint with tokenizer.model and no tokenizer.json
}

// New loads the tokenizer.json from a model directory.
func New(modelDir string) (*Tokenizer, error) {
	if _, err := os.Stat(filepath.Join(modelDir, "tokenizer.json")); os.IsNotExist(err) {
		if _, err := os.Stat(filepath.Join(modelDir, "tokenizer.model")); err == nil {
			sp, err := newSentencePiece(modelDir)
			if err != nil {
				return nil, err
			}
			return &Tokenizer{sp: sp}, nil
		}
		if _, err := os.Stat(filepath.Join(modelDir, "tiktoken.model")); err == nil {
			return newTiktoken(modelDir)
		}
	}
	tk, err := tokenizers.FromFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	return &Tokenizer{tk: tk}, nil
}

// newTiktoken is the tokenizer of a checkpoint with tiktoken.model, a token
// and its rank a line, and no tokenizer.json (Qwen4 as Qwen publishes it). The
// special tokens are tokenizer_config.json's added_tokens_decoder, and the
// pattern that splits a text before the merges its pretokenize_regex.
func newTiktoken(modelDir string) (*Tokenizer, error) {
	path := filepath.Join(modelDir, "tokenizer_config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Pattern string `json:"pretokenize_regex"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if cfg.Pattern == "" {
		return nil, fmt.Errorf("%s: no pretokenize_regex to split a text by, beside tiktoken.model and no tokenizer.json", path)
	}
	// The library takes no null, as Qwen4's bos_token is.
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	for k, v := range keys {
		if string(v) == "null" {
			delete(keys, k)
		}
	}
	if raw, err = json.Marshal(keys); err != nil {
		return nil, err
	}
	tmp, err := os.CreateTemp("", "tokenizer_config-*.json")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	if _, err = tmp.Write(raw); err == nil {
		err = tmp.Close()
	}
	if err != nil {
		return nil, err
	}
	tk, err := tokenizers.FromTiktoken(filepath.Join(modelDir, "tiktoken.model"), tmp.Name(), cfg.Pattern)
	if err != nil {
		return nil, err
	}
	return &Tokenizer{tk: tk}, nil
}

// Encode returns the token IDs for text (special tokens in the text, e.g. chat
// markers, are mapped to their IDs; no extra BOS/EOS is added).
func (t *Tokenizer) Encode(text string) []int32 {
	if t.sp != nil {
		return t.sp.encode(text)
	}
	ids, _ := t.tk.Encode(text, false)
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

// EncodeSpecial returns the token IDs for text WITH the model's special tokens
// added (e.g. BOS/EOS) — used by encoder/embedding models like bge-m3 whose
// reference adds <s>…</s>.
func (t *Tokenizer) EncodeSpecial(text string) []int32 {
	if t.sp != nil {
		ids := t.sp.encode(text)
		if t.sp.bos >= 0 {
			ids = append([]int32{t.sp.bos}, ids...)
		}
		return ids
	}
	ids, _ := t.tk.Encode(text, true)
	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

// Decode renders token IDs back to text, skipping special tokens (clean chat
// output).
func (t *Tokenizer) Decode(ids []int32) string {
	if t.sp != nil {
		return t.sp.decode(ids)
	}
	u := make([]uint32, len(ids))
	for i, id := range ids {
		u[i] = uint32(id)
	}
	return t.tk.Decode(u, true)
}

func (t *Tokenizer) Close() {
	if t.tk != nil {
		t.tk.Close()
	}
}
