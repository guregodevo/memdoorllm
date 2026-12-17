//go:build cgo

package tokenizer

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/hostfit"
)

var spTexts = []string{
	"Hello, world!",
	"The capital of France is Paris.",
	"  two leading spaces and   three inside  ",
	"line one\nline two\n\n\tindented",
	"Numbers: 12345 and 3.14159, 2026-12-16.",
	"Café, naïve, résumé — “quotes” and ‘apostrophes’.",
	"中文测试，日本語のテキスト、한국어 텍스트.",
	"Emoji 🙂🚀 and rare 𝔘𝔫𝔦𝔠𝔬𝔡𝔢.",
	"func main() { fmt.Println(\"hi\") } // code",
	"<s> [INST] What is the capital of France? [/INST]",
	"<s> [INST] Hi [/INST] Hello! How can I help? </s> [INST] Name a color.\nJust one. [/INST]",
	"[INST][/INST]</s><s>",
	" ",
	"",
	"x",
}

// The sentencepiece reader in Go gives the ids and the text Hugging Face's
// tokenizers library gives from tokenizer.json, for a checkpoint that
// ships both (Mistral 7B v0.3).
func TestSentencePieceIsTheTokenizersLibrary(t *testing.T) {
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/*"))
	if len(dirs) == 0 {
		t.Skip("Mistral 7B v0.3 not installed")
	}
	ref, err := New(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	sp, err := newSentencePiece(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range spTexts {
		want := ref.Encode(s)
		got := sp.encode(s)
		if len(want) == 0 && len(got) == 0 {
			continue
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("encode %q:\ngo  %v\nlib %v", s, got, want)
			continue
		}
		if g, w := sp.decode(got), ref.Decode(want); g != w {
			t.Errorf("decode %q:\ngo  %q\nlib %q", s, g, w)
		}
	}
}

// A checkpoint with only tokenizer.model (ERNIE 4.5) reads back what it
// writes.
func TestSentencePieceReadsBackWhatItWrites(t *testing.T) {
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--ERNIE-4.5-0.3B-PT-4bit/snapshots/*"))
	if len(dirs) == 0 {
		t.Skip("ERNIE 4.5 not installed")
	}
	tk, err := New(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	if tk.sp == nil {
		t.Fatal("ERNIE has no tokenizer.json: want the sentencepiece reader")
	}
	for _, s := range spTexts {
		if got := tk.Decode(tk.Encode(s)); got != stripSpecials(s) {
			t.Errorf("%q reads back as %q", s, got)
		}
	}
	ids := tk.Encode("<|begin_of_sentence|>User: hi\nAssistant: ")
	if ids[0] != tk.sp.specials["<|begin_of_sentence|>"] {
		t.Errorf("the special token at the head: %v", ids)
	}
	t.Logf("%d ids for the self-check-like text: %v", len(ids), ids)
}

// stripSpecials is s without the ERNIE special tokens the texts use
// (<s>, </s>): Decode skips them.
func stripSpecials(s string) string {
	return strings.NewReplacer("<s>", "", "</s>", "").Replace(s)
}
