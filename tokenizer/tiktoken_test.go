package tokenizer

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// A RANK FILE GIVES THE TOKENIZER.JSON IT WAS WRITTEN FROM: the vocabulary
// in byte-level spelling, each token's merge, the special tokens by id. A
// null in tokenizer_config.json is as good as no key (Qwen4's bos_token).
func TestTiktokenJSON(t *testing.T) {
	dir := t.TempDir()
	var lines strings.Builder
	n := 0
	add := func(tok string) {
		fmt.Fprintf(&lines, "%s %d\n", base64.StdEncoding.EncodeToString([]byte(tok)), n)
		n++
	}
	for b := 0; b < 256; b++ {
		add(string([]byte{byte(b)}))
	}
	for _, tok := range []string{"th", " a", "the", "abc", " the", "xyz", "qrs", "rs"} { // no merge makes xyz; rs ranks after qrs
		if tok == "abc" {
			add("bc") // abc is a and bc: bc ranks under ab, which is no token
		}
		add(tok)
	}
	write := func(name, text string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("tiktoken.model", lines.String())
	write("tokenizer_config.json", `{"bos_token": null, "pretokenize_regex": "\\s+|\\S+", "added_tokens_decoder": {
		"266": {"content": "<think>", "special": false}, "265": {"content": "<|im_end|>", "special": true}}}`)
	raw, err := tiktokenJSON(dir)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Added []struct {
			ID      int
			Content string
			Special bool
		} `json:"added_tokens"`
		Model struct {
			Vocab  map[string]int
			Merges [][2]string
		}
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if want := [][2]string{{"t", "h"}, {"Ġ", "a"}, {"th", "e"}, {"b", "c"}, {"a", "bc"}, {"Ġ", "the"}, {"q", "rs"}, {"r", "s"}}; !reflect.DeepEqual(got.Model.Merges, want) {
		t.Errorf("merges %q, want %q", got.Model.Merges, want)
	}
	if v := got.Model.Vocab; len(v) != 265 || v["Ġthe"] != 261 || v["Ċ"] != 10 {
		t.Errorf("%d tokens, \" the\" is %d, a newline %d", len(v), v["Ġthe"], v["Ċ"])
	}
	if a := got.Added; len(a) != 2 || a[0].ID != 265 || a[0].Content != "<|im_end|>" || !a[0].Special || a[1].Special {
		t.Errorf("special tokens %+v", a)
	}
	write("tokenizer_config.json", `{}`)
	if _, err := tiktokenJSON(dir); err == nil {
		t.Error("no pattern to split by, and no error")
	}
}
