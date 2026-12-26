package tokenizer

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
)

// tiktokenJSON is the tokenizer.json of a checkpoint that has none and has
// tiktoken.model, a token's bytes in base64 and its rank a line (Qwen4 as
// Qwen publishes it). The special tokens are tokenizer_config.json's
// added_tokens_decoder, the pattern that splits a text before the merges its
// pretokenize_regex. A rank file holds no merges: each token's is the last
// one that makes it from its bytes, by the ranks under its own, else by all.
func tiktokenJSON(modelDir string) ([]byte, error) {
	path := filepath.Join(modelDir, "tokenizer_config.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Pattern string                     `json:"pretokenize_regex"`
		Added   map[string]json.RawMessage `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if cfg.Pattern == "" {
		return nil, fmt.Errorf("%s: no pretokenize_regex to split a text by, beside tiktoken.model and no tokenizer.json", path)
	}
	ranks, err := readRanks(filepath.Join(modelDir, "tiktoken.model"))
	if err != nil {
		return nil, err
	}
	tokens := make([]string, len(ranks))
	for t, r := range ranks {
		if r < 0 || r >= len(tokens) || tokens[r] != "" {
			return nil, fmt.Errorf("tiktoken.model: rank %d twice, or past its %d tokens", r, len(tokens))
		}
		tokens[r] = t
	}
	text := byteLevel()
	spell := func(t string) string {
		var b []rune
		for i := 0; i < len(t); i++ {
			b = append(b, text[t[i]])
		}
		return string(b)
	}
	vocab := make(map[string]int, len(tokens))
	merges := make([][2]string, 0, len(tokens))
	for r, t := range tokens {
		vocab[spell(t)] = r
		if len(t) == 1 {
			continue
		}
		// A token no merge makes is read only as a whole piece of the split
		// text, which ignore_merges looks up first, as tiktoken does (201 of
		// Qwen4's).
		left, ok := lastMerge(ranks, t, r)
		if !ok { // a part of it may rank after it (31 of Qwen4's)
			left, ok = lastMerge(ranks, t, len(tokens))
		}
		if ok {
			merges = append(merges, [2]string{spell(t[:left]), spell(t[left:])})
		}
	}
	added := make([]map[string]any, 0, len(cfg.Added))
	for id, raw := range cfg.Added {
		n, err := strconv.Atoi(id)
		if err != nil {
			return nil, fmt.Errorf("%s: added token %q: %w", path, id, err)
		}
		t := map[string]any{"single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
		if err := json.Unmarshal(raw, &t); err != nil {
			return nil, fmt.Errorf("%s: added token %d: %w", path, n, err)
		}
		t["id"] = n
		added = append(added, t)
	}
	sort.Slice(added, func(i, j int) bool { return added[i]["id"].(int) < added[j]["id"].(int) })
	level := map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
	return json.Marshal(map[string]any{
		"version": "1.0", "truncation": nil, "padding": nil, "added_tokens": added, "normalizer": nil,
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": cfg.Pattern}, "behavior": "Isolated", "invert": false}, level}},
		"post_processor": level, "decoder": level,
		"model": map[string]any{"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": "", "end_of_word_suffix": "",
			"fuse_unk": false, "byte_fallback": false, "ignore_merges": true, "vocab": vocab, "merges": merges},
	})
}

// readRanks is a tiktoken file's tokens, as bytes, and their ranks.
func readRanks(path string) (map[string]int, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	ranks := map[string]int{}
	for i, line := range bytes.Split(raw, []byte("\n")) {
		f := bytes.Fields(line)
		if len(f) == 0 {
			continue
		}
		if len(f) != 2 {
			return nil, fmt.Errorf("%s:%d: not a token and its rank", path, i+1)
		}
		t, err := base64.StdEncoding.DecodeString(string(f[0]))
		if err != nil || len(t) == 0 {
			return nil, fmt.Errorf("%s:%d: not a token in base64", path, i+1)
		}
		if ranks[string(t)], err = strconv.Atoi(string(f[1])); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, i+1, err)
		}
	}
	return ranks, nil
}

// lastMerge merges t's bytes by the ranks under rank, the lowest first, until
// two parts are left: the first one's length.
func lastMerge(ranks map[string]int, t string, rank int) (int, bool) {
	at := make([]int, len(t)+1) // where each part begins, and the end
	for i := range at {
		at[i] = i
	}
	for len(at) > 3 {
		best, where := rank, -1
		for i := 0; i+2 < len(at); i++ {
			if r, ok := ranks[t[at[i]:at[i+2]]]; ok && r < best {
				best, where = r, i
			}
		}
		if where < 0 {
			return 0, false
		}
		at = append(at[:where+1], at[where+2:]...)
	}
	return at[1], true
}

// byteLevel is the character each byte is written as in a byte-level
// vocabulary (GPT-2's).
func byteLevel() [256]rune {
	var out [256]rune
	n := rune(256)
	for b := 0; b < 256; b++ {
		if b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE {
			out[b] = rune(b)
			continue
		}
		out[b] = n
		n++
	}
	return out
}
