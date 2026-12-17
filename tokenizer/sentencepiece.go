package tokenizer

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// spTokenizer encodes with a sentencepiece BPE model in Go: a checkpoint
// that ships tokenizer.model and no tokenizer.json (ERNIE 4.5). Special
// tokens (tokenizer_config.json's added_tokens_decoder, added_tokens.json,
// the model's control pieces) are matched in the text first; the rest is
// normalized, its user-defined pieces matched whole there, longest first,
// and the characters between them merged, the best-scored pair first, as
// sentencepiece's bpe_model does, with bytes for what no piece covers
// (byte_fallback). InternLM3's pieces are all user-defined: "▁river" is
// matched after the space became ▁, 182 tokens for a text where matching
// before gave 339.
type spTokenizer struct {
	m        *spModel
	ids      map[string]int32 // the pieces BPE may produce
	user     map[string]int32 // user-defined pieces, matched whole after normalizing
	userLens []int            // their lengths in bytes, longest first
	specials map[string]int32 // matched whole in the text
	special  map[int32]bool   // skipped by Decode
	byteIDs  [256]int32
	bos      int32
	// longest special first, for leftmost-longest matching
	specialList []string
	firstByte   [256]bool // a special starts with it
}

const spSpace = "▁"

func newSentencePiece(dir string) (*spTokenizer, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer.model"))
	if err != nil {
		return nil, err
	}
	m, err := parseSPModel(raw)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.model: %w", err)
	}
	if m.modelType != spBPE {
		return nil, fmt.Errorf("tokenizer.model: model type %d; only BPE (2) is read so far", m.modelType)
	}
	if m.normName != "identity" && m.normName != "" {
		return nil, fmt.Errorf("tokenizer.model: normalizer %q; only identity is read so far", m.normName)
	}
	t := &spTokenizer{m: m, ids: map[string]int32{}, user: map[string]int32{}, specials: map[string]int32{}, special: map[int32]bool{}, bos: -1}
	for i := range t.byteIDs {
		t.byteIDs[i] = -1
	}
	for i, p := range m.pieces {
		id := int32(i)
		switch p.typ {
		case pieceNormal, pieceUnused:
			t.ids[p.text] = id
		case pieceUserDefined:
			if p.text != "" {
				t.user[p.text] = id
			}
		case pieceControl:
			t.specials[p.text] = id
			t.special[id] = true
		case pieceUnknown:
			t.special[id] = true
		case pieceByte:
			if len(p.text) == 6 && strings.HasPrefix(p.text, "<0x") {
				if b, err := strconv.ParseUint(p.text[3:5], 16, 8); err == nil {
					t.byteIDs[b] = id
				}
			}
		}
	}
	// Added tokens: tokenizer_config.json's, then added_tokens.json's.
	var cfg struct {
		Added map[string]struct {
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens_decoder"`
		BOS json.RawMessage `json:"bos_token"`
	}
	if b, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); err == nil {
		if err := json.Unmarshal(b, &cfg); err != nil {
			return nil, fmt.Errorf("tokenizer_config.json: %w", err)
		}
	}
	for idStr, a := range cfg.Added {
		id, err := strconv.Atoi(idStr)
		if err != nil {
			continue
		}
		t.specials[a.Content] = int32(id)
		if a.Special {
			t.special[int32(id)] = true
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "added_tokens.json")); err == nil {
		var added map[string]int32
		if err := json.Unmarshal(b, &added); err != nil {
			return nil, fmt.Errorf("added_tokens.json: %w", err)
		}
		for s, id := range added {
			if _, ok := t.specials[s]; !ok {
				t.specials[s] = id
				t.special[id] = true
			}
		}
	}
	var bos string
	if json.Unmarshal(cfg.BOS, &bos) != nil {
		var o struct{ Content string }
		_ = json.Unmarshal(cfg.BOS, &o)
		bos = o.Content
	}
	if id, ok := t.specials[bos]; ok {
		t.bos = id
	}
	lens := map[int]bool{}
	for s := range t.user {
		lens[len(s)] = true
	}
	for n := range lens {
		t.userLens = append(t.userLens, n)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(t.userLens)))
	for s := range t.specials {
		if s != "" {
			t.specialList = append(t.specialList, s)
			t.firstByte[s[0]] = true
		}
	}
	sort.Slice(t.specialList, func(i, j int) bool {
		if len(t.specialList[i]) != len(t.specialList[j]) {
			return len(t.specialList[i]) > len(t.specialList[j])
		}
		return t.specialList[i] < t.specialList[j]
	})
	return t, nil
}

// encode is the ids of text, special tokens matched whole.
func (t *spTokenizer) encode(text string) []int32 {
	var out []int32
	start := 0
	for i := 0; i < len(text); {
		if s, id, ok := t.specialAt(text[i:]); ok {
			out = t.encodeSegment(out, text[start:i], start == 0)
			out = append(out, id)
			i += len(s)
			start = i
			continue
		}
		_, n := utf8.DecodeRuneInString(text[i:])
		i += n
	}
	return t.encodeSegment(out, text[start:], start == 0)
}

func (t *spTokenizer) specialAt(s string) (string, int32, bool) {
	if s == "" || !t.firstByte[s[0]] {
		return "", 0, false
	}
	for _, sp := range t.specialList {
		if strings.HasPrefix(s, sp) {
			return sp, t.specials[sp], true
		}
	}
	return "", 0, false
}

// encodeSegment appends the ids of text with no special token in it. The
// first segment of a text gets the dummy prefix (▁), as Hugging Face's
// Metaspace with prepend_scheme "first".
func (t *spTokenizer) encodeSegment(out []int32, text string, first bool) []int32 {
	if text == "" {
		return out
	}
	if t.m.escapeWS {
		text = strings.ReplaceAll(text, " ", spSpace)
	}
	if t.m.addDummyPrefix && first && !strings.HasPrefix(text, spSpace) {
		text = spSpace + text
	}
	type symbol struct {
		s          string
		prev, next int
		gone       bool
		frozen     bool // a user-defined piece: never merged
	}
	var syms []symbol
	for i := 0; i < len(text); {
		n, frozen := 0, false
		for _, l := range t.userLens {
			if i+l <= len(text) {
				if _, ok := t.user[text[i:i+l]]; ok {
					n, frozen = l, true
					break
				}
			}
		}
		if n == 0 {
			_, n = utf8.DecodeRuneInString(text[i:])
		}
		syms = append(syms, symbol{s: text[i : i+n], prev: len(syms) - 1, next: len(syms) + 1, frozen: frozen})
		i += n
	}
	syms[len(syms)-1].next = -1
	h := &pairHeap{}
	push := func(l, r int) {
		if l < 0 || r < 0 || syms[l].frozen || syms[r].frozen {
			return
		}
		m := syms[l].s + syms[r].s
		id, ok := t.ids[m]
		if !ok {
			return
		}
		heap.Push(h, pair{left: l, right: r, score: t.m.pieces[id].score, size: len(m)})
	}
	for i := 0; i+1 < len(syms); i++ {
		push(i, i+1)
	}
	for h.Len() > 0 {
		p := heap.Pop(h).(pair)
		l, r := &syms[p.left], &syms[p.right]
		if l.gone || r.gone || l.next != p.right || len(l.s)+len(r.s) != p.size {
			continue // stale: a side was merged since
		}
		l.s += r.s
		r.gone = true
		l.next = r.next
		if r.next >= 0 {
			syms[r.next].prev = p.left
		}
		push(l.prev, p.left)
		push(p.left, l.next)
	}
	for i := 0; i >= 0 && i < len(syms); i = syms[i].next {
		s := syms[i].s
		if syms[i].frozen {
			out = append(out, t.user[s])
			continue
		}
		if id, ok := t.ids[s]; ok {
			out = append(out, id)
			continue
		}
		if t.m.byteFallback {
			for j := 0; j < len(s); j++ {
				if id := t.byteIDs[s[j]]; id >= 0 {
					out = append(out, id)
				} else {
					out = append(out, int32(t.m.unkID))
				}
			}
			continue
		}
		out = append(out, int32(t.m.unkID))
	}
	return out
}

// decode is the text of ids, special tokens skipped.
func (t *spTokenizer) decode(ids []int32) string {
	var b strings.Builder
	var bytes []byte
	flush := func() {
		for len(bytes) > 0 {
			r, n := utf8.DecodeRune(bytes)
			if r == utf8.RuneError && n <= 1 {
				b.WriteString("�")
				n = 1
			} else {
				b.WriteRune(r)
			}
			bytes = bytes[n:]
		}
	}
	for _, id := range ids {
		if id < 0 || t.special[id] {
			continue
		}
		if int(id) < len(t.m.pieces) {
			p := t.m.pieces[id]
			if p.typ == pieceByte && len(p.text) == 6 {
				if v, err := strconv.ParseUint(p.text[3:5], 16, 8); err == nil {
					bytes = append(bytes, byte(v))
					continue
				}
			}
			flush()
			b.WriteString(strings.ReplaceAll(p.text, spSpace, " "))
			continue
		}
		flush()
		for s, sid := range t.specials { // an added token that is not special
			if sid == id {
				b.WriteString(s)
				break
			}
		}
	}
	flush()
	out := b.String()
	if t.m.addDummyPrefix {
		out = strings.TrimPrefix(out, " ")
	}
	return out
}

type pair struct {
	left, right int
	score       float32
	size        int
}

// pairHeap pops the best score, then the leftmost pair.
type pairHeap []pair

func (h pairHeap) Len() int { return len(h) }
func (h pairHeap) Less(i, j int) bool {
	if h[i].score != h[j].score {
		return h[i].score > h[j].score
	}
	return h[i].left < h[j].left
}
func (h pairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *pairHeap) Push(x any)   { *h = append(*h, x.(pair)) }
func (h *pairHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}
