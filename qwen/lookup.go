package qwen

import (
	"strconv"

	"github.com/guregodevo/memdoorllm/envvar"
)

// Prompt lookup (MEMDOORLLM_PROMPT_LOOKUP=1): a coder's reply mostly copies
// text that is already in its prompt (the lines around an edit, the old
// string of a replacement). When the last LookupN tokens of the reply occur
// earlier in the prompt or the reply, the LookupK tokens that followed them
// are proposed, the model reads them in one forward and the session keeps
// those it would have sampled itself. The reply is the one plain decoding
// gives.
const (
	lookupEnv       = "MEMDOORLLM_PROMPT_LOOKUP"
	lookupNgramEnv  = "MEMDOORLLM_PROMPT_LOOKUP_NGRAM"
	lookupTokensEnv = "MEMDOORLLM_PROMPT_LOOKUP_TOKENS"
	defaultNgram    = 3
	// lookupPause is the plain steps read after a block before the recorded
	// step starts again (session.go).
	lookupPause   = 2
	defaultTokens = 16
)

// LookupFromEnv is the match length and the proposal length asked for by
// MEMDOORLLM_PROMPT_LOOKUP, 0, 0 when it is off.
func LookupFromEnv() (ngram, tokens int) {
	if envvar.Getenv(lookupEnv) != "1" {
		return 0, 0
	}
	return envInt(lookupNgramEnv, defaultNgram), envInt(lookupTokensEnv, defaultTokens)
}

// lookup indexes a history of tokens by the n tokens before each position.
type lookup struct {
	n, k int
	idx  map[uint64]int // hash of hist[e-n:e] -> e, the latest e
	upTo int            // grams ending at e <= upTo are indexed

}

func newLookup(n, k int) *lookup {
	return &lookup{n: n, k: k, idx: map[uint64]int{}, upTo: n - 1}
}

func (l *lookup) key(hist []int32, e int) uint64 {
	h := uint64(14695981039346656037)
	for _, t := range hist[e-l.n : e] {
		h = (h ^ uint64(uint32(t))) * 1099511628211
	}
	return h
}

// propose is the tokens that followed the last occurrence, before the end of
// hist, of hist's last n tokens: none when they have not occurred.
func (l *lookup) propose(hist []int32) []int32 {
	p := len(hist)
	if p < l.n+1 {
		return nil
	}
	for l.upTo < p-1 {
		l.upTo++
		l.idx[l.key(hist, l.upTo)] = l.upTo
	}
	e, ok := l.idx[l.key(hist, p)]
	if !ok {
		return nil
	}
	for i := 1; i <= l.n; i++ {
		if hist[e-i] != hist[p-i] {
			return nil
		}
	}
	return hist[e:min(e+l.k, p)]
}

func envInt(key string, def int) int {
	if v := envvar.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}
