package llm

import (
	"math"
	"testing"
)

// The perplexities the self-check read (RTX 3090, 2026-12-25), the norms by
// their weight as loaded and by their weight plus one: plus one is taken
// where the checkpoint stores weight - 1, not where the two read alike.
func TestNormsPlusOneAreTakenOnlyWellPastTheWeightAsLoaded(t *testing.T) {
	for _, c := range []struct {
		model        string
		loaded, plus float64
		wantPlus     bool
	}{
		{"gemma3_text", 91590334.91, 73.17, true},
		{"muse_glimmer", 159461.60, 144.03, true},
		{"qwen4_moe, a turn", 41.25, 38.83, false},
		{"qwen4_moe, its reply", 6.39, 6.28, false},
		{"qwen4_moe, its reply again", 6.39, 6.76, false},
		{"nothing read before", math.Inf(1), 38.83, true},
	} {
		if got := offsetBeats(true, c.plus, false, c.loaded); got != c.wantPlus {
			t.Errorf("%s: plus one %.2f against %.2f as loaded: taken %v, want %v", c.model, c.plus, c.loaded, got, c.wantPlus)
		}
	}
	if !offsetBeats(true, 70, true, 73) || !offsetBeats(false, 70, true, 73) {
		t.Error("a better reading with no change to plus one waits for the margin")
	}
}
