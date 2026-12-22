//go:build ggml

package ggml

import "testing"

// The prefill window follows the free memory and the prompt: the largest of
// 256 to 2,048 tokens whose forward fits in half of what is free, before a
// chunk's forward is measured.
func TestPrefillChunkFollowsFreeMemory(t *testing.T) {
	const gb = int64(1) << 30
	for _, tc := range []struct {
		name   string
		free   int64
		tokens int
		want   int
	}{
		{"an A100 with the 4-bit 27B loaded, 12k prompt", 58 * gb, 12000, 2048},
		{"a 32 GB card with the 27B loaded, 12k prompt", 11 * gb, 12000, 1024},
		{"a 24 GB card with the 27B loaded, 12k prompt", 3 * gb, 12000, 256},
		{"the same card, 1.5k prompt", 3 * gb, 1500, 1024},
		{"a 32 GB card, 100k prompt", 11 * gb, 100000, 256},
		{"nothing free", 0, 1000, 256},
		{"a device that names no memory", -1, 1000, 256},
	} {
		if got := prefillChunkFor(tc.free, 0, 0, 0, tc.tokens, -1); got != tc.want {
			t.Errorf("%s: %d tokens a forward, want %d", tc.name, got, tc.want)
		}
	}
}

// Once a chunk's forward is measured, the window is what a token took on
// this model, in three quarters of what is free and kept for reuse.
func TestPrefillChunkFollowsWhatAChunkTook(t *testing.T) {
	const mb, gb = int64(1) << 20, int64(1) << 30
	for _, tc := range []struct {
		name             string
		free, kept, per  int64
		at, tokens, want int
	}{
		// Qwen4-35B at 40 streams in a burst (finding 392): 1,146 MiB for
		// 1,151 tokens, 2.5 GB free and 0.9 GB kept.
		{"Qwen4 in a burst", 2500 * mb, 900 * mb, 1020 * 1024, 1151, 1151, 2048},
		{"the same, nothing kept", 2500 * mb, 0, 1020 * 1024, 1151, 1151, 1024},
		{"the same, measured unread", 2500 * mb, 900 * mb, 0, 0, 1151, 512},
		{"a longer prompt counts its scores past the measure", 2500 * mb, 900 * mb, 1020 * 1024, 1151, 12000, 512},
		{"nothing free", 0, 0, 1 * mb, 1151, 1151, 256},
		{"room for all", 20 * gb, 0, 1 * mb, 2048, 2048, 2048},
	} {
		if got := prefillChunkFor(tc.free, tc.kept, tc.per, tc.at, tc.tokens, -1); got != tc.want {
			t.Errorf("%s: %d tokens a forward, want %d", tc.name, got, tc.want)
		}
	}
}

// A LONG PROMPT'S CHUNK FOLLOWS WHAT A CONTEXT TOKEN WAS MEASURED TO ADD.
//
// Two prompts measured, of 2,048 and 32,050 tokens, give the line of what
// a chunk's token takes by the prompt's length: with 16 bytes a context
// token measured (masked flash attention holds no scores) a 32k prompt on
// 1.6 GB free is read in chunks of 1,024, where the prior's 256 bytes kept
// it to 256. A prompt measured at one length only keeps the prior.
func TestALongPromptsChunkFollowsWhatAContextTokenWasMeasuredToAdd(t *testing.T) {
	const mb = int64(1) << 20
	b := &Backend{}
	for _, m := range []struct {
		n, ctx int
		peak   int64
	}{{512, 2048, 512 * (mb / 2)}, {256, 32050, 256 * (mb/2 + 16*30002)}} {
		b.chunk.asked, b.chunk.askedCtx, b.chunk.peak = m.n, m.ctx, m.peak
		b.measureChunk()
	}
	per, at, slope := b.chunkFit()
	if at != 2048 || per != mb/2 || slope != 16 {
		t.Fatalf("fit %d bytes at %d, %d a context token; want %d at 2048, 16", per, at, slope, mb/2)
	}
	if got := prefillChunkFor(1600*mb, 0, per, at, 32050, slope); got != 1024 {
		t.Errorf("a 32k prompt on 1.6 GB free: chunks of %d, want 1024", got)
	}
	if got := prefillChunkFor(1600*mb, 0, per, at, 32050, -1); got != 256 {
		t.Errorf("the prior: chunks of %d, want 256", got)
	}
}
