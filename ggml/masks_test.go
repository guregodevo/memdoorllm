//go:build ggml

package ggml

import "testing"

// A LONG PROMPT'S MASKS GO WITH ITS CHUNKS.
//
// Each chunk of a prompt makes masks for its own count of keys, one for the
// layers that read all of them and one for a sliding window. The last 64
// were kept whatever their size: 1.5 GiB at 30,000 tokens (#552). A short
// prompt's stay for the next one of its length, and what a chunk makes is
// counted in what it takes of the device (LaidOut).
func TestALongPromptsMasksGoWithItsChunks(t *testing.T) {
	b := New()
	defer b.Close()
	leaves := func() int64 { return b.Resident().By[heldLeaves] }
	const chunk = 256
	most := int64(0)
	for at := chunk; at <= 24*1024; at += 1024 {
		for _, w := range []int{0, 2048, 0} {
			b.maskFor(chunk, at, at, w)
		}
		if want := int64(2 * 4 * chunk * at); b.masksMade != want {
			t.Fatalf("a chunk at %d keys counts %d bytes of masks, want %d", at, b.masksMade, want)
		}
		most = max(most, leaves())
		b.Sweep()
		if n := leaves(); n > masksKept {
			t.Fatalf("%d MiB of masks kept past the chunk at %d keys", n>>20, at)
		}
	}
	if most > masksKept+2*4*chunk*24*1024 {
		t.Errorf("%d MiB of masks at once", most>>20)
	}
	b.maskFor(1, 512, 512, 0) // a step's
	b.maskFor(2048, 24*1024, 24*1024, 0)
	b.Sweep()
	if len(b.masks) != 1 {
		t.Errorf("%d masks kept, want the step's alone", len(b.masks))
	}
	kept := b.maskFor(64, 512, 512, 0)
	b.Sweep()
	if b.maskFor(64, 512, 512, 0) != kept {
		t.Error("a short prompt's mask was made again")
	}
}
