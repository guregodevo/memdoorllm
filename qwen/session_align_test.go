package qwen

import (
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// keysCache is an attention-style cache: it can be cut back to any length.
type keysCache struct{ n int }

func (c *keysCache) Len() int                         { return c.n }
func (c *keysCache) CanTruncate(int) bool             { return true }
func (c *keysCache) Truncate(_ engine.Backend, n int) { c.n = n }
func (c *keysCache) Mark()                            {}
func (c *keysCache) Forget(int)                       {}
func (c *keysCache) Tensors() []engine.Tensor         { return nil }

// A prompt's chunks end where the keys read number a multiple of what the
// backend's attention wants, whatever token the prompt is read from: a
// prompt that goes on from 37 shared tokens ended every chunk 37 past a
// multiple of 256, and ggml-cuda's attention took its slower kernels for
// the whole prompt (Muse Glimmer 30B, 30,000 tokens: 13.5 s of attention
// against 5.1 s read from token 0).
func TestAPromptsChunksEndOnTheKeyCountTheBackendWants(t *testing.T) {
	const vocab = 8
	ids := func(n int, from int32) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = from + int32(i%5)
		}
		return out
	}
	shared := ids(37, 1)
	long := append(append([]int32(nil), shared...), ids(5000, 2)...)
	ends := func(align, chunk int) ([]int, int) {
		var got []int
		most := 0
		s := &Session{
			NLayers: 1, Vocab: vocab, PrefillChunk: chunk, KeyAlign: align,
			NewCache: func(int) LayerCache { return &keysCache{} },
			Forward: func(b engine.Backend, _ engine.Tensor, seqLen, offset int, caches []LayerCache) engine.Tensor {
				for _, c := range caches {
					c.(*keysCache).n += seqLen
				}
				if len(got) > 0 && offset != got[len(got)-1] && offset != 0 {
					t.Fatalf("a chunk starts at %d, the one before ended at %d", offset, got[len(got)-1])
				}
				got, most = append(got, offset+seqLen), max(most, seqLen)
				return b.FromFloats(make([]float32, vocab), 1, 1, vocab)
			},
		}
		b := cpu.New()
		if s.Prefill(b, shared, nil) == nil {
			t.Fatal("no logits")
		}
		got, most = nil, 0
		if s.Prefill(b, long, nil) == nil {
			t.Fatal("no logits")
		}
		if s.Reused != len(shared) {
			t.Fatalf("the prompt was read from %d, want %d", s.Reused, len(shared))
		}
		if got[len(got)-1] != len(long) {
			t.Fatalf("the chunks end at %d of %d tokens", got[len(got)-1], len(long))
		}
		return got, most
	}
	for _, chunk := range []int{2048, 256, 300} {
		plain, _ := ends(0, chunk)
		if plain[0] != len(shared)+chunk {
			t.Fatalf("chunks of %d, no alignment: the first ends at %d", chunk, plain[0])
		}
		got, most := ends(256, chunk)
		if most > chunk {
			t.Errorf("chunks of %d: one of %d tokens", chunk, most)
		}
		off := 0
		for _, e := range got {
			if e%256 != 0 && e < len(long)-1 { // the prompt's end and its end mark are where they are
				off++
			}
		}
		if off != 0 || chunk%256 == 0 && len(got) > len(plain)+1 { // a size that is no multiple loses its remainder each chunk
			t.Errorf("chunks of %d end at %v (%d off a multiple of 256, %d chunks for %d unaligned)", chunk, got, off, len(got), len(plain))
		}
	}
	// Smaller than the alignment: a chunk is never lengthened, so its end is where its size puts it.
	if got, most := ends(256, 100); most > 100 || len(got) < 50 {
		t.Errorf("chunks of 100: %d chunks, the longest %d", len(got), most)
	}
	for _, c := range []struct{ P, i, end, n, align, want int }{
		{37, 0, 2048, 5000, 256, 2011}, {37, 2011, 4059, 5000, 256, 4059}, {0, 0, 2048, 5000, 256, 2048},
		{37, 4059, 5000, 5000, 256, 5000}, {37, 0, 2048, 5000, 0, 2048}, {37, 0, 100, 5000, 256, 100}, {300, 0, 256, 5000, 256, 212},
	} {
		if got := alignedEnd(c.P, c.i, c.end, c.n, c.align); got != c.want {
			t.Errorf("alignedEnd(%d, %d, %d, %d, %d) = %d, want %d", c.P, c.i, c.end, c.n, c.align, got, c.want)
		}
	}
}
