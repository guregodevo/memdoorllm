//go:build ggml

package ggml

import "testing"

// Once the weights are made (PinAll), a leaf takes a kept buffer, and a
// freed leaf's buffer is taken by the next leaf of its bucket, of another
// length, with that leaf's values. A leaf made before is not pooled.
func TestALeafTakesTheBufferAFreedLeafGaveBack(t *testing.T) {
	g := New()
	w := g.FromFloats(rnd(5000, 1), 5000).(*tensor)
	if w.pooled {
		t.Fatal("a leaf made before PinAll took a kept buffer")
	}
	g.PinAll()
	if !g.leafPool {
		t.Skip("MEMDOORLLM_GGML_LEAF_POOL=0")
	}
	a := g.FromFloats(rnd(5000, 2), 5000).(*tensor)
	if !a.pooled {
		t.Fatal("a leaf made after PinAll has a buffer of its own")
	}
	buf := a.buf
	a.free()
	want := rnd(5100, 3)
	b := g.FromFloats(want, 5100).(*tensor)
	if b.buf != buf {
		t.Fatalf("a leaf of 5,100 values took buffer %v, not the 5,000's %v (buckets %d, %d)", b.buf, buf, leafBucket(5000*4), leafBucket(5100*4))
	}
	got := g.Floats(g.ScalarMul(b, 2))
	for i := range want {
		if got[i] != 2*want[i] {
			t.Fatalf("value %d: %v, want %v", i, got[i], 2*want[i])
		}
	}
}

func TestLeafBucketsRoundUpByASixteenthAtMost(t *testing.T) {
	for _, n := range []int{1, 4096, 4097, 5000 * 4, 1 << 20, 3<<20 + 1, leafPoolMax} {
		k := leafBucket(n)
		if k < n || k > max(n, 4096)+max(n, 4096)/16 {
			t.Fatalf("bucket of %d: %d", n, k)
		}
	}
	if leafBucket(leafPoolMax+1) != 0 {
		t.Fatal("a leaf past leafPoolMax was given a bucket")
	}
}
