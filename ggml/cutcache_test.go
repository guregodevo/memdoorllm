//go:build ggml

package ggml

import (
	"runtime"
	"testing"
	"weak"

	"github.com/guregodevo/memdoorllm/engine"
)

// A CUT OF A CACHE KEEPS THE CACHE IT READS.
//
// A cache cut back (KVCache.Truncate: the draft layer's keys after its
// proposal) is a view of the cache's buffer: computed, it has no memory of
// its own. When the cache was let go its finalizer freed that buffer, and
// the next append copied the cut from freed memory (cudaMemcpyAsync:
// invalid argument on an RTX 3090, #507). Computed, the cut keeps the
// cache, and reads its rows.
func TestACutOfACacheKeepsTheCacheItReads(t *testing.T) {
	const L, H, D = 15, 1, 16
	g := New()
	defer g.Close()
	keys := func(n int, seed int64) engine.Tensor {
		return g.Cast(g.FromFloats(rnd(n*H*D, seed), 1, H, n, D), engine.F16)
	}
	cache := g.Concat(keys(L-2, 1), keys(2, 2), 2)
	g.Floats(cache)
	held := weak.Make(as(cache))
	cut := g.Slice(cache, 2, 0, L-2)
	g.Floats(cut) // computed: a result of its batch
	cache = nil
	for range 3 {
		runtime.GC()
	}
	if held.Value() == nil {
		t.Fatal("the cache was collected under its cut")
	}
	got, want := g.Floats(cut), g.Floats(keys(L-2, 1))
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("row value %d: %g, want %g", i, got[i], want[i])
		}
	}
	runtime.KeepAlive(cut)
}
