//go:build ggml

package ggml

import (
	"runtime"
	"testing"
	"time"
)

// What is made of a weight is an input of its own to the ops that read it
// (the gate mix's stacked halves): a weight collected while a graph read
// it freed it under the graph (finding 414). It is let go with the weight,
// and lives while it is held.
func TestWhatIsMadeOfAWeightOutlivesTheWeight(t *testing.T) {
	g := New()
	defer g.Close()
	const K, N = 4, 3
	vals := rnd(K*N, 51)
	made := func() *tensor {
		w := g.FromFloats(vals, K, N)
		g.Pin(w)
		return g.transposedWeight(as(w))
	}()
	if made == nil {
		t.Fatal("no transpose of the weight")
	}
	y := g.ScalarMul(made, 1) // a pending node reads it; the weight is held by nothing
	for i := 0; i < 10; i++ {
		runtime.GC()
		time.Sleep(10 * time.Millisecond) // the weight's finalizer runs
	}
	if made.freed {
		t.Fatal("what was made of a weight was freed with the weight while a node read it")
	}
	got := g.Floats(y)
	for k := 0; k < K; k++ {
		for n := 0; n < N; n++ {
			if got[n*K+k] != vals[k*N+n] {
				t.Fatalf("value (%d, %d): %g, want %g", n, k, got[n*K+k], vals[k*N+n])
			}
		}
	}
	runtime.KeepAlive(made)
}
