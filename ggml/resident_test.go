//go:build ggml

package ggml

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A BACKEND HOLDS NOTHING BEFORE IT IS ASKED FOR SOMETHING.
//
// New made fourteen arenas, 640 MiB, which no flush has used since
// batches went to ggml's graph allocator: an RTX 5090 held them idle
// beside Inkling 2 Mini's weights.
func TestABackendHoldsNothingAtFirst(t *testing.T) {
	b := New()
	defer b.Close()
	if r := b.Resident(); r.Held != 0 {
		t.Errorf("a new backend holds %s", r)
	}
}

// A REPACKED WEIGHT IS ITS ONLY COPY.
//
// An affine 4-bit weight's repack (Q4_K on this CPU, Q4_1 on a device)
// and an nvfp4 stack of experts' (NVFP4): once made, the packed words,
// the scales and the zero points they were made from are freed. The
// experts' scales stayed, 1.3 GB of an RTX 5090 on Inkling 2 Mini.
func TestARepackedWeightIsItsOnlyCopy(t *testing.T) {
	b := New()
	defer b.Close()
	leaves := func() int64 { return b.Resident().By[heldLeaves] }

	const out, in, gs = 64, 256, 64
	x := b.FromFloats(rnd(2*in, 1), 1, 2, in)
	before := leaves()
	w := b.FromRaw(engine.U32, rndPackedU32(out*in/8, 2), out, in/8)
	sc, bi := b.FromFloats(rnd(out*in/gs, 3), out, in/gs), b.FromFloats(rnd(out*in/gs, 4), out, in/gs)
	if leaves() == before {
		t.Fatal("the weight's leaves are not counted")
	}
	b.Floats(b.QuantMatmul(x, w, sc, bi, true, gs, 4))
	if got := leaves(); got != before {
		t.Errorf("after the affine weight's repack the leaves hold %d bytes more than before it was loaded", got-before)
	}

	const E, eo, ei = 4, 64, 128
	xe := b.FromFloats(rnd(3*ei, 5), 1, 3, 1, 1, ei)
	ids := b.FromInt32([]int32{0, 3, 1, 2, 3, 0}, 1, 3, 2)
	b.unitScale() // NVFP4's matmul takes a scale: one float of 1, kept for the backend's life
	before = leaves()
	scales := make([]byte, E*eo*ei/16)
	for i := range scales {
		scales[i] = byte(0x30 + i%8) // e4m3 scales near 1
	}
	ew := b.FromRaw(engine.U32, rndPackedU32(E*eo*ei/8, 6), E, eo, ei/8)
	es := b.FromRaw(engine.U8, scales, E, eo, ei/16)
	b.Floats(b.GatherModeMatmul(xe, ew, es, ids, 16, 4, "nvfp4"))
	if got := leaves(); got != before {
		t.Errorf("after the experts' repack the leaves hold %d bytes more than before they were loaded", got-before)
	}
	if q := ew.(*tensor).q4; q == nil || q.t._type != 40 {
		t.Errorf("the experts are not NVFP4")
	}
}

// A KEPT SURVIVOR BUFFER NOT TAKEN AGAIN IS FREED.
//
// A pinned result gets a buffer of its own; unpinned and swept, the buffer
// is kept for the next survivor of its size, and freed when none takes it
// within ownPoolAge graphs.
func TestAKeptBufferNotTakenAgainIsFreed(t *testing.T) {
	b := New()
	defer b.Close()
	a := b.FromFloats(rnd(4096, 7), 64, 64)
	sq := b.Mul(a, a)
	b.Eval(sq)
	b.Pin(a, sq)
	b.Unpin(sq)
	b.Sweep()
	if kept := b.Resident().By[heldSpare]; kept == 0 {
		t.Fatal("the survivor's buffer is not kept")
	}
	for i := 0; i < 2*ownPoolAge; i++ {
		b.Eval(b.Add(a, a))
	}
	if kept := b.Resident().By[heldSpare]; kept != 0 {
		t.Errorf("%d bytes of survivor buffers are kept after %d graphs that took none", kept, 2*ownPoolAge)
	}
}

// A FREED CACHE BUFFER IS TAKEN AGAIN WITH THE CACHE POOL.
//
// With MEMDOORLLM_GGML_CACHE_POOL=1 a cache's buffer goes back to the kept
// buffers when the cache is freed, and the next cache of that size takes
// it, cleared, without a new allocation. Without the switch each cache has
// a buffer of its own, freed with it.
func TestAFreedCacheBufferIsTakenAgainWithTheCachePool(t *testing.T) {
	b := New()
	defer b.Close()
	shape := []int{1, 2, 40, 64}
	make2 := func() *batch {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.newCacheBuffer(shape, 2, false, 0)
	}
	release := func(g *batch) {
		memMu.Lock()
		g.refs = 1
		g.release()
		memMu.Unlock()
	}
	t.Setenv("MEMDOORLLM_GGML_CACHE_POOL", "1")
	g := make2()
	if !g.pooled {
		t.Fatal("a cache buffer with the cache pool is not given back to it")
	}
	first := g.buf
	release(g)
	again := make2()
	if again.buf != first {
		t.Errorf("a cache of the same size did not take the freed buffer")
	}
	release(again)
	t.Setenv("MEMDOORLLM_GGML_CACHE_POOL", "0")
	if own := make2(); own.pooled {
		t.Errorf("a cache buffer without the cache pool is given back to it")
	} else {
		release(own)
	}
}

// AN ALLOCATION WITH NO ROOM TAKES THE KEPT BUFFERS FIRST.
//
// The buffers kept for reuse are freed when an allocation finds no room,
// before anything is given up, and with nothing to give up: the cache
// pool's kept 4 GiB left a key and value pool no room at 40 streams of
// Qwen4, a panic (finding 392).
func TestAnAllocationWithNoRoomTakesTheKeptBuffersFirst(t *testing.T) {
	b := New()
	defer b.Close()
	t.Setenv("MEMDOORLLM_GGML_CACHE_POOL", "1")
	b.mu.Lock()
	g := b.newCacheBuffer([]int{1, 2, 40, 64}, 2, false, 0)
	b.mu.Unlock()
	memMu.Lock()
	drainOwned(b.buft)
	g.refs = 1
	g.release() // its buffer is kept
	kept := ownPool.bytes
	memMu.Unlock()
	if kept == 0 {
		t.Fatal("no buffer kept")
	}
	k := b.Zeros(engine.F32, 1, 2, 8, 64)
	defer func() { failCtxAllocs = 0 }()
	failCtxAllocs = 1 // the device is full until the kept buffer goes
	if p := b.PoolKV([]engine.Tensor{k}, []engine.Tensor{k}, 2, 64, 64, 64); p == nil {
		t.Fatal("no pool")
	}
	memMu.Lock()
	defer memMu.Unlock()
	if ownPool.bytes != 0 {
		t.Errorf("%d bytes still kept", ownPool.bytes)
	}
}
