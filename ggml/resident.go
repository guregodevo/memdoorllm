//go:build ggml

package ggml

/*
#include "ggml-alloc.h"
#include "ggml-backend.h"

static int64_t memdoorllm_dev_total(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return 0;
	size_t free = 0, total = 0;
	ggml_backend_dev_memory(dev, &free, &total);
	return (int64_t) total;
}
*/
import "C"

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
)

// Every device buffer the backend makes is counted by what it holds until
// it is freed, so that what a card's memory goes to can be read rather than
// inferred from an allocation log: the allocations of a load and of eight
// streams on an RTX 5090 added up to more than the card, because the log
// shows what is made and not what is given back (2026-11-28).

// What a buffer holds.
const (
	heldWeights   = "weights, repacked"     // Q4_1, Q4_K, Q8_0, NVFP4 or f16 copies of the model's packed weights
	heldLeaves    = "leaves"                // tensors made from the host: the model's words, scales and small weights, inputs
	heldCaches    = "caches"                // a conversation's keys and values
	heldPools     = "pools"                 // a batch's keys and values, B rows a buffer
	heldBatches   = "batches"               // a flushed graph's results and intermediates
	heldSteps     = "recorded steps"        // a recorded decode step's results and intermediates
	heldSurvivors = "survivors"             // results moved to buffers of their own (own)
	heldSpare     = "survivor buffers kept" // freed survivors' buffers kept for the next (ownPool)
)

type held struct {
	owner *Backend
	what  string
	bytes int64
}

var ledger = struct {
	sync.Mutex
	bufs    map[C.ggml_backend_buffer_t]held
	gallocs map[C.ggml_gallocr_t]held
}{bufs: map[C.ggml_backend_buffer_t]held{}, gallocs: map[C.ggml_gallocr_t]held{}}

// noteBuf counts a buffer b just made as holding what.
func (b *Backend) noteBuf(buf C.ggml_backend_buffer_t, what string) {
	if buf == nil {
		return
	}
	ledger.Lock()
	ledger.bufs[buf] = held{b, what, int64(C.ggml_backend_buffer_get_size(buf))}
	ledger.Unlock()
}

// freeBuf frees a buffer and its count.
func freeBuf(buf C.ggml_backend_buffer_t) {
	if buf == nil {
		return
	}
	ledger.Lock()
	what := ledger.bufs[buf].what
	delete(ledger.bufs, buf)
	ledger.Unlock()
	if noteFreedBuf(buf, what) {
		return // kept while checking (ctxcheck.go)
	}
	if lateFree && !bool(C.ggml_backend_buffer_is_host(buf)) && inFlight() {
		late.Lock()
		late.bufs = append(late.bufs, buf)
		late.bytes += int64(C.ggml_backend_buffer_get_size(buf))
		late.Unlock()
		return
	}
	freeBufNow(buf, what)
}

func freeBufNow(buf C.ggml_backend_buffer_t, what string) {
	if memLog {
		size, t0 := C.ggml_backend_buffer_get_size(buf), time.Now()
		C.ggml_backend_buffer_free(buf)
		logFree(what, size, time.Since(t0))
		return
	}
	C.ggml_backend_buffer_free(buf)
}

// logFree prints a free that took the host a while, with
// MEMDOORLLM_GGML_MEMLOG=1: cudaFree waits for the device.
func logFree(what string, size C.size_t, d time.Duration) {
	if d > 500*time.Microsecond {
		fmt.Fprintf(os.Stderr, "ggml free: %s %.1f MiB took %.1f ms\n", what, float64(size)/(1<<20), float64(d)/1e6)
	}
}

// relabel counts a buffer, taken by b, as holding what.
func (b *Backend) relabel(buf C.ggml_backend_buffer_t, what string) {
	ledger.Lock()
	defer ledger.Unlock()
	if h, ok := ledger.bufs[buf]; ok {
		ledger.bufs[buf] = held{b, what, h.bytes}
	}
}

// noteGalloc counts a graph allocator's buffer, once it has laid a graph
// out, as holding what.
func (b *Backend) noteGalloc(g C.ggml_gallocr_t, what string) {
	ledger.Lock()
	ledger.gallocs[g] = held{b, what, int64(C.ggml_gallocr_get_buffer_size(g, 0))}
	ledger.Unlock()
}

// liveBatches is the bytes of b's batches whose results are still held,
// but g's: what a layout has beside it on the device.
func (b *Backend) liveBatches(g C.ggml_gallocr_t) int64 {
	ledger.Lock()
	defer ledger.Unlock()
	var n int64
	for k, h := range ledger.gallocs {
		if h.owner == b && h.what == heldBatches && k != g {
			n += h.bytes
		}
	}
	return n
}

// freeGalloc frees a graph allocator, its buffer and its count.
func freeGalloc(g C.ggml_gallocr_t) {
	if g == nil {
		return
	}
	ledger.Lock()
	delete(ledger.gallocs, g)
	ledger.Unlock()
	if lateFree && inFlight() {
		late.Lock()
		late.gallocs = append(late.gallocs, g)
		late.bytes += int64(C.ggml_gallocr_get_buffer_size(g, 0))
		late.Unlock()
		return
	}
	freeGallocNow(g)
}

func freeGallocNow(g C.ggml_gallocr_t) {
	if memLog {
		size, t0 := C.ggml_gallocr_get_buffer_size(g, 0), time.Now()
		C.ggml_gallocr_free(g)
		logFree("a batch", size, time.Since(t0))
		return
	}
	C.ggml_gallocr_free(g)
}

// Resident is what a backend's buffers hold, in bytes, by what for (the
// held* names), and on a GPU the device's memory in use: what is in use
// past Held is the device's own (the CUDA context, ggml-cuda's pool of
// temporaries) or another process's.
type Resident struct {
	By         map[string]int64
	Held       int64
	DeviceUsed int64 // 0 on the CPU
}

// Resident reads b's counts.
func (b *Backend) Resident() Resident {
	r := Resident{By: map[string]int64{}}
	memMu.Lock()
	ledger.Lock()
	for _, h := range ledger.bufs {
		if h.owner == b {
			r.By[h.what] += h.bytes
		}
	}
	for _, h := range ledger.gallocs {
		if h.owner == b {
			r.By[h.what] += h.bytes
		}
	}
	for _, l := range ownPool.free {
		for _, o := range l {
			if h := ledger.bufs[o.buf]; h.owner == b {
				r.By[heldSurvivors] -= h.bytes
				r.By[heldSpare] += h.bytes
			}
		}
	}
	ledger.Unlock()
	memMu.Unlock()
	for k, v := range r.By {
		if v == 0 {
			delete(r.By, k)
		}
		r.Held += v
	}
	if !b.cpu {
		r.DeviceUsed = int64(C.memdoorllm_dev_total(b.be)) - b.devFree()
	}
	return r
}

// HeldBy is Resident's bytes by what for, with "device used" the device's
// memory in use on a GPU (engine.HeldReader): what a run's /metrics gives
// beside the plan's weights and caches.
func (b *Backend) HeldBy() map[string]int64 {
	r := b.Resident()
	if r.DeviceUsed > 0 {
		r.By["device used"] = r.DeviceUsed
	}
	return r.By
}

func (r Resident) String() string {
	var ks []string
	for k := range r.By {
		ks = append(ks, k)
	}
	sort.Slice(ks, func(i, j int) bool { return r.By[ks[i]] > r.By[ks[j]] })
	var parts []string
	for _, k := range ks {
		parts = append(parts, fmt.Sprintf("%s %.1f", k, float64(r.By[k])/(1<<20)))
	}
	s := fmt.Sprintf("held %.1f MiB: %s", float64(r.Held)/(1<<20), strings.Join(parts, ", "))
	if r.DeviceUsed > 0 {
		s += fmt.Sprintf("; device used %.1f MiB, %.1f of it outside memdoorllm's buffers", float64(r.DeviceUsed)/(1<<20), float64(r.DeviceUsed-r.Held)/(1<<20))
	}
	return s
}

// residentTimer prints what is held two seconds after the last flush, with
// MEMDOORLLM_GGML_MEMLOG=1: once after the load, once after a burst of
// requests, when the device's memory in use is what stays.
var residentTimer struct {
	sync.Mutex
	t *time.Timer
}

// LogResident prints what is held now, after what, with MEMDOORLLM_GGML_MEMLOG=1
// (a slot's prefill and join on fixed rows: where a batch's memory grows).
func (b *Backend) LogResident(after string) {
	if memLog {
		fmt.Fprintf(os.Stderr, "ggml resident after %s: %s\n", after, b.Resident())
	}
}

// logResident arms the timer. Called at every flush.
func (b *Backend) logResident() {
	if !memLog {
		return
	}
	residentTimer.Lock()
	defer residentTimer.Unlock()
	if residentTimer.t != nil {
		residentTimer.t.Reset(2 * time.Second)
		return
	}
	residentTimer.t = time.AfterFunc(2*time.Second, func() {
		b.mu.Lock()
		closed := b.be == nil
		b.mu.Unlock()
		if !closed {
			fmt.Fprintf(os.Stderr, "ggml resident: %s\n", b.Resident())
		}
	})
}

// lateFree is MEMDOORLLM_GGML_LATE_FREE (on unless 0): a device buffer freed
// while a flush may still be computing is freed at the next wait for the
// device (freeLate), not now. cudaFree waits for the device: the first
// buffer a prompt's chunk freed (a leaf, a state, the chunk before's
// batch) held the host until the chunk's graph ended, ~70 ms, and the host
// recorded the next chunk only after, the GPU idle ~30 ms a 1,024-token
// chunk of Qwen4-35B-A3B, ~1 s of a 32k prompt on an RTX 3090 (2026-12-23).
// Finding 370 tried it on bursts, where it changed nothing: there a new
// leaf's copy waited for the device first (newFrom).
var lateFree = envvar.Getenv("MEMDOORLLM_GGML_LATE_FREE") != "0"

// late holds the buffers and graph allocators freed while a flush computed.
var late struct {
	sync.Mutex
	bufs    []C.ggml_backend_buffer_t
	gallocs []C.ggml_gallocr_t
	bytes   int64
}

// lateBytes is what the late frees will give back: free memory counts it
// (devFree, quickFree), and an allocation that finds no room frees them.
func lateBytes() int64 {
	late.Lock()
	defer late.Unlock()
	return late.bytes
}

// inFlight is whether a flush may still be computing (settle).
func inFlight() bool {
	inflight.Lock()
	defer inflight.Unlock()
	return inflight.be != nil
}

// freeLate frees what was freed late: at a wait for the device (settle),
// and when an allocation finds no room (it waits for the device then). It
// says whether it freed any.
func freeLate() bool {
	late.Lock()
	bufs, gs := late.bufs, late.gallocs
	late.bufs, late.gallocs, late.bytes = nil, nil, 0
	late.Unlock()
	for _, buf := range bufs {
		freeBufNow(buf, "freed late")
	}
	for _, g := range gs {
		freeGallocNow(g)
	}
	return len(bufs)+len(gs) > 0
}

// reuseBatch is MEMDOORLLM_GGML_REUSE_BATCH (on unless 0): when a layout
// waits for the graph computing to free room (askRoom), the batch freed
// late whose buffer holds the layout is taken back for it, not freed and
// allocated again. cudaMalloc of a prompt chunk's ~800 MB batch right after
// cudaFree of the one before took 24 ms on a nearly full RTX 3090 (1.9 ms
// on an empty one), the GPU idle meanwhile: 32 chunks of a 32k prompt of
// Qwen4-35B-A3B (2026-12-23). The graph has ended when it is taken.
var reuseBatch = envvar.Getenv("MEMDOORLLM_GGML_REUSE_BATCH") != "0"

// takeLateGalloc waits for the graph computing, takes from the late frees
// the graph allocator with the largest buffer that holds need bytes and no more than most, and
// frees the rest (freeLate). Nil when none holds need; short is then how
// many bytes the largest lacked (0 with none).
func takeLateGalloc(need, most int64) (g C.ggml_gallocr_t, short int64) {
	inflight.Lock()
	if inflight.be != nil {
		C.ggml_backend_synchronize(inflight.be)
		inflight.be = nil
	}
	inflight.Unlock()
	late.Lock()
	best, bestSize, largest := -1, int64(0), int64(0)
	for i, x := range late.gallocs {
		n := int64(C.ggml_gallocr_get_buffer_size(x, 0))
		largest = max(largest, n)
		if n >= need && n <= most && n > bestSize {
			best, bestSize = i, n
		}
	}
	if best >= 0 {
		g = late.gallocs[best]
		late.gallocs = append(late.gallocs[:best], late.gallocs[best+1:]...)
		late.bytes -= bestSize
	} else if largest > 0 && largest < need {
		short = need - largest
	}
	late.Unlock()
	freeLate()
	return g, short
}
