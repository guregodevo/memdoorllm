//go:build ggml

package ggml

/*
#include <stdlib.h>
#include "ggml.h"
#include "ggml-backend.h"

// memdoorllm_host_buft is the device's pinned host buffer type (cudaMallocHost
// on CUDA), NULL when the backend has none.
static ggml_backend_buffer_type_t memdoorllm_host_buft(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return NULL;
	return ggml_backend_dev_host_buffer_type(dev);
}
*/
import "C"

import (
	"runtime"
	"sort"
	"strconv"
	"sync"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// hostCopy is a tensor's bytes in host memory (engine.HostKeeper): its
// type, shape and first position, to be made again on the device. raw when
// copied synchronously; span when queued on the copy stream into pinned
// memory, read only after the stream has run it (copier.settle).
type hostCopy struct {
	raw   []byte
	span  *pinnedSpan
	dt    engine.DType
	shape []int
	off   int
	n     int // the bytes copied, or to be copied after a WriteRowsTogether
}

func (h *hostCopy) Size() int {
	if h.span != nil {
		return h.span.n
	}
	if h.raw != nil {
		return len(h.raw)
	}
	return h.n
}

// ToHost copies t to host memory (engine.HostKeeper), or returns nil for
// a tensor it cannot make again as it was: a Q8_0 cache, a view. On CUDA
// the copy is queued on a stream of its own, after the work that makes t,
// into pinned memory, and the compute stream goes on: a mark of the 27B
// (96 tensors, 150 MiB) took 57-68 ms copied synchronously, a prompt
// 354-362 ms against 295-300 with the copy left for later (finding 114).
// Without pinned memory to hand it is the synchronous copy.
//
// Inside a WriteRowsTogether the copy is made after its one flush: a
// conversation joining Inkling 2's fixed rows copied each sliding visit's
// mark to host memory, a flush each, 40 blocking computes a join
// (finding 192). Nothing reads the copy before the block ends.
func (b *Backend) ToHost(t engine.Tensor) engine.HostCopy {
	x := as(t)
	if h, held := b.toHostAfterRows(x); held {
		if h == nil {
			return nil
		}
		return h
	}
	b.flush()
	if x.kv8() || !bool(C.ggml_is_contiguous(x.t)) {
		return nil
	}
	h := b.newHostCopy(x)
	b.fillHost(h, x)
	return h
}

func (b *Backend) newHostCopy(x *tensor) *hostCopy {
	return &hostCopy{dt: x.dt, shape: append([]int(nil), x.shape...), off: x.firstPos(), n: int(C.ggml_nbytes(x.t))}
}

// fillHost copies x, computed, into h: queued on the copy stream into
// pinned memory, else synchronously.
func (b *Backend) fillHost(h *hostCopy, x *tensor) {
	if cp := b.copier(); cp != nil {
		if sp := cp.queue(b, x); sp != nil {
			h.span = sp
			runtime.SetFinalizer(h, func(h *hostCopy) { h.span.release() })
			return
		}
	}
	h.raw = b.Bytes(x)
	runtime.KeepAlive(x)
}

// hostAfterRows is a copy to host memory ToHost left to the end of a
// WriteRowsTogether.
type hostAfterRows struct {
	h *hostCopy
	x *tensor
}

// toHostAfterRows is ToHost inside a WriteRowsTogether: the handle now, its
// bytes after the block's flush; held false outside one.
func (b *Backend) toHostAfterRows(x *tensor) (h *hostCopy, held bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rowsHeld == 0 {
		return nil, false
	}
	if x.kv8() || !bool(C.ggml_is_contiguous(x.t)) {
		return nil, true
	}
	h = b.newHostCopy(x)
	b.rowsToHost = append(b.rowsToHost, hostAfterRows{h, x})
	return h, true
}

// ToHostNow is ToHost from inside OnNoRoom's function (engine.HostNower): the
// backend is in the middle of a call, holding its lock, with a graph
// recorded and not laid out. It flushes nothing and locks nothing: the
// device finishes what it was given, and the tensor's bytes are read into
// memory outside Go's heap. nil for a tensor not computed yet, a view or a
// Q8_0 cache.
func (b *Backend) ToHostNow(t engine.Tensor) engine.HostCopy {
	x, ok := t.(*tensor)
	if !ok || x == nil || x.freed || x.t == nil || x.t.data == nil || x.kv8() || !bool(C.ggml_is_contiguous(x.t)) {
		return nil
	}
	n := int(C.ggml_nbytes(x.t))
	h := &hostCopy{dt: x.dt, shape: append([]int(nil), x.shape...), off: x.firstPos()}
	if n == 0 {
		return h
	}
	mem := C.malloc(C.size_t(n))
	if mem == nil {
		return nil
	}
	C.ggml_backend_synchronize(b.be)
	settle()
	C.ggml_backend_tensor_get(x.t, mem, 0, C.size_t(n))
	h.raw = unsafe.Slice((*byte)(mem), n)
	runtime.SetFinalizer(h, func(h *hostCopy) {
		C.free(unsafe.Pointer(&h.raw[0]))
		h.raw = nil
	})
	runtime.KeepAlive(x)
	return h
}

// FromHost makes a tensor ToHost copied on the device again, at the same
// first position (engine.HostKeeper).
func (b *Backend) FromHost(h engine.HostCopy) engine.Tensor {
	hc := h.(*hostCopy)
	var p unsafe.Pointer
	n := len(hc.raw)
	if hc.span != nil {
		b.cp.settle()
		p, n = hc.span.ptr, hc.span.n
	} else if n > 0 {
		p = unsafe.Pointer(&hc.raw[0])
	}
	out := b.newFrom(hc.dt, hc.shape, p, n)
	out.off = hc.off
	runtime.KeepAlive(hc)
	return out
}

// DeviceFree is the device's free bytes, -1 on the CPU (engine.DeviceMemory).
// Over several devices it is the least free one's times their count: the
// layers, and so the caches a token adds, are split evenly, and the first
// device full fails the step.
func (b *Backend) DeviceFree() int64 {
	if b.cpu {
		return -1
	}
	if len(b.devs) > 1 {
		return b.leastFree() * int64(len(b.devs))
	}
	return b.devFree()
}

// pinnedBudget is the pinned host memory the marks' copies may take on CUDA,
// MEMDOORLLM_PINNED_MB (default 4,096; 0: every copy synchronous to pageable
// memory, as before).
var pinnedBudget = func() int64 {
	mb := 4096
	if v := envvar.Getenv("MEMDOORLLM_PINNED_MB"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			mb = n
		}
	}
	return int64(mb) << 20
}()

// pinnedSlabSize is a slab of pinned memory, made when the model opens
// (PrepareHostCopies).
const pinnedSlabSize = 256 << 20

// copier queues copies to host memory on a backend instance of its own on
// the device (its own stream), each after an event recorded on the stream
// of the backend that made the tensor, so the copy engine runs them beside
// the next prompt or step. The device tensors they read are held
// (tensor.copying) until the stream has run them; their pinned spans come
// from slabs made when the model opens, up to pinnedBudget.
type copier struct {
	be C.ggml_backend_t
	ev C.ggml_backend_event_t
	// mu guards the queue, the slabs and their spans: backend instances of
	// one device share the copier (copiers).
	mu      sync.Mutex
	reading []*tensor // queued copies' sources, held until settle
	pending bool
	slabs   []*pinnedSlab
	// relMu guards released, which finalizers append to.
	relMu    sync.Mutex
	released []*pinnedSpan
}

// copiers is the copier of each device, made once (copierFor).
var copiers = struct {
	sync.Mutex
	m map[C.ggml_backend_dev_t]*copier
}{m: map[C.ggml_backend_dev_t]*copier{}}

// maxHeldPerMark is the tensors one mark of the 27B copies (a conv and a
// state for each of its 48 recurrent layers): the copier lets the sources
// of the marks before the last two go.
const maxHeldPerMark = 96

type pinnedSlab struct {
	base unsafe.Pointer
	free []pinnedRange // sorted by offset, merged
}

type pinnedRange struct{ off, n int }

type pinnedSpan struct {
	slab *pinnedSlab
	off  int
	n16  int
	n    int
	ptr  unsafe.Pointer
	cp   *copier
}

// copier is the device's copier (copierFor), nil off CUDA or with
// MEMDOORLLM_PINNED_MB=0.
func (b *Backend) copier() *copier {
	if b.cp != nil || b.cpOff {
		return b.cp
	}
	b.cpOff = true
	if !b.IsCUDA() || pinnedBudget <= 0 {
		return nil
	}
	b.cp = copierFor(b.be)
	return b.cp
}

// PrepareHostCopies makes the device's copier and its pinned memory now,
// when the model opens: cudaMallocHost took 111 ms for 256 MiB on an RTX
// 5090 host and holds up the device's other calls while it runs, so made
// beside the first requests it slowed them (4 GiB: ~1.8 s).
func (b *Backend) PrepareHostCopies() { b.copier() }

// copierFor is the copier of be's device, made with its slabs the first
// time: a backend instance of its own on the device (its own stream), an
// event, and pinned memory up to pinnedBudget.
func copierFor(be C.ggml_backend_t) *copier {
	buft := C.memdoorllm_host_buft(be)
	dev := C.ggml_backend_get_device(be)
	if buft == nil || dev == nil {
		return nil
	}
	copiers.Lock()
	defer copiers.Unlock()
	if cp, ok := copiers.m[dev]; ok {
		return cp
	}
	cbe := C.ggml_backend_dev_init(dev, nil)
	ev := C.ggml_backend_event_new(dev)
	if cbe == nil || ev == nil {
		return nil
	}
	cp := &copier{be: cbe, ev: ev}
	for made := int64(0); made+pinnedSlabSize <= pinnedBudget; made += pinnedSlabSize {
		buf := C.ggml_backend_buft_alloc_buffer(buft, C.size_t(pinnedSlabSize))
		if buf == nil {
			break
		}
		cp.slabs = append(cp.slabs, &pinnedSlab{base: C.ggml_backend_buffer_get_base(buf), free: []pinnedRange{{0, pinnedSlabSize}}})
	}
	copiers.m[dev] = cp
	return cp
}

// queue queues x's copy into a pinned span and returns the span, or nil
// when no span is free (the caller copies synchronously).
func (cp *copier) queue(b *Backend, x *tensor) *pinnedSpan {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	if len(cp.reading) >= 2*maxHeldPerMark {
		// Two marks' copies queued: those of the one before have run by
		// now, and their sources may go.
		cp.settleLocked()
	}
	n := int(C.ggml_nbytes(x.t))
	sp := cp.alloc(n)
	if sp == nil {
		return nil
	}
	C.ggml_backend_event_record(cp.ev, b.be)
	C.ggml_backend_event_wait(cp.be, cp.ev)
	C.ggml_backend_tensor_get_async(cp.be, x.t, sp.ptr, 0, C.size_t(n))
	memMu.Lock()
	x.copying++
	memMu.Unlock()
	cp.reading = append(cp.reading, x)
	cp.pending = true
	return sp
}

// settle waits for the queued copies, then lets their sources go: a
// source freed meanwhile is freed now.
func (cp *copier) settle() {
	if cp == nil {
		return
	}
	cp.mu.Lock()
	defer cp.mu.Unlock()
	cp.settleLocked()
}

// settleLocked is settle with cp.mu held.
func (cp *copier) settleLocked() {
	if !cp.pending {
		return
	}
	C.ggml_backend_synchronize(cp.be)
	cp.pending = false
	for _, x := range cp.reading {
		memMu.Lock()
		x.copying--
		later := x.copying == 0 && x.freeLater
		if later {
			x.freeLater = false
		}
		memMu.Unlock()
		if later {
			x.free()
		}
	}
	cp.reading = cp.reading[:0]
}

// alloc takes n bytes from the first slab with room, after giving back
// the spans released since (once the copies into them have run).
func (cp *copier) alloc(n int) *pinnedSpan {
	if n <= 0 || n > pinnedSlabSize {
		return nil
	}
	cp.relMu.Lock()
	rel := cp.released
	cp.released = nil
	cp.relMu.Unlock()
	if len(rel) > 0 {
		cp.settleLocked()
		for _, sp := range rel {
			sp.slab.give(sp.off, sp.n16)
		}
	}
	n16 := (n + 15) &^ 15
	for _, s := range cp.slabs {
		if off, ok := s.take(n16); ok {
			return &pinnedSpan{slab: s, off: off, n16: n16, n: n, ptr: unsafe.Add(s.base, off), cp: cp}
		}
	}
	return nil
}

func (s *pinnedSlab) take(n int) (int, bool) {
	for i, r := range s.free {
		if r.n >= n {
			off := r.off
			if r.n == n {
				s.free = append(s.free[:i], s.free[i+1:]...)
			} else {
				s.free[i] = pinnedRange{r.off + n, r.n - n}
			}
			return off, true
		}
	}
	return 0, false
}

func (s *pinnedSlab) give(off, n int) {
	i := sort.Search(len(s.free), func(i int) bool { return s.free[i].off > off })
	s.free = append(s.free, pinnedRange{})
	copy(s.free[i+1:], s.free[i:])
	s.free[i] = pinnedRange{off, n}
	// merge with the neighbours
	if i+1 < len(s.free) && s.free[i].off+s.free[i].n == s.free[i+1].off {
		s.free[i].n += s.free[i+1].n
		s.free = append(s.free[:i+1], s.free[i+2:]...)
	}
	if i > 0 && s.free[i-1].off+s.free[i-1].n == s.free[i].off {
		s.free[i-1].n += s.free[i].n
		s.free = append(s.free[:i], s.free[i+1:]...)
	}
}

// release gives the span back, from a finalizer: queued, and returned to
// its slab at the next alloc on the engine's thread.
func (sp *pinnedSpan) release() {
	sp.cp.relMu.Lock()
	sp.cp.released = append(sp.cp.released, sp)
	sp.cp.relMu.Unlock()
}
