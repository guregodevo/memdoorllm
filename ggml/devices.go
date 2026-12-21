//go:build ggml

package ggml

/*
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_NOLOAD on glibc
#endif
#include <dlfcn.h>
#include <stdlib.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

// memdoorllm_gpu_init is the i-th GPU the loaded libraries know, started;
// NULL past the last.
static ggml_backend_t memdoorllm_gpu_init(int i) {
	for (size_t k = 0; k < ggml_backend_dev_count(); k++) {
		ggml_backend_dev_t dev = ggml_backend_dev_get(k);
		if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
		if (i-- == 0) return ggml_backend_dev_init(dev, NULL);
	}
	return NULL;
}

// memdoorllm_buft_of is the buffer type t's values lie in, NULL for a node
// that has none yet.
static ggml_backend_buffer_type_t memdoorllm_buft_of(struct ggml_tensor * t) {
	ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
	return buf ? ggml_backend_buffer_get_type(buf) : NULL;
}

// memdoorllm_portable is size bytes of host memory pinned for every GPU
// (cudaHostRegister with cudaHostRegisterPortable, from the CUDA runtime
// ggml-cuda loaded), NULL without it. ggml's host buffers (cudaMallocHost)
// are pinned for the device current when they were made: a copy between
// another device and them is staged by the driver through the first.
static int (*memdoorllm_host_register)(void *, size_t, unsigned int) = NULL;
static int (*memdoorllm_host_unregister)(void *) = NULL;
static void * memdoorllm_portable(size_t size) {
	static int looked = 0;
	if (!looked) {
		looked = 1;
		const char *names[] = {"libcudart.so.12", "libcudart.so.13", "libcudart.so", NULL};
		for (int i = 0; names[i] != NULL && memdoorllm_host_register == NULL; i++) {
			void *h = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
			if (h == NULL) continue;
			memdoorllm_host_register = (int (*)(void *, size_t, unsigned int)) dlsym(h, "cudaHostRegister");
			memdoorllm_host_unregister = (int (*)(void *)) dlsym(h, "cudaHostUnregister");
		}
	}
	if (memdoorllm_host_register == NULL || memdoorllm_host_unregister == NULL) return NULL;
	void *p = NULL;
	if (posix_memalign(&p, 4096, size) != 0) return NULL;
	if (memdoorllm_host_register(p, size, 1) != 0) { // cudaHostRegisterPortable
		free(p);
		return NULL;
	}
	return p;
}
static void memdoorllm_portable_free(void *p) {
	if (p == NULL) return;
	memdoorllm_host_unregister(p);
	free(p);
}

*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// One model across the GPUs of one machine, split by layers (#448). The
// backend holds several devices and records on one at a time, the current
// one: a new leaf (a weight, a cache, a constant) is made there, and a
// flush computes there. The model names the device of each layer when it
// loads it and when it runs it (PlaceOn); an op whose weights or caches lie
// on another device moves the recording there first, and a result it reads
// from the device before is copied across once (placeLocked). With one
// device none of this runs.

// device is one of the backend's devices and the small constants made on it.
type device struct {
	be        C.ggml_backend_t
	buft      C.ggml_backend_buffer_type_t
	name      string
	positions map[[2]int]*tensor
	masks     map[[4]int]*tensor
	seqIDs    map[int]*tensor
	spreads   map[int]*tensor
}

// deviceCount is how many devices New starts: MEMDOORLLM_GGML_DEVICES, 1
// when not set.
func deviceCount() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_DEVICES")); err == nil && n > 1 {
		return n
	}
	return 1
}

// addDevices starts the devices past the first, as many as n asks and the
// machine has: GPUs beside a GPU, CPU backends beside the CPU (a test's).
func (b *Backend) addDevices(n int) {
	b.devs = []device{{be: b.be, buft: b.buft, name: b.name, positions: b.positions, masks: b.masks, seqIDs: b.seqIDs}}
	for i := 1; i < n; i++ {
		var be C.ggml_backend_t
		if b.cpu {
			be = C.ggml_backend_cpu_init()
			C.ggml_backend_cpu_set_n_threads(be, C.int(b.threads))
		} else {
			be = C.memdoorllm_gpu_init(C.int(i))
		}
		if be == nil {
			fmt.Fprintf(os.Stderr, "ggml: %d devices asked, %d found\n", n, i)
			break
		}
		b.devs = append(b.devs, device{be: be, buft: C.ggml_backend_get_default_buffer_type(be), name: C.GoString(C.ggml_backend_name(be)),
			positions: map[[2]int]*tensor{}, masks: map[[4]int]*tensor{}, seqIDs: map[int]*tensor{}})
	}
	if len(b.devs) == 1 {
		b.devs = nil
	}
}

// Devices is how many devices the backend holds (engine.DevicePlacer).
func (b *Backend) Devices() int { return max(1, len(b.devs)) }

// PlaceOn makes device d the current one (engine.DevicePlacer): what was
// recorded on the device before is computed there first.
func (b *Backend) PlaceOn(d int) {
	if len(b.devs) < 2 || d < 0 || d >= len(b.devs) {
		return
	}
	b.mu.Lock()
	if d != b.cur {
		b.switchLocked(d)
	}
	b.mu.Unlock()
}

// PlaceWith makes the device holding t the current one
// (engine.DeviceFollower).
func (b *Backend) PlaceWith(t engine.Tensor) {
	if len(b.devs) < 2 {
		return
	}
	b.mu.Lock()
	d := b.devOf(as(t))
	b.mu.Unlock()
	b.PlaceOn(d)
}

// use swaps the current device, with nothing recorded. Called with b.mu held.
func (b *Backend) use(d int) {
	c := &b.devs[b.cur]
	c.positions, c.masks, c.seqIDs, c.spreads = b.positions, b.masks, b.seqIDs, b.spreads
	b.cur = d
	n := &b.devs[d]
	b.be, b.buft, b.name = n.be, n.buft, n.name
	b.positions, b.masks, b.seqIDs, b.spreads = n.positions, n.masks, n.seqIDs, n.spreads
}

// devOf is the device x's values lie on: -1 for a node not computed yet,
// and on the CPU, where every device reads every buffer.
func (b *Backend) devOf(x *tensor) int {
	if b.cpu || x == nil {
		return -1
	}
	t := x.t
	if t == nil && x.grp != nil {
		t = x.grp.base
	}
	if t == nil {
		return -1
	}
	if bt := C.memdoorllm_buft_of(t); bt != nil {
		for i := range b.devs {
			if b.devs[i].buft == bt {
				return i
			}
		}
	}
	return -1
}

// onDeviceOf runs f with x's device as the current one, for work on a
// tensor that is there already (a copy to a buffer of its own). Nothing is
// recorded by f. Called with b.mu held.
func (b *Backend) onDeviceOf(x *tensor, f func()) {
	if d := b.devOf(x); len(b.devs) > 1 && d >= 0 && d != b.cur {
		old := b.cur
		b.use(d)
		defer b.use(old)
	}
	f()
}

// crossing is an input read from another device: its node is the copy's
// while the op is recorded.
type crossing struct {
	in   *tensor
	t    *C.struct_ggml_tensor
	view *C.struct_ggml_tensor
	cp   *tensor
	// fresh: the copy was made for this op, and is not tracked yet.
	fresh bool
}

// placeLocked puts the recording on the device an op of these inputs runs
// on and brings there what it reads from another: the device of its
// pinned inputs (weights, caches; the last when they differ), else the
// current one. It returns the inputs it replaced, for restore. Called with
// b.mu held.
func (b *Backend) placeLocked(inputs []*tensor) []crossing {
	target := -1
	for _, in := range inputs {
		if in != nil && in.pin && !in.input { // a step's input is read by every device
			target = max(target, b.devOf(in))
		}
	}
	if target < 0 || target != b.cur && b.replicable(inputs) {
		target = b.cur
	}
	if target != b.cur {
		b.switchLocked(target)
	}
	var moved []crossing
	for _, in := range inputs {
		d := b.devOf(in)
		if d < 0 || d == target || in.t == nil {
			continue
		}
		seen := false
		for _, m := range moved {
			seen = seen || m.in == in
		}
		if seen {
			continue
		}
		had := b.crossed
		cp := b.acrossLocked(in, target)
		moved = append(moved, crossing{in: in, t: in.t, view: in.view, cp: cp, fresh: b.crossed > had})
		in.t, in.view = cp.t, nil
	}
	return moved
}

// restore gives the inputs their own nodes back.
func restore(moved []crossing) {
	for _, m := range moved {
		m.in.t, m.in.view = m.t, m.view
	}
}

// acrossLocked is x's values on device d, the current one: a copy, kept on
// x while x is a result (nothing writes one again). Called with b.mu held.
func (b *Backend) acrossLocked(x *tensor, d int) *tensor {
	st := isWeight(x) && x.loaded && x.t.view_src == nil
	if rs := b.rec0; rs != nil && rs.ok && !st {
		return b.sendLocked(rs, x, d)
	}
	if x.across != nil && x.acrossDev == d && x.across.t != nil {
		return x.across
	}
	if x.t.view_src != nil || !bool(C.ggml_is_contiguous(x.t)) {
		panic(fmt.Sprintf("ggml: a view of %v read from device %d on device %d", x.shape, b.devOf(x), d))
	}
	ctx := newCtx(ctxMem)
	t := C.ggml_dup_tensor(ctx, x.t)
	buf := b.allocCtx(ctx)
	if buf == nil {
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on device %d for a result of %v from another", d, x.shape))
	}
	b.noteBuf(buf, heldLeaves)
	settle()
	C.ggml_backend_synchronize(b.devs[b.devOf(x)].be)
	C.ggml_backend_tensor_copy(x.t, t)
	// A weight's copy stays as the weight does (pinned): no sweep takes it.
	cp := &tensor{t: t, ctx: ctx, buf: buf, shape: append([]int(nil), x.shape...), dt: x.dt, pin: st}
	b.crossed++
	if x.pin && !st {
		// A cache read on two devices: copied at every read.
		if !b.warnedPinned {
			b.warnedPinned = true
			fmt.Fprintf(os.Stderr, "ggml: a pinned tensor of %v on device %d is read on device %d: copied at each read\n", x.shape, b.devOf(x), d)
		}
		return cp
	}
	x.across, x.acrossDev = cp, d
	return cp
}

// Crossed is how many results were copied from one device to another.
func (b *Backend) Crossed() int { return b.crossed }

// toDeviceLocked makes device d the current one, what was recorded on the
// device before computed there first; d < 0 changes nothing. A write into
// a cache or a pool runs on the device that holds it. Called with b.mu held.
func (b *Backend) toDeviceLocked(d int) {
	if len(b.devs) < 2 || d < 0 || d == b.cur {
		return
	}
	b.switchLocked(d)
}

// toDeviceOf is toDeviceLocked for the device x lies on.
func (b *Backend) toDeviceOf(x *tensor) { b.toDeviceLocked(b.devOf(x)) }

// firstDevice is the device of the first tensor of ts that lies on one, -1
// for none.
func (b *Backend) firstDevice(ts []engine.Tensor) int {
	for _, t := range ts {
		if t != nil {
			if d := b.devOf(as(t)); d >= 0 {
				return d
			}
		}
	}
	return -1
}

// sourceOn is x on device d, for a write there that reads it: a cache row
// on another device copied across (acrossLocked) when it can be. Called
// with b.mu held.
func (b *Backend) sourceOn(x *tensor, d int) *tensor {
	if len(b.devs) < 2 || d < 0 {
		return x
	}
	if s := b.devOf(x); s >= 0 && s != d && x.t != nil && x.t.view_src == nil && bool(C.ggml_is_contiguous(x.t)) {
		return b.acrossLocked(x, d)
	}
	return x
}

// A step recorded over several devices is a graph a device, run one after
// the other (#448). A switch to another device while a step is recorded
// seals what was recorded on the one before as a segment: its graph, laid
// out on its device, its results that the model still holds made leaves
// over its memory, the way a flush makes them. A result one device reads
// from another is a copy (a send) run before the segment that reads it, at
// each run: the step's inputs, written before a run, are sent as well.

// segment is a recorded step's graph on one device, the sends it waits for
// run before it.
type segment struct {
	be    C.ggml_backend_t
	g     *C.struct_ggml_cgraph
	grp   *batch // its context and layout, held by the step and by each result kept
	sends []send
	held  []*tensor // what its cache writes read
}

// send copies a tensor computed or written on one device into a tensor
// on another.
type send struct {
	src, dst *C.struct_ggml_tensor
	st       *sendStage // its pinned bytes and event when queued (stagedSends)
}

// acrossKey is a tensor read on another device while a step is recorded.
type acrossKey struct {
	t *C.struct_ggml_tensor
	d int
}

func runSends(ss []send) {
	for _, s := range ss {
		C.ggml_backend_tensor_copy(s.src, s.dst)
	}
}

// splitAsync queues a recorded step's parts over several devices without
// waiting between them (runParts): each part's graph on its device's
// stream, each copy between devices on its source's stream with the
// destination's stream waiting for it, and a device's carry copies beside
// the parts after its own. Waited for, every part ran one after the other
// and the carry copies after the last. MEMDOORLLM_GGML_SPLIT_ASYNC=0 turns
// it off.
var splitAsync = envvar.Getenv("MEMDOORLLM_GGML_SPLIT_ASYNC") != "0"

// beOf is the backend of the device holding t, nil for a buffer no device
// names (the host's).
func (b *Backend) beOf(t *C.struct_ggml_tensor) C.ggml_backend_t {
	if bt := C.memdoorllm_buft_of(t); bt != nil {
		for i := range b.devs {
			if b.devs[i].buft == bt {
				return b.devs[i].be
			}
		}
	}
	return nil
}

// portable is n bytes of host memory pinned for every device, nil where
// the CUDA runtime is not loaded; portableFree gives it back.
func portable(n int) unsafe.Pointer { return C.memdoorllm_portable(C.size_t(n)) }

func portableFree(p unsafe.Pointer) { C.memdoorllm_portable_free(p) }

// foreignReads describes the nodes of g, run on be, that read a tensor in
// another device's memory (TIMING): such a read is a peer copy the driver
// runs behind the other device's queue. "" for none.
func (b *Backend) foreignReads(g *C.struct_ggml_cgraph, be C.ggml_backend_t) string {
	var out []string
	n := 0
	for i := 0; i < int(C.ggml_graph_n_nodes(g)); i++ {
		node := C.ggml_graph_node(g, C.int(i))
		for j := 0; j < C.GGML_MAX_SRC; j++ {
			src := node.src[j]
			if src == nil {
				continue
			}
			if o := b.beOf(src); o != nil && o != be {
				if n++; len(out) < 6 {
					out = append(out, fmt.Sprintf("node %d %s reads %s %v", i, C.GoString(C.ggml_op_desc(node)), C.GoString(&src.name[0]), [4]int64{int64(src.ne[0]), int64(src.ne[1]), int64(src.ne[2]), int64(src.ne[3])}))
				}
			}
		}
	}
	if n == 0 {
		return ""
	}
	return fmt.Sprintf("%d reads: %s", n, strings.Join(out, "; "))
}

// stagedSends queues ss through pinned host memory: each source read on
// its device's stream behind the part that computed it, an event there,
// and the destination written on its own stream once the event is
// reached. ggml's copy across devices, or a peer copy the driver stages
// itself when the cards have no peer access (GeForce cards), waits on the
// source's stream behind all that is queued there: two row groups
// (MEMDOORLLM_ROW_GROUPS) over two RTX 3090s then ran one after the other,
// the devices never busy at once (nsys, 2026-12-21). Without pinned memory
// or events, ggml's copy.
func (b *Backend) stagedSends(ss []send) {
	for i := range ss {
		s := &ss[i]
		from, to := b.beOf(s.src), b.beOf(s.dst)
		if from == nil || to == nil || from == to || !b.staged(s, from) {
			if pipeLog && sendLogs < 40 {
				sendLogs++
				fmt.Fprintf(os.Stderr, "pipe: a send of %d bytes from device %d to %d by ggml's copy (%s, %s)\n", int(C.ggml_nbytes(s.dst)), b.devOfT(s.src), b.devOfT(s.dst), C.GoString(&s.src.name[0]), C.GoString(C.ggml_op_desc(s.src)))
			}
			b.sendAsync(ss[i : i+1])
			continue
		}
		if pipeLog && sendLogs < 40 {
			sendLogs++
			fmt.Fprintf(os.Stderr, "pipe: a send of %d bytes from device %d to %d staged (%s, %s)\n", int(C.ggml_nbytes(s.dst)), b.devOfT(s.src), b.devOfT(s.dst), C.GoString(&s.src.name[0]), C.GoString(C.ggml_op_desc(s.src)))
		}
		n := C.ggml_nbytes(s.dst)
		C.ggml_backend_tensor_get_async(from, s.src, s.st.base, 0, n)
		C.ggml_backend_event_record(s.st.ev, from)
		C.ggml_backend_event_wait(to, s.st.ev)
		C.ggml_backend_tensor_set_async(to, s.dst, s.st.base, 0, n)
	}
}

// sendLogs counts the sends the pipe log described.
var sendLogs int

// devOfT is the device t's memory is on, -1 for none.
func (b *Backend) devOfT(t *C.struct_ggml_tensor) int { return b.devOf(&tensor{t: t}) }

// sendStage is a send's pinned bytes and the event its read records.
type sendStage struct {
	base unsafe.Pointer // pinned for every device (portable)
	ev   C.ggml_backend_event_t
}

// staged makes s's stage on first use: false when the device has none.
func (b *Backend) staged(s *send, from C.ggml_backend_t) bool {
	if s.st != nil {
		return s.st.base != nil
	}
	s.st = &sendStage{}
	dev := C.ggml_backend_get_device(from)
	if dev == nil || !C.ggml_are_same_shape(s.src, s.dst) || s.src._type != s.dst._type ||
		!C.ggml_is_contiguous(s.src) || !C.ggml_is_contiguous(s.dst) {
		return false
	}
	base := portable(int(C.ggml_nbytes(s.dst)))
	ev := C.ggml_backend_event_new(dev)
	if base == nil || ev == nil {
		portableFree(base)
		if ev != nil {
			C.ggml_backend_event_free(ev)
		}
		return false
	}
	s.st.base, s.st.ev = base, ev
	return true
}

// freeStages frees the stages of ss, their copies done.
func freeStages(ss []send) {
	for i := range ss {
		if st := ss[i].st; st != nil {
			if st.ev != nil {
				C.ggml_backend_event_synchronize(st.ev)
				C.ggml_backend_event_free(st.ev)
			}
			portableFree(st.base)
			ss[i].st = nil
		}
	}
}

// sendAsync queues the copies of ss (splitAsync).
func (b *Backend) sendAsync(ss []send) {
	for _, s := range ss {
		from, to := b.beOf(s.src), b.beOf(s.dst)
		if from == nil || to == nil {
			C.ggml_backend_tensor_copy(s.src, s.dst)
			continue
		}
		C.ggml_backend_tensor_copy_async(from, to, s.src, s.dst)
	}
}

// runParts runs a recorded step's graphs over several devices: segs, then
// sends and the last graph g on be, then the carry graphs post; queued
// (splitAsync) and waited for at the end, or each waited for in turn.
func (b *Backend) runParts(segs []segment, sends []send, be C.ggml_backend_t, g *C.struct_ggml_cgraph, post []segment) bool {
	if !splitAsync || len(b.devs) < 2 {
		for _, sg := range segs {
			runSends(sg.sends)
			if C.ggml_backend_graph_compute(sg.be, sg.g) != C.GGML_STATUS_SUCCESS {
				return false
			}
		}
		runSends(sends)
		if C.ggml_backend_graph_compute(be, g) != C.GGML_STATUS_SUCCESS {
			return false
		}
		for _, sg := range post {
			if C.ggml_backend_graph_compute(sg.be, sg.g) != C.GGML_STATUS_SUCCESS {
				return false
			}
		}
		return true
	}
	ok := b.launchParts(segs, sends, be, g, post)
	for i := range b.devs {
		C.ggml_backend_synchronize(b.devs[i].be)
	}
	return ok
}

// launchParts queues runParts' graphs and copies on the devices' streams
// and returns without waiting for them.
func (b *Backend) launchParts(segs []segment, sends []send, be C.ggml_backend_t, g *C.struct_ggml_cgraph, post []segment) bool {
	ok := true
	for _, sg := range segs {
		b.stagedSends(sg.sends)
		ok = ok && C.ggml_backend_graph_compute_async(sg.be, sg.g) == C.GGML_STATUS_SUCCESS
	}
	b.stagedSends(sends)
	ok = ok && C.ggml_backend_graph_compute_async(be, g) == C.GGML_STATUS_SUCCESS
	for _, sg := range post {
		ok = ok && C.ggml_backend_graph_compute_async(sg.be, sg.g) == C.GGML_STATUS_SUCCESS
	}
	return ok
}

// switchLocked makes device d the current one: what was recorded on the
// device before is sealed as a segment while a step is recorded, computed
// there otherwise. Called with b.mu held; a panic (no room) unlocks it, as
// flushHeld does.
func (b *Backend) switchLocked(d int) {
	if rs := b.rec0; rs != nil && rs.ok {
		defer func() {
			if r := recover(); r != nil {
				b.mu.Unlock()
				panic(r)
			}
		}()
		b.sealLocked(rs)
	} else {
		b.flushHeld()
	}
	b.use(d)
}

// sealLocked ends the current device's segment of the step being
// recorded. Called with b.mu held.
func (b *Backend) sealLocked(rs *recording) {
	if b.rec == nil || (len(b.pending) == 0 && len(b.extra) == 0) {
		return // nothing here: the sends wait for the next segment
	}
	ctx, pending, extra, extraDeps, nodes := b.rec, b.pending, b.extra, b.extraDeps, b.recCap
	b.rec, b.pending, b.extra, b.extraDeps = nil, nil, nil, nil
	rs.grps = append(rs.grps, b.takeGrps()...)
	runtime.GC() // what the model dropped is not an output (EndStep)
	var live []*tensor
	for _, p := range pending {
		t := p.strong
		if t == nil {
			t = p.wp.Value()
		}
		if t != nil {
			live = append(live, t)
		}
	}
	g := C.ggml_new_graph_custom(ctx, C.size_t(nodes), false)
	for _, e := range extra {
		C.ggml_build_forward_expand(g, e)
	}
	for _, t := range live {
		keep(t.t)
		C.ggml_build_forward_expand(g, t.t)
	}
	noteGraph(g)
	galloc := C.ggml_gallocr_new(b.buft)
	if !C.ggml_gallocr_alloc_graph(galloc, g) {
		C.ggml_gallocr_free(galloc)
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on device %d for a recorded step's segment", b.cur))
	}
	b.noteGalloc(galloc, heldSteps)
	// The leaves over the results, in a context the segment's memory
	// holds: a later graph or send reads them whether or not the model
	// still holds the result.
	actx := newCtx(C.size_t(C.ggml_tensor_overhead())*C.size_t(len(live)+1) + 1024)
	grp := &batch{ctx: ctx, galloc: galloc, leaves: actx, refs: len(live) + 1}
	for _, t := range live {
		// A leaf over the result's memory: what reads it later is not part
		// of this segment's graph.
		a := C.ggml_dup_tensor(actx, t.t)
		a.nb = t.t.nb
		a.data, a.buffer = t.t.data, t.t.buffer
		if t.t.view_src != nil {
			a.buffer = t.t.view_src.buffer
		}
		t.t, t.view, t.grp = a, nil, grp
	}
	rs.segs = append(rs.segs, segment{be: b.be, g: g, grp: grp, sends: rs.sends, held: extraDeps})
	rs.sends = nil
}

// runSealed computes the segments of a step whose recording was given up,
// once, and the sends of the part not sealed: the step is computed as it
// comes from there.
func (b *Backend) runSealed(rs *recording) {
	if rs == nil || rs.ran {
		return
	}
	rs.ran = true
	settle()
	for _, sg := range rs.segs {
		runSends(sg.sends)
		if st := C.ggml_backend_graph_compute(sg.be, sg.g); st != C.GGML_STATUS_SUCCESS {
			panic("ggml: a recorded step's segment failed")
		}
	}
	runSends(rs.sends)
	rs.sends = nil
}

// inputOn is a step's input like x, made on the device x lies on: a carry
// is read and written by its layer's device.
func (b *Backend) inputOn(x *tensor) *tensor {
	d := b.devOf(x)
	if len(b.devs) < 2 || d < 0 || d == b.cur {
		return b.replayInput(x.dt, x.shape...)
	}
	b.mu.Lock()
	old := b.cur
	b.use(d)
	b.mu.Unlock()
	t := b.replayInput(x.dt, x.shape...)
	b.mu.Lock()
	b.use(old)
	b.mu.Unlock()
	return t
}

// freeSegments lets the segments go: their memory stays while a result of
// theirs is held.
func (rs *recording) freeSegments() {
	memMu.Lock()
	for _, sg := range rs.segs {
		sg.grp.release()
	}
	for _, sg := range rs.post {
		sg.grp.release()
	}
	memMu.Unlock()
	rs.segs, rs.post = nil, nil
	releaseGrps(rs.grps)
	rs.grps = nil
	for _, cp := range rs.crossed {
		cp.pin, cp.input = false, false
		cp.free()
	}
	rs.crossed, rs.across = nil, nil
}

// sendLocked is x on device d for the step being recorded: a tensor there
// that a send fills before each run of the segment that reads it, or that
// is filled once for a weight. A view of a leaf (an input's prefix, a
// cache's) is the same view of the leaf sent whole. Called with b.mu held.
func (b *Backend) sendLocked(rs *recording, x *tensor, d int) *tensor {
	k := acrossKey{x.t, d}
	if cp := rs.across[k]; cp != nil {
		return cp
	}
	if rs.across == nil {
		rs.across = map[acrossKey]*tensor{}
	}
	static := x.pin && !x.input && (x.grp == nil || x.grp.base == nil)
	ctx := newCtx(ctxMem)
	var t *C.struct_ggml_tensor
	if src := x.t.view_src; src != nil {
		if src.op != C.GGML_OP_NONE {
			panic(fmt.Sprintf("ggml: a view of a result of %v read from device %d on device %d", x.shape, b.devOf(x), d))
		}
		base := b.sendLeaf(rs, src, d, static)
		t = C.ggml_dup_tensor(ctx, x.t)
		t.nb = x.t.nb
		t.data = unsafe.Add(base.data, uintptr(x.t.view_offs))
		t.buffer = base.buffer
	} else {
		t = b.sendLeaf(rs, x.t, d, static)
	}
	cp := &tensor{t: t, ctx: ctx, shape: append([]int(nil), x.shape...), dt: x.dt, pin: true, input: true}
	rs.across[k] = cp
	rs.crossed = append(rs.crossed, cp)
	return cp
}

// sendLeaf is the leaf src on device d for the step being recorded: copied
// once when static (a weight), else at each run. Called with b.mu held.
func (b *Backend) sendLeaf(rs *recording, src *C.struct_ggml_tensor, d int, static bool) *C.struct_ggml_tensor {
	k := acrossKey{src, d}
	if cp := rs.across[k]; cp != nil {
		return cp.t
	}
	ctx := newCtx(ctxMem)
	t := C.ggml_dup_tensor(ctx, src)
	t.nb = src.nb
	buf := b.allocCtx(ctx)
	if buf == nil {
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on device %d for a tensor read from another", d))
	}
	b.noteBuf(buf, heldLeaves)
	from := b.devOf(&tensor{t: src})
	if static {
		settle()
		if from >= 0 {
			C.ggml_backend_synchronize(b.devs[from].be)
		}
		C.ggml_backend_tensor_copy(src, t)
		if !b.warnedPinned {
			b.warnedPinned = true
			fmt.Fprintf(os.Stderr, "ggml: a weight on device %d is read on device %d: a copy for the recorded step\n", from, d)
		}
	} else {
		rs.sends = append(rs.sends, send{src: src, dst: t})
	}
	cp := &tensor{t: t, ctx: ctx, buf: buf, pin: true, input: true}
	rs.across[k] = cp
	rs.crossed = append(rs.crossed, cp)
	b.crossed++
	return t
}

// here is a step's input t on the current device, while a step is recorded
// over several: itself, or a copy that a send fills at each run, for the
// graph builders that read an input as it is (a RoPE's positions, a cache
// write's row). Called with b.mu held or not: it takes nothing.
func (b *Backend) here(t *tensor) *tensor {
	rs := b.rec0
	if len(b.devs) < 2 || rs == nil || !rs.ok || t == nil {
		return t
	}
	if d := b.devOf(t); d < 0 || d == b.cur {
		return t
	}
	return b.sendLocked(rs, t, b.cur)
}

// postGraph copies each pair's result into its carry, both on device d: a
// graph run there after the step's last one, cast and laid out as a copy
// node does.
func (b *Backend) postGraph(d int, pairs [][2]*tensor) segment {
	n := 4*len(pairs) + 8
	ctx := newCtx(C.size_t(C.ggml_tensor_overhead())*C.size_t(n) + C.ggml_graph_overhead_custom(C.size_t(n), false))
	g := C.ggml_new_graph_custom(ctx, C.size_t(n), false)
	for _, p := range pairs {
		src := p[0].t
		if p[0].dt != p[1].dt {
			src = C.ggml_cast(ctx, src, ggmlType(p[1].dt))
		}
		C.ggml_build_forward_expand(g, C.ggml_cpy(ctx, src, p[1].t))
	}
	galloc := C.ggml_gallocr_new(b.devs[d].buft)
	if !C.ggml_gallocr_alloc_graph(galloc, g) {
		C.ggml_gallocr_free(galloc)
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on device %d for a recorded step's carries", d))
	}
	b.noteGalloc(galloc, heldSteps)
	return segment{be: b.devs[d].be, g: g, grp: &batch{ctx: ctx, galloc: galloc, refs: 1}}
}

// replicaMax is the most bytes of weights an op reads from other devices
// that are copied to the current one, once, rather than the op moved there:
// a weight every layer reads (Qwen4's hyper-connection mixer) moved each
// layer on the second device back to the first, 2 parts a layer.
const replicaMax = 64 << 20

// replicable reports whether the op of these inputs can stay on the
// current device: every pinned input elsewhere not a cache and under
// replicaMax together. A weight of the load is then copied here once
// (acrossLocked keeps the copy); anything else (a state the model pins) is
// sent at each run of a recorded step. Outside one, an op that reads a
// state the model pins on another device moves there: its result is kept
// (a row taken back from a stack, a stack made of rows) and stays beside
// the layer it belongs to. Made on the device that happened to be current,
// the states of a split Qwen4-35B drifted to the other GPU as rows joined
// and left: up to 32 rows copied across at each step, at 40 (past
// replicaMax) their layers' ops moved there and the step failed.
func (b *Backend) replicable(inputs []*tensor) bool {
	var bytes C.size_t
	recording := b.rec0 != nil && b.rec0.ok
	for _, in := range inputs {
		if in == nil || !in.pin || in.input {
			continue
		}
		d := b.devOf(in)
		if d < 0 || d == b.cur {
			continue
		}
		if !recording && !in.loaded {
			return false
		}
		if in.t == nil || in.t.view_src != nil || in.grp != nil && in.grp.base != nil {
			if timing && b.rec0 != nil {
				fmt.Fprintf(os.Stderr, "ggml: an op moves to device %d for %v %v (a cache or a view)\n", d, in.shape, in.dt)
			}

			return false
		}
		if in.across == nil || in.acrossDev != b.cur {
			bytes += C.ggml_nbytes(in.t)
		}
		if timing && b.rec0 != nil && !in.loaded {
			fmt.Fprintf(os.Stderr, "ggml: device %d reads %v %v on device %d, pinned at %s\n", b.cur, in.shape, in.dt, d, in.where)
		}
	}
	return bytes <= replicaMax
}

// ofLoaded reports whether an op of these inputs reads weights of the load
// alone, or what was made of them.
func ofLoaded(inputs []*tensor) bool {
	n := 0
	for _, in := range inputs {
		if in == nil {
			continue
		}
		if !in.loaded && !in.ofLoaded {
			return false
		}
		n++
	}
	return n > 0
}

// pinSite is where the model pinned a tensor (MEMDOORLLM_GGML_TIMING over
// several devices): the first callers outside the backend.
func pinSite() string {
	pc := make([]uintptr, 12)
	n := runtime.Callers(3, pc)
	fs := runtime.CallersFrames(pc[:n])
	var out []string
	for {
		f, more := fs.Next()
		if !strings.Contains(f.File, "/ggml/") {
			out = append(out, fmt.Sprintf("%s:%d", f.File[strings.LastIndex(f.File, "/")+1:], f.Line))
		}
		if !more || len(out) == 4 {
			break
		}
	}
	return strings.Join(out, " < ")
}
