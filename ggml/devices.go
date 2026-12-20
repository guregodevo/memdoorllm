//go:build ggml

package ggml

/*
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
*/
import "C"

import (
	"fmt"
	"os"
	"strconv"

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
		b.flushHeld()
		b.use(d)
	}
	b.mu.Unlock()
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
		if in != nil && in.pin {
			target = max(target, b.devOf(in))
		}
	}
	if target < 0 {
		target = b.cur
	}
	if target != b.cur {
		b.flushHeld()
		b.use(target)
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
	cp := &tensor{t: t, ctx: ctx, buf: buf, shape: append([]int(nil), x.shape...), dt: x.dt}
	b.crossed++
	if x.pin {
		// A weight or a cache read on two devices: copied at every read.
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
	b.flushHeld()
	b.use(d)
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
