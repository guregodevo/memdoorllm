//go:build ggml

package ggml

/*
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_NOLOAD on glibc
#endif
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"

// The CUDA runtime ggml-cuda loaded, looked up once: NULL functions where
// none is loaded (the CPU or another backend).
static struct {
	int ok;
	int (*setDevice)(int);
	int (*getDevice)(int *);
	int (*mallocHost)(void **, size_t);
	int (*freeHost)(void *);
	int (*streamCreate)(void **, unsigned int);
	int (*streamWaitEvent)(void *, void *, unsigned int);
	int (*launchHostFunc)(void *, void (*)(void *), void *);
	int (*eventRecord)(void *, void *);
	int (*streamDestroy)(void *);
} md_rt;

static int md_rt_load(void) {
	static int looked = 0;
	if (looked) return md_rt.ok;
	looked = 1;
	const char *names[] = {"libcudart.so.12", "libcudart.so.13", "libcudart.so", NULL};
	for (int i = 0; names[i] != NULL; i++) {
		void *h = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		md_rt.setDevice = (int (*)(int)) dlsym(h, "cudaSetDevice");
		md_rt.getDevice = (int (*)(int *)) dlsym(h, "cudaGetDevice");
		md_rt.mallocHost = (int (*)(void **, size_t)) dlsym(h, "cudaMallocHost");
		md_rt.freeHost = (int (*)(void *)) dlsym(h, "cudaFreeHost");
		md_rt.streamCreate = (int (*)(void **, unsigned int)) dlsym(h, "cudaStreamCreateWithFlags");
		md_rt.streamWaitEvent = (int (*)(void *, void *, unsigned int)) dlsym(h, "cudaStreamWaitEvent");
		md_rt.launchHostFunc = (int (*)(void *, void (*)(void *), void *)) dlsym(h, "cudaLaunchHostFunc");
		md_rt.eventRecord = (int (*)(void *, void *)) dlsym(h, "cudaEventRecord");
		md_rt.streamDestroy = (int (*)(void *)) dlsym(h, "cudaStreamDestroy");
		md_rt.ok = md_rt.setDevice && md_rt.getDevice && md_rt.mallocHost && md_rt.freeHost &&
			md_rt.streamCreate && md_rt.streamWaitEvent && md_rt.launchHostFunc && md_rt.eventRecord &&
			md_rt.streamDestroy;
		if (md_rt.ok) break;
	}
	return md_rt.ok;
}

// md_pinned_on is size bytes of host memory pinned by CUDA device dev's
// context, NULL without the runtime.
static void *md_pinned_on(int dev, size_t size) {
	if (!md_rt_load()) return NULL;
	int cur;
	if (md_rt.getDevice(&cur) != 0) return NULL;
	void *p = NULL;
	if (md_rt.setDevice(dev) != 0 || md_rt.mallocHost(&p, size) != 0) p = NULL;
	md_rt.setDevice(cur);
	return p;
}

static void md_pinned_free(void *p) {
	if (p != NULL && md_rt.ok) md_rt.freeHost(p);
}

// md_relay copies bytes on the host between memory pinned by two devices,
// queued on a stream of its own on device dev.
struct md_relay {
	int dev;
	void *stream;
	void *dst, *src;
	size_t n;
};

// The layout of ggml's struct ggml_backend_event (ggml-backend-impl.h):
// ggml-cuda keeps its cudaEvent_t in context.
struct md_event {
	void *device;
	void *context;
};

static void md_relay_copy(void *a) {
	struct md_relay *r = (struct md_relay *) a;
	memcpy(r->dst, r->src, r->n);
}

static struct md_relay *md_relay_new(int dev) {
	if (!md_rt_load()) return NULL;
	struct md_relay *r = (struct md_relay *) calloc(1, sizeof(struct md_relay));
	if (r == NULL) return NULL;
	r->dev = dev;
	int cur;
	if (md_rt.getDevice(&cur) != 0) { free(r); return NULL; }
	int e = md_rt.setDevice(dev) != 0 || md_rt.streamCreate(&r->stream, 1) != 0; // cudaStreamNonBlocking
	md_rt.setDevice(cur);
	if (e) { free(r); return NULL; }
	return r;
}

// md_relay_free lets r go, its copies done.
static void md_relay_free(struct md_relay *r) {
	if (r == NULL) return;
	md_rt.streamDestroy(r->stream);
	free(r);
}

// md_relay_run queues on r's stream: a wait for the event wait, the copy of
// n bytes from src to dst on the host, then done recorded (an event of r's
// device). The same r takes the same bytes each time it is run.
static int md_relay_run(struct md_relay *r, ggml_backend_event_t wait, void *dst, void *src, size_t n, ggml_backend_event_t done) {
	r->dst = dst;
	r->src = src;
	r->n = n;
	int cur;
	if (md_rt.getDevice(&cur) != 0) return 0;
	int e = md_rt.setDevice(r->dev) != 0 ||
		md_rt.streamWaitEvent(r->stream, ((struct md_event *) wait)->context, 0) != 0 ||
		md_rt.launchHostFunc(r->stream, md_relay_copy, r) != 0 ||
		md_rt.eventRecord(((struct md_event *) done)->context, r->stream) != 0;
	md_rt.setDevice(cur);
	return !e;
}
*/
import "C"

import (
	"strconv"
	"strings"
	"unsafe"
)

// Without peer access (GeForce cards) a copy between a device and host
// memory another device pinned is a peer copy the driver stages: it waits
// behind all the other device's queue. Two row groups over two RTX 3090s
// ran one after the other (nsys, 2026-12-21: the 24-byte token writes to
// device 0, from memory device 1 had pinned, ran once device 1's queue
// was empty). So each device reads and writes only host memory it pinned
// itself, and bytes crossing go device to its memory, a copy on the host,
// then the other's memory to the other device: a relay.

// cudaID is device d's CUDA device number, -1 for none (not CUDA).
func (b *Backend) cudaID(d int) int {
	if d < 0 || d >= len(b.devs) {
		return -1
	}
	dev := C.ggml_backend_get_device(b.devs[d].be)
	if dev == nil {
		return -1
	}
	n, ok := strings.CutPrefix(C.GoString(C.ggml_backend_dev_name(dev)), "CUDA")
	if !ok {
		return -1
	}
	i, err := strconv.Atoi(n)
	if err != nil {
		return -1
	}
	return i
}

// pinnedOn is n bytes of host memory pinned by device d, nil for none.
func (b *Backend) pinnedOn(d, n int) unsafe.Pointer {
	id := b.cudaID(d)
	if id < 0 {
		return nil
	}
	return C.md_pinned_on(C.int(id), C.size_t(n))
}

func pinnedFree(p unsafe.Pointer) { C.md_pinned_free(p) }

// relay copies bytes from memory one device pinned to memory another
// pinned, on the host, between two events.
type relay struct {
	r    *C.struct_md_relay
	done C.ggml_backend_event_t // on the relay's device: the copy is done
}

// newRelay is a relay to device d, nil for none.
func (b *Backend) newRelay(d int) *relay {
	id := b.cudaID(d)
	if id < 0 {
		return nil
	}
	r := C.md_relay_new(C.int(id))
	if r == nil {
		return nil
	}
	done := C.ggml_backend_event_new(C.ggml_backend_get_device(b.devs[d].be))
	if done == nil {
		C.md_relay_free(r)
		return nil
	}
	return &relay{r: r, done: done}
}

// run queues the copy of n bytes from src to dst once wait is reached;
// done is recorded after it. False if the runtime refused.
func (r *relay) run(wait C.ggml_backend_event_t, dst, src unsafe.Pointer, n int) bool {
	return C.md_relay_run(r.r, wait, dst, src, C.size_t(n), r.done) != 0
}

// free gives back the relay, its copies done.
func (r *relay) free() {
	if r == nil || r.done == nil {
		return
	}
	C.ggml_backend_event_synchronize(r.done)
	C.ggml_backend_event_free(r.done)
	C.md_relay_free(r.r)
	r.done, r.r = nil, nil
}
