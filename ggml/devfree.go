//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>

typedef int (*memdoorllm_mem_info_fn)(size_t *, size_t *);

typedef int (*memdoorllm_set_dev_fn)(int);
static memdoorllm_set_dev_fn memdoorllm_set_dev = NULL;

// memdoorllm_cuda_mem_info is the CUDA runtime's cudaMemGetInfo in the copy
// ggml's CUDA backend loaded, when none of the host's CUDA devices is
// integrated (no unified memory, whose free memory ggml reads from the
// host's); NULL otherwise.
static memdoorllm_mem_info_fn memdoorllm_cuda_mem_info(void) {
	if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != NULL) return NULL;
	void *h = dlopen("libcudart.so.12", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) h = dlopen("libcudart.so.13", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) h = dlopen("libcudart.so", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) return NULL;
	int (*count)(int *) = (int (*)(int *)) dlsym(h, "cudaGetDeviceCount");
	int (*attr)(int *, int, int) = (int (*)(int *, int, int)) dlsym(h, "cudaDeviceGetAttribute");
	memdoorllm_mem_info_fn info = (memdoorllm_mem_info_fn) dlsym(h, "cudaMemGetInfo");
	if (count == NULL || attr == NULL || info == NULL) return NULL;
	int n = 0;
	if (count(&n) != 0 || n < 1) return NULL;
	for (int i = 0; i < n; i++) {
		int integrated = 1;
		if (attr(&integrated, 18, i) != 0 || integrated != 0) return NULL; // cudaDevAttrIntegrated
	}
	memdoorllm_set_dev = (memdoorllm_set_dev_fn) dlsym(h, "cudaSetDevice");
	return info;
}

// memdoorllm_cuda_free is the free memory of CUDA device dev, of the
// thread's device when dev is negative; -1 when it cannot be read. ggml-cuda
// sets its device before every call of its own, so the thread's device is
// free to change here.
static int64_t memdoorllm_cuda_free(memdoorllm_mem_info_fn f, int dev) {
	if (dev >= 0 && (memdoorllm_set_dev == NULL || memdoorllm_set_dev(dev) != 0)) return -1;
	size_t free = 0, total = 0;
	if (f(&free, &total) != 0) return -1;
	return (int64_t) free;
}
*/
import "C"

import (
	"sync"

	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/engine"
)

// fastFree, off with MEMDOORLLM_GGML_FAST_FREE=0: the device's free memory is
// read with cudaMemGetInfo alone. ggml's device query also calls
// cudaGetDeviceProperties each time, to check for unified memory: 0.78 ms a
// call on an RTX 5090, asked about three times a prompt (finding 212). It
// is the same number, so every model reads it so. It was on for Inkling 2
// and one device alone until DeepSeek V4.1 Flash on two cards: 90 calls in
// 3 s of four replies, 86 ms with neither card at work (finding 492).
func fastFree() bool { return envvar.Getenv("MEMDOORLLM_GGML_FAST_FREE") != "0" }

var cudaMemInfo = sync.OnceValue(func() C.memdoorllm_mem_info_fn { return C.memdoorllm_cuda_mem_info() })

// cudaFree is the current device's free memory read with cudaMemGetInfo,
// false when fastFree is off or a CUDA device of the host is integrated.
func (b *Backend) cudaFree() (int64, bool) {
	if !fastFree() {
		return 0, false
	}
	return b.cudaFreeOn(b.cur)
}

// cudaFreeOn is the free memory of the backend's device d read with
// cudaMemGetInfo, false when it cannot be: the backend's devices are the
// CUDA devices 0, 1, ... in order (memdoorllm_gpu_init).
func (b *Backend) cudaFreeOn(d int) (int64, bool) {
	if b.cpu {
		return 0, false
	}
	f := cudaMemInfo()
	if f == nil {
		return 0, false
	}
	dev := C.int(-1)
	if len(b.devs) > 1 {
		dev = C.int(d)
	}
	free := int64(C.memdoorllm_cuda_free(f, dev))
	return free, free >= 0
}

// quickFree is the device's free memory by cudaMemGetInfo alone wherever
// cudaFree could read it, whatever MEMDOORLLM_GGML_FAST_FREE says: for a check
// made at every flush (askRoom), where ggml's read, 0.78 ms, cost a burst of
// 8 and 40 short prompts at 20 streams of the 27B 0.4% (finding 384).
func (b *Backend) quickFree() int64 {
	if !b.cpu {
		if free, ok := b.cudaFreeOn(b.cur); ok {
			return free
		}
	}
	return b.devFree() - lateBytes()
}

// LaidOut is engine.LayoutMeter: what a graph asked of the device, with the
// batches laid out beside it.
func (b *Backend) LaidOut(more bool) int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := b.laidOut
	b.laidOut, b.metering = 0, more
	return n
}

var _ engine.LayoutMeter = (*Backend)(nil)

// Reclaim gives the device back what nothing holds and returns its free
// bytes (engine.Reclaimer).
func (b *Backend) Reclaim() int64 {
	if b.cpu {
		return -1
	}
	b.mu.Lock()
	b.flushLocked()
	b.reclaimRound()
	b.mu.Unlock()
	return b.DeviceFree()
}

var _ engine.Reclaimer = (*Backend)(nil)
