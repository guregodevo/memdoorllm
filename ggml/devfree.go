//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>

typedef int (*memdoorllm_mem_info_fn)(size_t *, size_t *);

// memdoorllm_cuda_mem_info is the CUDA runtime's cudaMemGetInfo in the copy
// ggml's CUDA backend loaded, when the host has one CUDA device and it is
// not integrated (no unified memory, whose free memory ggml reads from the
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
	int n = 0, integrated = 1;
	if (count(&n) != 0 || n != 1) return NULL;
	if (attr(&integrated, 18, 0) != 0 || integrated != 0) return NULL; // cudaDevAttrIntegrated
	return info;
}

static int64_t memdoorllm_cuda_free(memdoorllm_mem_info_fn f) {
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

// fastFree is MEMDOORLLM_GGML_FAST_FREE=1: the device's free memory is read
// with cudaMemGetInfo alone. ggml's device query also calls
// cudaGetDeviceProperties each time, to check for unified memory: 0.78 ms a
// call on an RTX 5090, asked about three times a prompt (finding 212).
func fastFree() bool { return envvar.Getenv("MEMDOORLLM_GGML_FAST_FREE") == "1" }

var cudaMemInfo = sync.OnceValue(func() C.memdoorllm_mem_info_fn { return C.memdoorllm_cuda_mem_info() })

// cudaFree is the device's free memory read with cudaMemGetInfo, false when
// fastFree is off or the host is not one discrete CUDA device.
func (b *Backend) cudaFree() (int64, bool) {
	if b.cpu || !fastFree() {
		return 0, false
	}
	f := cudaMemInfo()
	if f == nil {
		return 0, false
	}
	free := int64(C.memdoorllm_cuda_free(f))
	return free, free >= 0
}

// quickFree is the device's free memory by cudaMemGetInfo alone wherever
// cudaFree could read it, whatever MEMDOORLLM_GGML_FAST_FREE says: for a check
// made at every flush (askRoom), where ggml's read, 0.78 ms, cost a burst of
// 8 and 40 short prompts at 20 streams of the 27B 0.4% (finding 384).
func (b *Backend) quickFree() int64 {
	if !b.cpu && len(b.devs) < 2 {
		if f := cudaMemInfo(); f != nil {
			if free := int64(C.memdoorllm_cuda_free(f)); free >= 0 {
				return free
			}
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
