//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stddef.h>

// memdoorllm_cuda_profiler calls the CUDA runtime's cudaProfilerStart (on) or
// cudaProfilerStop in the copy ggml's CUDA backend loaded: -1 when no CUDA
// runtime is loaded.
static int memdoorllm_cuda_profiler(int on) {
	void *h = dlopen("libcudart.so.12", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) h = dlopen("libcudart.so.13", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) h = dlopen("libcudart.so", RTLD_NOW | RTLD_NOLOAD);
	if (h == NULL) return -1;
	int (*f)(void) = (int (*)(void)) dlsym(h, on ? "cudaProfilerStart" : "cudaProfilerStop");
	if (f == NULL) return -2;
	return f();
}
*/
import "C"

import "fmt"

// CUDAProfile starts (on) or stops the CUDA profiler's collection, for
// measuring a stretch of a run under `ncu --profile-from-start off`: the
// kernels of a few decode steps, not the model's load and prefill.
func (b *Backend) CUDAProfile(on bool) error {
	b.flush()
	flag := C.int(0)
	if on {
		flag = 1
	}
	if r := C.memdoorllm_cuda_profiler(flag); r != 0 {
		return fmt.Errorf("ggml: cudaProfiler(%v): %d", on, int(r))
	}
	return nil
}
