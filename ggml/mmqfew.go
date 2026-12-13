//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_DEFAULT on glibc
#endif
#include <dlfcn.h>
#include <stddef.h>

// memdoorllm_mmq_few_sym is the symbol name in the ggml-cuda this process
// loaded (scripts/ggml-patches/mmq-few.py), NULL without the patch.
static void *memdoorllm_mmq_few_sym(const char *name) {
	const char *libs[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	for (int i = 0; libs[i] != NULL; i++) {
		void *h = dlopen(libs[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		void *f = dlsym(h, name);
		dlclose(h);
		if (f != NULL) return f;
	}
	return dlsym(RTLD_DEFAULT, name);
}

static int memdoorllm_mmq_few_patched(void) {
	int (*f)(void) = (int (*)(void)) memdoorllm_mmq_few_sym("memdoorllm_mmq_few_v1");
	return f != NULL ? f() : 0;
}

static int memdoorllm_mmq_few_switch(int on) {
	int (*f)(int) = (int (*)(int)) memdoorllm_mmq_few_sym("memdoorllm_mmq_few_set");
	return f != NULL ? f(on) : -1;
}

static int memdoorllm_mmq_few_rows(int n) {
	int (*f)(int) = (int (*)(int)) memdoorllm_mmq_few_sym("memdoorllm_mmq_few_rows_set");
	return f != NULL ? f(n) : -1;
}
*/
import "C"

// MMQFewPatched reports whether the loaded ggml-cuda has upstream's few-row
// MMQ (scripts/ggml-patches/mmq-few.py): the matmul of 2-24 rows, Q4_1 included.
func MMQFewPatched() bool { return C.memdoorllm_mmq_few_patched() == 1 }

// SetMMQFew turns the few-row MMQ on or off and returns whether it was on;
// false and nothing changed without the patch. It starts off unless
// MEMDOORLLM_MMQ_FEW=1; memdoorllm turns it on for the delta net
// architecture on CUDA (defaults.go).
func SetMMQFew(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.memdoorllm_mmq_few_switch(C.int(v)) == 1
}

// SetMMQFewRows sets the most rows of a Q4_1 product the few-row MMQ takes
// (8 to 40, anything else upstream's 24) and returns what it was; -1 and
// nothing changed without scripts/ggml-patches/mmq-rows.py. It starts
// at 24 unless MEMDOORLLM_MMQ_FEW_ROWS is set; memdoorllm sets 40 for
// Inkling 2 on CUDA (defaults.go, finding 284).
func SetMMQFewRows(n int) int { return int(C.memdoorllm_mmq_few_rows(C.int(n))) }
