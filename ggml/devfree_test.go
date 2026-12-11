//go:build ggml

package ggml

import "testing"

// THE FREE MEMORY READ ALONE IS GGML'S.
//
// MEMDOORLLM_GGML_FAST_FREE=1 reads a CUDA device's free memory with
// cudaMemGetInfo alone, not through ggml's device query: the two agree.
func TestTheFreeMemoryReadAloneIsGGMLs(t *testing.T) {
	g := New()
	defer g.Close()
	if g.cpu {
		t.Skip("no device")
	}
	t.Setenv("MEMDOORLLM_GGML_FAST_FREE", "0")
	slow := g.devFree()
	t.Setenv("MEMDOORLLM_GGML_FAST_FREE", "1")
	fast, ok := g.cudaFree()
	if !ok {
		t.Skip("not one discrete CUDA device")
	}
	if d := fast - slow; d < -64<<20 || d > 64<<20 {
		t.Fatalf("cudaMemGetInfo %d, ggml %d", fast, slow)
	}
}
