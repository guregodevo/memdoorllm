//go:build ggml

package ggml

import (
	"os"
	"strconv"
	"testing"
)

// THE CARD'S READ BANDWIDTH IS MEASURED: positive, and at most the
// memory's spec when one is given (MEMDOORLLM_TEST_SPEC_GBS, e.g. 936 on
// an RTX 3090): a figure above it read a cache, not the memory.
func TestTheCardsReadBandwidthIsMeasured(t *testing.T) {
	g := New()
	defer g.Close()
	if !g.JITAvailable() {
		t.Skip("needs ggml-cuda with jit.py and NVRTC")
	}
	bw := g.ReadBandwidth(512 << 20)
	t.Logf("read bandwidth %.1f GB/s", bw/1e9)
	if bw <= 0 {
		t.Fatalf("no bandwidth measured")
	}
	if spec := testSpecGBs(t); spec > 0 && bw/1e9 > spec*1.02 {
		t.Errorf("%.1f GB/s is past the spec's %.0f: a cache was read", bw/1e9, spec)
	}
}

// testSpecGBs is MEMDOORLLM_TEST_SPEC_GBS, 0 when unset.
func testSpecGBs(t *testing.T) float64 {
	t.Helper()
	v, _ := strconv.ParseFloat(os.Getenv("MEMDOORLLM_TEST_SPEC_GBS"), 64)
	return v
}
