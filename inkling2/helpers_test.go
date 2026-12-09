package inkling2

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// loadTiny loads one of the models testdata/gen_fixture.py made with the
// reference implementation on b, and what the reference computed on it.
func loadTiny(t *testing.T, b engine.Backend, name string, stream bool) (*Model, *safetensors.File) {
	t.Helper()
	return loadTinyWindow(t, b, name, stream, 0)
}

// loadTinyWindow is loadTiny with the sliding layers' window set to
// window, when not 0 (its bias table's rows unchanged): the fixture's
// expected outputs are then not its.
func loadTinyWindow(t *testing.T, b engine.Backend, name string, stream bool, window int) (*Model, *safetensors.File) {
	t.Helper()
	dir := filepath.Join("testdata", "tiny-"+name)
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	cfg.StreamExperts = stream
	// ggml-cuda's ssm_conv asserts a channel count that is a multiple of its
	// 128 threads (ssm-conv.cu: nr % threads == 0) and aborts the whole test
	// binary; the tiny model's convolutions have 32 and 64 channels (#148).
	// Inkling 2 Mini's are multiples of 128.
	if c, ok := b.(interface{ IsCUDA() bool }); ok && c.IsCUDA() && (cfg.KVHeads*cfg.HeadDim%128 != 0 || cfg.Hidden%128 != 0) {
		t.Skip("ggml-cuda's ssm_conv wants a multiple of 128 channels; the tiny model has fewer (#148)")
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadModel(b, st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	want, err := safetensors.Open(filepath.Join(dir, "expected.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if window > 0 {
		// The window the sliding layers read; their bias table keeps the
		// fixture's rel_extent rows.
		m.Cfg.Window = window
		for _, l := range m.Layers {
			if l.Sliding {
				l.Attn.Window = window
			}
		}
	}
	return m, want
}

func wantFloats(t *testing.T, st *safetensors.File, name string) []float32 {
	t.Helper()
	_, _, raw, err := st.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

func wantTokens(t *testing.T, st *safetensors.File) []int32 {
	t.Helper()
	_, _, raw, err := st.Get("tokens")
	if err != nil {
		t.Fatal(err)
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// maxDiff is the largest absolute difference, and the largest value of want.
func maxDiff(got, want []float32) (diff, scale float64) {
	for i := range want {
		diff = math.Max(diff, math.Abs(float64(got[i]-want[i])))
		scale = math.Max(scale, math.Abs(float64(want[i])))
	}
	return diff, scale
}
