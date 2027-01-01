package qwen35

import (
	"os"
	"testing"
)

// A model that turns TF32 off asks ggml-cuda's own kernel of its small f32
// products of a few columns (finding 491); a setting typed by hand stands,
// and with TF32 kept nothing is asked.
func TestAModelWithoutTF32AsksItsSmallF32ProductsOfGGMLsKernel(t *testing.T) {
	const tf32, override, cols = "MEMDOORLLM_GGML_TF32", "NVIDIA_TF32_OVERRIDE", "MEMDOORLLM_GGML_F32_COLS"
	clear := func() {
		for _, k := range []string{tf32, override, cols} {
			t.Setenv(k, "")
			os.Unsetenv(k)
		}
	}
	clear()
	exactGEMM()
	if os.Getenv(override) != "0" || os.Getenv(cols) != "1" {
		t.Errorf("no setting: %s=%q %s=%q, want 0 and 1", override, os.Getenv(override), cols, os.Getenv(cols))
	}
	clear()
	t.Setenv(cols, "0")
	exactGEMM()
	if os.Getenv(cols) != "0" {
		t.Errorf("%s=0 by hand became %q", cols, os.Getenv(cols))
	}
	clear()
	t.Setenv(tf32, "1")
	exactGEMM()
	if _, set := os.LookupEnv(cols); set || os.Getenv(override) != "" {
		t.Errorf("TF32 kept: %s=%q %s=%q, want neither set", override, os.Getenv(override), cols, os.Getenv(cols))
	}
}
