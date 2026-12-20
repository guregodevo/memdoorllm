package llm

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

type cudaBackend struct{ engine.Backend }

func (cudaBackend) IsCUDA() bool { return true }

// The qwen family's types take their description on CUDA with nothing
// set, elsewhere only with MEMDOORLLM_DESCRIBED=1, and none with it 0.
func TestTheFamiliesTakeTheirDescriptionOnCUDA(t *testing.T) {
	t.Setenv("MEMDOORLLM_DESCRIBED", "")
	for _, ty := range []string{"qwen2", "qwen3", "qwen3_moe", "llama"} {
		if !describedFamily(ty, cudaBackend{}) || describedFamily(ty, nil) {
			t.Errorf("unset: %s on CUDA only", ty)
		}
	}
	if describedFamily("qwen3_5", cudaBackend{}) {
		t.Error("qwen3_5 is not one of the qwen family's types")
	}
	t.Setenv("MEMDOORLLM_DESCRIBED", "0")
	if describedFamily("qwen3_moe", cudaBackend{}) {
		t.Error("0: qwen3_moe on its family")
	}
	t.Setenv("MEMDOORLLM_DESCRIBED", "1")
	if !describedFamily("qwen3", nil) || !describedFamily("qwen3_moe", nil) {
		t.Error("1: every described family")
	}
}
