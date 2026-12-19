package llm

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

type cudaBackend struct{ engine.Backend }

func (cudaBackend) IsCUDA() bool { return true }

// qwen3_moe takes its description on CUDA with nothing set, other
// families only with MEMDOORLLM_DESCRIBED=1, and none with it 0.
func TestQwen3MoETakesItsDescriptionOnCUDA(t *testing.T) {
	t.Setenv("MEMDOORLLM_DESCRIBED", "")
	if !describedFamily("qwen3_moe", cudaBackend{}) || describedFamily("qwen3", cudaBackend{}) || describedFamily("qwen3_moe", nil) {
		t.Error("unset: qwen3_moe on CUDA only")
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
