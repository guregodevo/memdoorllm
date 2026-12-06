//go:build darwin && arm64 && cgo

package qwen35

import "testing"

// MEMDOORLLM_PASS_MARK=1: THE MARK ONE TOKEN SHORT OF A PROMPT'S END, KEPT INSIDE
// THE PROMPT'S FORWARD, on MLX.
//
//	MLX_QWEN35_E2E=1 go test ./qwen35 -run MarkKeptInside -v
func TestTheMarkKeptInsideThePromptsForwardGivesTheNextTurnMLX(t *testing.T) {
	b, m := smallModel(t)
	checkPassMark(t, b, m)
}
