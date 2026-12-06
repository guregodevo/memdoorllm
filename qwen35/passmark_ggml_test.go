//go:build ggml

package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// MEMDOORLLM_PASS_MARK=1: THE MARK ONE TOKEN SHORT OF A PROMPT'S END, KEPT INSIDE
// THE PROMPT'S FORWARD, on ggml: the delta net's prompt op runs the rows
// before the mark and the one after it.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run MarkKeptInside -v
func TestTheMarkKeptInsideThePromptsForwardGivesTheNextTurn(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	ops := ggml.GDNFused()
	checkPassMark(t, b, m)
	t.Logf("prompt's logits: %d fused delta net ops built (prompt op patched: %v)", ggml.GDNFused()-ops, b.GDNPrompts())
}
