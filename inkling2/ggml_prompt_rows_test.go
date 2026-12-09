//go:build ggml

package inkling2

import (
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// PROMPTS OF SEVERAL CONVERSATIONS IN ONE FORWARD ARE EACH ALONE.
//
// Three conversations' prompts of the same length read in one forward
// (hiddenRows, n tokens a row) give each prompt's logits as it read alone
// gives them, and leave caches from which the next token of each is the
// next token alone.
func TestGGMLPromptsOfSeveralConversationsInOneForwardAreEachAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	const n = 12
	prompts := [][]int32{promptOf(n, 7), promptOf(n, 8), promptOf(n, 9)}
	B := len(prompts)
	var ids []int32
	alone := make([][]float32, B)
	aloneCaches := make([][]qwen.LayerCache, B)
	for j, p := range prompts {
		ids = append(ids, p...)
		aloneCaches[j] = m.newCaches()
		alone[j] = b.Floats(m.logits(m.hidden(b.FromInt32(p, n), n, 0, aloneCaches[j], nil)))
	}
	caches := make([][]qwen.LayerCache, B)
	pos := make([]int, B)
	for j := range caches {
		caches[j] = m.newCaches()
	}
	together := b.Floats(m.logits(m.hiddenRows(b.FromInt32(ids, B*n), B*n, pos, caches, nil)))
	V := len(alone[0]) / n
	for j := range prompts {
		if d, scale := maxDiff(together[j*n*V:(j+1)*n*V], alone[j]); d > 1e-4*scale {
			t.Errorf("conversation %d's prompt in one forward with the others: logits %g off (largest %g)", j, d, scale)
		}
	}
	for j := range prompts {
		next := []int32{int32(3 + j)}
		got := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, n, caches[j]))
		want := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, n, aloneCaches[j]))
		if d, scale := maxDiff(got, want); d > 1e-4*scale {
			t.Errorf("conversation %d's next token on the caches the forward of all left: logits %g off (largest %g)", j, d, scale)
		}
	}
}
