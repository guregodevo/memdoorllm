//go:build ggml

package inkling2

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A SHORT CONVERSATION POOLED KEEPS ITS MARK WITHOUT A COPY.
//
// MEMDOORLLM_INKLING_LAZY_MARKS=1, on pooled rows. A conversation of 4
// tokens, marked at 2 and at its end, and a reply of 2 stays under the
// sliding layers' window of 8: its row's ring holds every key, the row
// comes back with them, and the marks are cuts of them, with no copy of a
// window. Without the flag the latest mark keeps a copy. A reply of 12
// would take the conversation past the window in the pool: the copy is
// made, flag or not. In each case a next prompt that parts after 3 tokens
// gets a fresh session's logits.
func TestGGMLAShortConversationPooledKeepsItsMarkWithoutACopy(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(0))
	for _, tc := range []struct {
		name   string
		lazy   string
		gen    int
		copies bool
	}{
		{"short, lazy", "1", 2, false},
		{"short, copied", "0", 2, true},
		{"past the window, lazy", "1", 12, true},
		{"past the window, copied", "0", 12, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_LAZY_MARKS", tc.lazy)
			b := ggml.New()
			defer b.Close()
			m, _ := loadTiny(t, b, "f32", false)
			b.PinAll()
			d := m.NewBatchDecoder()
			prompts := [][]int32{promptOf(4, 9), promptOf(4, 10)}
			ss := []*qwen.Session{m.NewBatchSession(), m.NewBatchSession()}
			ss[0].MarkAt = 2 // where its prompt parts from another's: marked there
			gens := make([]*qwen.Gen, len(ss))
			for j, s := range ss {
				if gens[j] = s.Begin(b, prompts[j], tc.gen, qwen.SampleParams{}); gens[j] == nil {
					t.Fatalf("conversation %d did not begin", j)
				}
			}
			pooled := false
			for step := 0; step < 100; step++ {
				var live []*qwen.Gen
				for _, g := range gens {
					if !g.Done() {
						live = append(live, g)
					}
				}
				if len(live) == 0 {
					break
				}
				qwen.StepBatch(b, d, live)
				pooled = pooled || d.rows != nil
			}
			if !pooled {
				t.Fatal("the rows were never pooled")
			}
			d.Drop()
			gens[0].Finish()
			gens[1].Finish()
			if got := fmt.Sprint(ss[0].Marks()); got != "[2 3]" {
				t.Fatalf("the session's marks %s, want 2 and 3", got)
			}
			copies := 0
			for _, c := range ss[0].Caches {
				if vc, ok := c.(*VisitCache); ok && vc.window > 0 {
					for _, mk := range vc.marks {
						if mk.kept() {
							copies++
						}
					}
				}
			}
			if (copies > 0) != tc.copies {
				t.Errorf("%d marks keep a copy of their window, want copies: %v", copies, tc.copies)
			}
			again := append(append([]int32{}, prompts[0][:3]...), 90, 91, 92)
			next := ss[0].Prefill(b, again, nil)
			fresh := m.NewBatchSession().Prefill(b, again, nil)
			diff, scale := maxDiff(next, fresh)
			if diff > nearTie*scale || math.IsNaN(diff) {
				t.Errorf("the next turn's logits are off by %.3g from a fresh session's (largest %.3g)", diff, scale)
			}
		})
	}
}
