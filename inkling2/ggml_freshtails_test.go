//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// PROMPTS READ TOGETHER KEEP THE SAME CACHES, MADE FOR EVERY ROW AT ONCE.
//
// MEMDOORLLM_INKLING_FRESH_TAILS=1. Four conversations begun in one
// forward, three of 11 tokens and one of 7: the convolution tails of the
// rows of one length come from one tensor, and the rows as long as the
// forward keep their row of one copy of the keys and values. Decoded
// together on fixed rows, each reply is the reply with the flag off, a row
// at a time.
func TestGGMLPromptsReadTogetherKeepCachesMadeForEveryRowAtOnce(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	prompts := [][]int32{promptOf(11, 7), promptOf(11, 8), promptOf(7, 9), promptOf(11, 10)}
	nGen := []int{9, 14, 11, 12}
	decode := func(flag string) [][]int32 {
		t.Setenv("MEMDOORLLM_INKLING_FRESH_TAILS", flag)
		b := ggml.New()
		defer b.Close()
		m, _ := loadTiny(t, b, "f32", false)
		b.PinAll()
		sessions := make([]*qwen.Session, len(prompts))
		for j := range sessions {
			sessions[j] = m.NewBatchSession()
		}
		gens := qwen.BeginLateRows(b, m, sessions, prompts, nGen, make([]qwen.SampleParams, len(prompts)))
		if gens == nil {
			t.Fatal("the replies were not begun together")
		}
		d := m.NewBatchDecoder()
		replies := make([][]int32, len(gens))
		for left := len(gens); left > 0; {
			qwen.StepRows(b, d, sessions, gens)
			for j, g := range gens {
				if g != nil && g.Done() {
					replies[j], gens[j] = g.Finish(), nil
					left--
				}
			}
		}
		d.Settle()
		qwen.Release(b, sessions)
		return replies
	}
	got, want := decode("1"), decode("0")
	for j := range prompts {
		if fmt.Sprint(got[j]) != fmt.Sprint(want[j]) {
			t.Errorf("reply %d (%d tokens of prompt): every row at once %v\na row at a time %v", j, len(prompts[j]), got[j], want[j])
		}
	}
}
