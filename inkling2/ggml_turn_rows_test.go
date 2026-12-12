//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// NEXT TURNS BEGUN TOGETHER ARE THE NEXT TURNS BEGUN ONE AT A TIME.
//
// Three conversations answer a first prompt each on fixed rows (read
// together, so each is marked at its prompt's end), then each gets its
// next prompt: the first prompt, the reply or another one in its
// place, and 6, 11 and 8 more tokens. Begun together (qwen.BeginLateTurns:
// what each adds read in one forward up to the fewest any adds, the rest
// fed one a step) and decoded together, each reply is the reply begun one
// at a time (BeginLate). Twice: the next prompt carries the reply as it
// was written (the session reads on from all it holds), and it carries
// the reply's first token and another reply after it (the session returns
// to the mark at the end of the first prompt and reads from there), as a
// client that drops the reply's thinking sends it.
//
// The tokens are compared, so the prompts are ones whose replies do not
// turn on rounding: the tiny model's expert choice flips on a difference
// of 1e-7 at some tokens, and a prompt read in pieces of other sizes then
// writes another reply (a next prompt that shares two tokens of the reply
// does, read alone in pieces of 13 against 16: the caches of the first
// three visits equal, the fourth visit's expert output 0.03 off).
func TestGGMLNextTurnsBegunTogetherAreTheNextTurnsBegunOneAtATime(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(4))
	first := [][]int32{promptOf(12, 7), promptOf(9, 8), promptOf(10, 9)}
	more := [][]int32{promptOf(6, 3), promptOf(11, 4), promptOf(8, 5)}
	nGen := []int{9, 7, 11}
	for _, rewritten := range []bool{false, true} {
		decode := func(together bool) ([][]int32, []int) {
			b := ggml.New()
			defer b.Close()
			m, _ := loadTiny(t, b, "f32", false)
			b.PinAll()
			sessions := []*qwen.Session{m.NewBatchSession(), m.NewBatchSession(), m.NewBatchSession()}
			d := m.NewBatchDecoder()
			run := func(gens []*qwen.Gen) [][]int32 {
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
				return replies
			}
			gens := qwen.BeginLateRows(b, m, sessions, first, nGen, make([]qwen.SampleParams, len(first)))
			if gens == nil {
				t.Fatal("the first prompts were not read together")
			}
			replies := run(gens)
			next := make([][]int32, len(first))
			for j := range next {
				reply := replies[j]
				if rewritten {
					reply = append(append([]int32(nil), reply[:1]...), promptOf(len(reply)-3, 11+j)...)
				}
				next[j] = append(append(append([]int32(nil), first[j]...), reply...), more[j]...)
			}
			for j := range sessions {
				qwen.Reclaim(b, sessions, j)
			}
			reused := make([]int, len(sessions))
			if together {
				if gens = qwen.BeginLateTurns(b, m, sessions, next, nGen, make([]qwen.SampleParams, len(next))); gens == nil {
					t.Fatalf("rewritten %v: the next turns were not begun together", rewritten)
				}
			} else {
				for j := range gens {
					gens[j] = sessions[j].BeginLate(b, next[j], nGen[j], qwen.SampleParams{})
				}
			}
			for j, s := range sessions {
				reused[j] = s.Reused
			}
			replies = run(gens)
			d.Settle()
			qwen.Release(b, sessions)
			return replies, reused
		}
		got, reusedTogether := decode(true)
		want, reusedAlone := decode(false)
		for j := range first {
			if fmt.Sprint(got[j]) != fmt.Sprint(want[j]) {
				t.Errorf("rewritten %v, reply %d: begun together %v\nbegun one at a time %v", rewritten, j, got[j], want[j])
			}
			if reusedTogether[j] != reusedAlone[j] || reusedAlone[j] < len(first[j])-1 {
				t.Errorf("rewritten %v, conversation %d: %d tokens reused together, %d alone, a first prompt of %d", rewritten, j, reusedTogether[j], reusedAlone[j], len(first[j]))
			}
		}
		t.Logf("rewritten %v: reused %v, replies %v", rewritten, reusedTogether, got)
	}
}
