//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// CONVERSATIONS THAT GO ON ARE READ WHERE THEIR CELLS ARE, AS EACH ALONE.
//
// Four slots on fixed rows whose keys and values are cells. Three replies
// end and their rows are parked; the fourth decodes on. Each of the three
// then goes on, as an agent's next turn does: its prompt is the one
// before, the reply, and a question, so its caches are cut back to the
// mark at the end of the prompt before and the rest is read. The cut, the
// read and the next steps are on the cells the rows hold: no row is copied
// out of the store or written back (ReadsOn counts the forward, and no
// store is made again). Before the last turn two of them change slots, as
// the engine moves a conversation to the first free one: each goes on at
// its new row on the cells it holds. The conversations pass the sliding
// window of 8.
// Every reply of the three turns is the one its conversation generates
// alone. (With a first prompt of 11 tokens the second conversation's third
// reply is not the reply alone, on these cells and as much with rows
// copied out and back: a difference of decoding on fixed rows from before,
// not of where the prompt is read.)
//
// Run with a conversation's tokens read together (RelReadCells) and a
// token at a time (MEMDOORLLM_INKLING_READ_GROUPED=0).
func TestGGMLConversationsThatGoOnAreReadOnTheirCellsAsEachAlone(t *testing.T) {
	for _, grouped := range []string{"1", "0"} {
		t.Run("READ_GROUPED="+grouped, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_READ_GROUPED", grouped)
			together := ReadsTogether
			conversationsGoOnOnTheirCells(t)
			if got := ReadsTogether > together; got != (grouped == "1") {
				t.Errorf("tokens read together: %v, want %v", got, grouped == "1")
			}
		})
	}
}

func conversationsGoOnOnTheirCells(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	t.Setenv("MEMDOORLLM_INKLING_CELLS", "1")
	t.Setenv("MEMDOORLLM_INKLING_PARK", "1")
	t.Setenv("MEMDOORLLM_INKLING_FIRST_POW2", "0")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	const slots, turns = 4, 3
	sessions := make([]*qwen.Session, slots)
	for i := range sessions {
		sessions[i] = m.NewBatchSession()
	}
	d := m.NewBatchDecoder()
	gens := make([]*qwen.Gen, slots)
	prompts := [][]int32{promptOf(5, 7), promptOf(12, 8), promptOf(3, 9), promptOf(6, 4)}
	gen := []int{4, 6, 3, 30}
	replies := make([][][]int32, slots)
	asked := make([][][]int32, slots)
	run := func(until func() bool) {
		for step := 0; !until(); step++ {
			if step > 500 {
				t.Fatal("the replies do not end")
			}
			qwen.StepRows(b, d, sessions, gens)
			for s, g := range gens {
				if g != nil && g.Done() {
					replies[s] = append(replies[s], g.Finish())
					gens[s] = nil
					if s < 3 && !d.Park(sessions[s].Caches) {
						t.Fatalf("slot %d's row was not parked", s)
					}
				}
			}
		}
	}
	three := func() bool { return gens[0] == nil && gens[1] == nil && gens[2] == nil }
	for s := range sessions {
		asked[s] = append(asked[s], prompts[s])
		gens[s] = sessions[s].BeginLate(b, prompts[s], gen[s], qwen.SampleParams{})
		if gens[s] == nil {
			t.Fatalf("reply %d did not begin", s)
		}
	}
	run(three)
	stores, reads := CellStores, ReadsOn
	for turn := 1; turn < turns; turn++ {
		if turn == turns-1 {
			// The engine moves a conversation to the first free slot: two
			// parked conversations change slots, and go on at their new
			// rows on the cells they hold.
			sessions[0], sessions[2] = sessions[2], sessions[0]
			asked[0], asked[2] = asked[2], asked[0]
			replies[0], replies[2] = replies[2], replies[0]
			gen[0], gen[2] = gen[2], gen[0]
		}
		next := make([][]int32, 3)
		for s := range next {
			last := len(asked[s]) - 1
			next[s] = append(append(append([]int32{}, asked[s][last]...), replies[s][last]...), promptOf(2+s+turn, 3+s)...)
			asked[s] = append(asked[s], next[s])
		}
		began := qwen.BeginLateRows(b, m, sessions[:3], next, gen[:3], make([]qwen.SampleParams, 3))
		if began == nil {
			t.Fatalf("turn %d: the conversations were not begun together", turn)
		}
		for s, g := range began {
			if !qwen.Relend(b, sessions, s) {
				t.Fatalf("turn %d: slot %d did not go on in its row", turn, s)
			}
			gens[s] = g
		}
		run(three)
	}
	if got := ReadsOn - reads; got != turns-1 {
		t.Errorf("%d forwards were read on the cells, want %d", got, turns-1)
	}
	if CellStores != stores {
		t.Errorf("%d stores of cells were made again: a row was copied out", CellStores-stores)
	}
	run(func() bool { return gens[3] == nil })
	d.Settle()
	qwen.Release(b, sessions)
	for s := range sessions {
		alone := m.NewBatchSession()
		for turn, p := range asked[s] {
			want := alone.Generate(b, p, gen[s], qwen.SampleParams{})
			if fmt.Sprint(replies[s][turn]) == fmt.Sprint(want) {
				continue
			}
			if gap, ok := partsAtANearTie(b, m, p, replies[s][turn], want); ok {
				t.Logf("slot %d, turn %d: parts from the reply alone at a near tie, logits %.3g apart", s, turn, gap)
			} else {
				t.Errorf("slot %d, turn %d (%d tokens of prompt): on its cells %v\nalone %v", s, turn, len(p), replies[s][turn], want)
			}
		}
	}
}
