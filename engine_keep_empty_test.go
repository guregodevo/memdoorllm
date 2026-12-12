package llm

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// A CONVERSATION ALONE JOINS THE BATCH THE ONE BEFORE IT LEFT.
//
// On fixed rows with the rows in use, one conversation at a time is a
// batch of one row. Three replies one after the other on a server of
// three slots, each a conversation of its own: each takes the first slot,
// whose idle row is taken back for it (Engine.reclaimSlot). With
// MEMDOORLLM_INKLING_KEEP_EMPTY=1 the batch keeps its pools and its
// recorded step with no row, and the next conversation joins it
// (qwen.RelendEmpty): one recording for the three replies. Without, each
// reply pools its row and records its step again. Either way each reply is
// the one a session generates alone.
func TestOnFixedRowsAConversationAloneJoinsTheBatchTheOneBeforeLeft(t *testing.T) {
	for _, keep := range []string{"1", ""} {
		t.Run("MEMDOORLLM_INKLING_KEEP_EMPTY="+keep, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_INKLING_KEEP_EMPTY", keep)
			t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
			t.Setenv("MEMDOORLLM_IDLE_ROWS_BACK", "1") // a new conversation takes the idle one's first slot
			t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
			t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
			e, m := inklingEngine(t)
			if !m.PoolsRows() {
				t.Skip("the backend does not pool rows: MEMDOORLLM_BACKEND=ggml with -tags ggml")
			}
			withParallel(t, 3)
			old := fixedRows
			fixedRows = true
			t.Cleanup(func() { fixedRows = old })
			mlxComputeMu.Lock()
			e.slotSessions()
			mlxComputeMu.Unlock()
			prompts := []struct {
				ids []int32
				gen int
			}{
				{[]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 9},
				{[]int32{9, 40, 3, 99, 42, 7}, 7},
				{[]int32{8, 6, 4, 2, 1, 3, 5, 17, 3}, 8},
			}
			ran := map[string]int{}
			for i, p := range prompts {
				mlxComputeMu.Lock()
				slot := e.toFirstFree(i) // a new conversation: a slot of its own, moved to the first free one
				e.beginning = slot
				g := e.beginSlot(slot, p.ids, p.gen, qwen.SampleParams{})
				e.beginning = -1
				mlxComputeMu.Unlock()
				if g == nil {
					t.Fatalf("reply %d did not begin", i)
				}
				if slot != 0 {
					t.Fatalf("reply %d begun on slot %d, want the first", i, slot)
				}
				c := &chatGen{slot: slot, g: g}
				for steps := 0; !c.Done(); steps++ {
					if steps > 100 {
						t.Fatal("the reply does not end")
					}
					e.StepChats([]Reply{c})
					ran[e.slotDecoder.Ran()]++
				}
				got := e.finishSlot(c)
				want := m.NewBatchSession().Generate(e.bk, p.ids, p.gen, qwen.SampleParams{})
				if fmt.Sprint(got) != fmt.Sprint(want) {
					t.Errorf("reply %d: on fixed rows %v, alone %v", i, got, want)
				}
			}
			t.Logf("steps %v", ran)
			if want := map[string]int{"1": 1, "": 3}[keep]; ran["record"] != want || ran["plain"] != 0 {
				t.Errorf("the steps ran %v, want %d recorded and the others replayed", ran, want)
			}
		})
	}
}
