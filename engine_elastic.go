package llm

import (
	"log"

	"github.com/guregodevo/memdoorllm/engine"
)

// The store of cells and the conversations' recurrent states share what the
// device has left. How much each needs changes: eight short replies are
// eight states and few cells, one long reply one state and all the cells.
// Split once, for eight, one reply of Qwen4-35B-A3B on an RTX 3090 had 28,160
// tokens where it had 75,429 in pools; split for two, eight prompts of 4,000
// words found no room for their states and failed the engine (2026-12-25).
// So the store grows when its blocks run out and shrinks when a reply finds
// no room for its states, between two steps.

// elasticCells is how far the store may go: most is the tokens it holds with
// one reply's states beside it, state the bytes of a reply's states, and room
// the bytes left free for a prompt's chunk, a small one or a big, at a
// context as long as the store (qwen35.CellsPlan.Room). Between prompts a
// layer is copied in them.
type elasticCells struct {
	start int // the tokens it begins with: every slot's states fit beside it
	most  int
	state int64
	room  func(tokens int, small bool) int64
}

// keep is the bytes the store leaves free at n tokens: the chunk's, and the
// states of the reply that is beginning.
func (e *Engine) keep(n int, small bool) int64 {
	k := e.elastic.room(n, small)
	if e.beginning >= 0 {
		k += e.elastic.state
	}
	return k
}

// cellsLeast is the least tokens a store is made for.
var cellsLeast = 8192

// cellsGrow is the least tokens the store grows by: the step is recorded
// again after.
var cellsGrow = 8192

// aloneRoom is the bytes left free for the steps of a reply alone, and
// cellsLayers the least layers a store is of: a layer's part of it is copied
// at a time.
var aloneRoom = int64(192 << 20)

const cellsLayers = 8

// cellsFree is the device's free bytes once what nothing holds is given back
// where they are under want. A var: a test's device.
var cellsFree = func(b engine.Backend, want int64) int64 {
	free := b.(engine.DeviceMemory).DeviceFree()
	if r, ok := b.(engine.Reclaimer); ok && free < want {
		free = r.Reclaim()
	}
	return free
}

// growCells makes the store at least short blocks longer, leaving room for a
// big chunk of a prompt if it can, for a small one if not. False when the
// device has no room for that. For a reply that decodes alone it takes that
// room too, but the copy of a layer: it is given back when a prompt comes
// (stateRoom).
func (e *Engine) growCells(short int) bool {
	el := e.elastic
	if el == nil || e.between {
		return false
	}
	was, _ := e.q35.Cells()
	need, per := short*engine.CellBlock, e.q35.CellBytes()
	alone := e.beginning < 0 && len(e.paused) == 0 && len(e.decoding()) == 1
	if was+need > el.most {
		if !alone {
			return false
		}
		want := max(need, cellsGrow/4)
		keep := aloneRoom + int64(was+want)*per/cellsLayers
		room := cellsFree(e.bk, keep+int64(want)*per) - keep
		return room >= int64(need)*per && e.resizeCells(was+min(want, int(room/per)))
	}
	want := min(max(need, cellsGrow), el.most-was)
	for _, small := range []bool{false, true} {
		keep := e.keep(was+want, small)
		room := cellsFree(e.bk, keep+int64(want)*per) - keep
		if room >= int64(need)*per && e.resizeCells(was+min(want, int(room/per))) {
			return true
		}
	}
	return false
}

// stateRoom makes room for the states of the reply that begins on slot, its
// prompt of tokens: the store gives back blocks nothing holds and the prompt
// does not need, then the conversations that wait are dropped. False when
// that is not enough.
func (e *Engine) stateRoom(slot, tokens int) bool {
	el := e.elastic
	if el == nil || e.between {
		return true
	}
	per := e.q35.CellBytes()
	for {
		was, blocks := e.q35.Cells()
		want := e.keep(was, false)
		free := cellsFree(e.bk, want)
		if free >= want {
			return true
		}
		// At least half of what it grows by: the device gives memory in
		// pieces of 2 MiB, and less of ~30 buffers can be none.
		// And at once back to what it began with, where the blocks are free:
		// the replies after this one have room, and a step is recorded again
		// once, not at each of them.
		give := max(int((want-free+per-1)/per), cellsGrow/2, was-el.start)
		give = (give + engine.CellBlock - 1) / engine.CellBlock
		give = min(give, blocks-engine.CellBlocks(tokens), (was-cellsLeast)/engine.CellBlock)
		if give > 0 && e.resizeCells(was-give*engine.CellBlock) {
			continue
		}
		if free >= e.keep(was, true) {
			return true
		}
		if !e.dropWaiting() {
			return false
		}
	}
}

// resizeCells makes the store n tokens long, the batch's step ended first:
// the next one is recorded over the new store.
func (e *Engine) resizeCells(n int) bool {
	was, _ := e.q35.Cells()
	e.drainSteps()
	e.settleStep(-1)
	if !e.q35.ResizeCells(e.bk, n) {
		return false
	}
	now, _ := e.q35.Cells()
	log.Printf("memdoorllm: the store of cells goes from %d tokens to %d", was, now)
	return now != was
}
