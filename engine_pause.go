package llm

import (
	"errors"
	"log"
	"slices"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A reply paused. The replies decoding together hold what cells they have
// written, not the most they may come to, so together they can fill the
// store. The one that began last then gives its cells back and goes on
// later, as vLLM preempts: its tokens are read again when they fit, and what
// it has written, its sampler and its place in the queue stay. The first of
// them is never paused, and no reply is given more than the store holds
// alone (replyBudget), so one always ends and the others go on.

// isPaused is whether slot's reply is paused.
func (e *Engine) isPaused(slot int) bool {
	return slices.ContainsFunc(e.paused, func(c *chatGen) bool { return c.slot == slot })
}

func (e *Engine) nextOrder() int {
	e.arrivals++
	return e.arrivals
}

// cellsMargin is the tokens left free beside a prompt of n tokens for what
// the replies decoding write while it is read, a step between two slices
// (stepBetween), and for the first block of its reply.
func (e *Engine) cellsMargin(n int) int {
	if !e.inCells {
		return 0
	}
	others := len(e.decoding())
	if others == 0 {
		return 0
	}
	steps := 1
	if s := sliceTokens(); s > 0 {
		steps += n / s
	}
	return engine.CellBlock * (1 + others*engine.CellBlocks(steps))
}

// pauseFor makes room in the store for the next step of rs and returns the
// replies that take it: the conversations that wait are dropped first, then
// the reply that began last is paused, one after the other. False when the
// step does not run: a reply ended in the step in flight, for the caller to
// finish, or, between two slices of a prompt, there is no room.
func (e *Engine) pauseFor(rs []Reply) ([]Reply, bool) {
	ended := false
	for _, c := range e.paused {
		ended = c.g.EndIfCancelled() || ended
		if c.onPaused != nil {
			c.onPaused()
		}
	}
	if ended {
		return nil, false
	}
	rs = slices.DeleteFunc(slices.Clone(rs), func(r Reply) bool { return e.isPaused(r.(*chatGen).slot) })
	for e.q35.CellsShort(nil, 0, 0, 0, e.decoding()) > 0 {
		if e.between {
			return nil, false
		}
		e.drainSteps()
		last := -1
		for i, r := range rs {
			if r.Done() {
				return nil, false
			}
			if last < 0 || r.(*chatGen).order > rs[last].(*chatGen).order {
				last = i
			}
		}
		if e.cellsRoom(-1, nil, 0, e.decoding()) {
			break
		}
		c := rs[last].(*chatGen)
		if len(rs) < 2 {
			// Alone, and the device holds no more than it has: it ends as one
			// that reached its budget does, whole so far.
			log.Printf("memdoorllm: the reply on slot %d ends at %d tokens, all this device holds of one conversation", c.slot, c.g.Size())
			if c.onBudget != nil {
				c.onBudget(c.g.Len())
			}
			c.g.End()
			return nil, false
		}
		e.pause(c)
		rs = slices.Delete(rs, last, last+1)
	}
	return rs, true
}

// pause gives c's cells back between two steps, none in flight.
func (e *Engine) pause(c *chatGen) {
	n := c.g.Size()
	e.slotDecoder.Settle()
	qwen.DropRow(e.bk, e.slots, c.slot)
	e.slotStep = nil
	e.paused = append(e.paused, c)
	slices.SortFunc(e.paused, func(a, b *chatGen) int { return a.order - b.order })
	log.Printf("memdoorllm: the store of cells is full: the reply on slot %d (%d tokens) is paused until there is room", c.slot, n)
}

// besidePaused is the first paused reply and the replies decoding, by their
// order: what its room depends on. Those decoding only take more, so a reply
// that found no room is not tried again until one of them leaves. Tried
// before every step, each try asked the device to give back the memory the
// steps reuse.
func (e *Engine) besidePaused() []int {
	at := []int{e.paused[0].slot, e.paused[0].order}
	for i := range e.slots {
		if e.slotBusy[i] && !e.isPaused(i) {
			at = append(at, i)
		}
	}
	return at
}

// resumePaused reads the paused replies again, the first to have begun
// first, while they fit beside those decoding.
func (e *Engine) resumePaused() {
	for len(e.paused) > 0 {
		c := e.paused[0]
		if c.g.EndIfCancelled() {
			return // the caller finishes it
		}
		beside := e.besidePaused()
		if len(beside) > 2 && slices.Equal(beside, e.pausedBeside) {
			return // no reply left since it found no room; with none decoding it is tried until it fits
		}
		n := c.g.Size()
		e.beginning = c.slot
		room := n + 1 + e.cellsMargin(n)
		fits := e.stateRoom(c.slot, room) && e.cellsRoom(c.slot, c.g.Tokens(), room, e.decoding())
		if fits {
			e.drainSteps()
			e.resuming = c.g
			g, err := e.beginSlotOrNoRoom(c.slot, c.g.Tokens(), 0, qwen.SampleParams{})
			e.resuming = nil
			e.slotBusy[c.slot] = true
			if err != nil && !errors.Is(err, ErrNoRoom) {
				panic(err)
			}
			fits = err == nil
			if fits && g == nil {
				e.slots[c.slot].Reset(e.bk) // cancelled as it was read
			}
		}
		e.beginning, e.startsFrom = -1, nil
		if !fits {
			e.pausedBeside = beside
		}
		if !fits || c.g.Done() {
			return
		}
		e.paused = e.paused[1:]
		log.Printf("memdoorllm: the reply on slot %d (%d tokens) goes on", c.slot, n)
	}
}
