package llm

import (
	"errors"
	"fmt"
	"log"
	"strconv"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// ErrNotBegun is BeginChats' answer for a request after one that found no
// room or no slot: it was not tried, and keeps its place in line.
var ErrNotBegun = errors.New("llm: not begun: a request before it found no room")

// promptRowsTokens is MEMDOORLLM_PROMPT_ROWS_TOKENS, the tokens one forward
// of several prompts reads, each prompt padded to the longest: 2,048 unset,
// vLLM's budget a step on a card of under 70 GB (its max_num_batched_tokens
// for a server, engine/arg_utils.py).
var promptRowsTokens = func() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_PROMPT_ROWS_TOKENS")); err == nil && n > 0 {
		return n
	}
	return 2048
}()

// promptBudget is the tokens a forward of prompts read together takes:
// promptRowsTokens, halved each time such a forward found no room on the
// device (beginGroup). At 4,096 tokens a forward a burst of 40 prompts of
// 150 on Inkling 2 Mini found no room 63 times, each group put back and
// read again whole: 143.5 tok/s and a first token at 95.65 s, against
// 879–907 tok/s and 3.43–3.86 s at 2,048 (RTX 5090). vLLM sizes its
// step's budget against the memory it profiled at start.
func (e *Engine) promptBudget() int {
	return max(promptRowsTokens>>e.promptHalvings, 1)
}

// promptRowsOn is whether BeginChats reads prompts together: Inkling 2 on
// fixed rows with MEMDOORLLM_INKLING_PROMPT_ROWS=1, which the server sets
// on CUDA (defaults.go).
func (e *Engine) promptRowsOn() bool {
	return e.ink2 != nil && e.fixedRowsOn() && envvar.Getenv("MEMDOORLLM_INKLING_PROMPT_ROWS") == "1"
}

// turnRowsOn is whether BeginChats also reads together the next prompts of
// conversations their slots hold (qwen.BeginLateTurns): promptRowsOn with
// MEMDOORLLM_INKLING_TURN_ROWS=1, which the server sets on CUDA
// (defaults.go).
func (e *Engine) turnRowsOn() bool {
	return e.promptRowsOn() && envvar.Getenv("MEMDOORLLM_INKLING_TURN_ROWS") == "1"
}

// PromptRows reports whether BeginChats reads prompts together
// (promptRowsOn): a server then begins every waiting request a slot takes
// at once.
func (e *Engine) PromptRows() bool { return e.promptRowsOn() }

// BeginChats is BeginChat for several requests, in order. The prompts of
// those whose slot holds no conversation they continue, and that share no
// marked prefix with any slot, are read in one forward
// (qwen.BeginLateRows), up to promptRowsTokens a forward; the others begin
// as BeginChat begins them. vLLM reads waiting prompts together the same
// way. 20 prompts of 150 tokens on Inkling 2 Mini read in 686 ms together
// against 2,015 one at a time (RTX 5090). A reply and an error for each
// request; after the first that finds no room or no slot, the rest are
// ErrNotBegun.
func (e *Engine) BeginChats(reqs []ChatRequest) ([]Reply, []error) {
	errs := make([]error, len(reqs))
	qs := make([]encodedChat, len(reqs))
	for i, r := range reqs {
		qs[i], errs[i] = e.encodeChat(r)
	}
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	e.slotSessions()
	return e.beginAll(qs, errs)
}

// beginAll is BeginChats with the prompts encoded (errs set for those that
// failed to) and the engine's lock held.
func (e *Engine) beginAll(qs []encodedChat, errs []error) ([]Reply, []error) {
	rs := make([]Reply, len(qs))
	var grp *promptGroup
	at := map[*chatGen]int{}
	if e.promptRowsOn() {
		grp = &promptGroup{budget: e.promptBudget(), turns: &promptGroup{turn: true, budget: e.promptBudget()}}
		grp.flush = func() {
			noRoom := e.beginGroup(grp, rs, errs, at) || grp.noRoom
			noRoom = e.beginGroup(grp.turns, rs, errs, at) || noRoom
			*grp = promptGroup{budget: e.promptBudget(), flush: grp.flush, noRoom: noRoom, turns: &promptGroup{turn: true, budget: e.promptBudget()}}
		}
	}
	// The server counts the whole group among the prompts waiting
	// (PromptsWaiting); a prompt begun or set aside is busy, and counted
	// again as waiting it made 8 prompts 15 in use, a step over every
	// slot's row: 9.3 GB of pools for 8 conversations, and the device full
	// (Inkling 2 Mini, RTX 5090). A prompt that found no room, or was not
	// begun after one that did, goes back to the server's queue and waits
	// still: counted out, the step before it is read again stacked only the
	// replies' rows, and every prompt after it could not join them. A burst
	// of 40 stacked 1, 2, 4 and 8 rows, every row stacked again at each of
	// the first 9 joins, 2.3 s of 11 (RTX 5090).
	waiting := e.promptsWaiting
	defer func() { e.promptsWaiting = max(waiting-len(qs), 0) + sentBack(errs) }()
	for i, q := range qs {
		e.promptsWaiting = max(waiting-i-1, 0)
		if errs[i] != nil {
			continue
		}
		if grp != nil && grp.full(len(q.ids)) {
			grp.flush()
		}
		rs[i], errs[i] = e.beginEncoded(q, grp)
		if c, ok := rs[i].(*chatGen); ok && c.g == nil && errs[i] == nil {
			at[c] = i
		}
		if errors.Is(errs[i], ErrNoRoom) || errors.Is(errs[i], ErrNoSlot) || (grp != nil && grp.noRoom) {
			for j := i + 1; j < len(qs); j++ {
				if errs[j] == nil {
					errs[j] = ErrNotBegun
				}
			}
			break
		}
	}
	if grp != nil {
		e.promptsWaiting = max(waiting-len(qs), 0)
		grp.flush()
	}
	return rs, errs
}

// sentBack is how many of a group's prompts go back to the server's queue:
// not begun, or with no room (serve.startMany).
func sentBack(errs []error) int {
	n := 0
	for _, err := range errs {
		if errors.Is(err, ErrNotBegun) || errors.Is(err, ErrNoRoom) {
			n++
		}
	}
	return n
}

// promptGroup is the prompts set aside on their slots to be read in one
// forward (BeginChats).
type promptGroup struct {
	flush   func() // reads the prompts set aside and empties the group
	noRoom  bool   // a group read before found no room
	budget  int
	longest int
	replies []*chatGen
	prompts [][]int32
	nGen    []int
	ps      []qwen.SampleParams

	// turns is the next prompts of conversations their slots hold, set
	// aside to be read in one forward (qwen.BeginLateTurns); nil in turns
	// itself, whose turn is set. adds is what each of its prompts adds to
	// what its slot holds: the group's budget counts those, longest and
	// fewest are the most and the least of them.
	turns  *promptGroup
	turn   bool
	adds   []int
	fewest int
}

// tokens is the tokens of the prompts set aside, not read yet; 0 for nil.
func (g *promptGroup) tokens() int {
	if g == nil {
		return 0
	}
	n := 0
	for _, p := range g.prompts {
		n += len(p)
	}
	if g.turns != nil {
		for _, a := range g.turns.adds {
			n += a
		}
	}
	return n
}

// full reports whether a prompt of n tokens would pass the group's budget,
// every prompt padded to the longest.
func (g *promptGroup) full(n int) bool {
	return len(g.replies) > 0 && (len(g.replies)+1)*max(g.longest, n) > g.budget
}

// takes reports whether the prompt for slot is read with the group: a
// conversation that begins (the slot holds another, or none, and nothing
// marked is shared with any slot), on the device, within the budget.
func (g *promptGroup) takes(e *Engine, slot int, ids []int32, maxTok int) bool {
	if len(ids) < 3 || maxTok < 1 || len(ids) > g.budget || g.full(len(ids)) || e.slots[slot].Parked() {
		return false
	}
	least := qwen.MarkMinTokens()
	for i, s := range e.slots {
		if s == nil {
			continue
		}
		have := s.IDs
		if e.slotBusy[i] && e.slotPrompt[i] != nil {
			have = e.slotPrompt[i]
		}
		if sharedPrefix(have, ids) >= least {
			return false // a prefix the prefill reads from, or marks
		}
	}
	return true
}

// takesTurn reports whether the prompt for slot is read with the group's
// turns: the next prompt of the conversation the slot holds, on the
// device, that adds within qwen.TurnFeedMost tokens of what the others
// add, within the budget. adds is what it adds.
func (g *promptGroup) takesTurn(e *Engine, slot int, ids []int32, maxTok int) (adds int, ok bool) {
	s := e.slots[slot]
	if !e.turnRowsOn() || maxTok < 1 || s.Parked() || !e.sameConversation(slot, sharedPrefix(s.IDs, ids)) {
		return 0, false
	}
	if adds, ok = s.TurnAdds(ids); !ok {
		return 0, false
	}
	if len(g.replies) == 0 {
		return adds, adds <= g.budget
	}
	most, fewest := max(g.longest, adds), min(g.fewest, adds)
	return adds, most-fewest <= qwen.TurnFeedMost && (len(g.replies)+1)*most <= g.budget
}

// addTurn is add for a prompt takesTurn let in.
func (g *promptGroup) addTurn(c *chatGen, ids []int32, maxTok int, p qwen.SampleParams, adds int) {
	if len(g.replies) == 0 || adds < g.fewest {
		g.fewest = adds
	}
	g.replies = append(g.replies, c)
	g.prompts = append(g.prompts, ids)
	g.nGen = append(g.nGen, maxTok)
	g.ps = append(g.ps, p)
	g.adds = append(g.adds, adds)
	g.longest = max(g.longest, adds)
}

// setAsideTurn readies slot for the next prompt of the conversation it
// holds, read with others: the last prompt's marks to host memory and the
// slot's row taken back from the batch, as beginSlot does before a
// prefill. The conversation stays. The slot is busy from now on.
func (e *Engine) setAsideTurn(slot, adds int) {
	t := time.Now()
	if qwen.MarksToHost(e.bk, e.slots, true) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
		t = time.Now()
	}
	qwen.Reclaim(e.bk, e.slots, slot)
	e.slotStats.add("reclaim", time.Since(t))
	e.slotBusy[slot] = true
	if e.slotStats != nil {
		e.slotStats.prefill += adds
	}
}

func (g *promptGroup) add(c *chatGen, ids []int32, maxTok int, p qwen.SampleParams) {
	g.replies = append(g.replies, c)
	g.prompts = append(g.prompts, ids)
	g.nGen = append(g.nGen, maxTok)
	g.ps = append(g.ps, p)
	g.longest = max(g.longest, len(ids))
}

// setAside readies slot for a prompt read with others: the last prompt's
// marks to host memory, the slot's row taken back from the batch, and the
// conversation it held dropped, as a prefill that shares nothing with it
// drops it. The slot is busy from now on: no later request takes it, and no
// room maker gives it up.
func (e *Engine) setAside(slot int, ids []int32) {
	t := time.Now()
	if qwen.MarksToHost(e.bk, e.slots, true) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
		t = time.Now()
	}
	qwen.Reclaim(e.bk, e.slots, slot)
	e.slotStats.add("reclaim", time.Since(t))
	e.slots[slot].Reset(e.bk)
	e.slotBusy[slot] = true
	if e.slotStats != nil {
		e.slotStats.prefill += len(ids)
	}
}

// beginGroup reads the group's prompts in one forward and joins each slot
// to its row, filling the replies BeginChats returned for them. A group of
// one is read as BeginLate reads it. With no room on the device each slot
// is freed and its request is ErrNoRoom, and beginGroup reports it.
func (e *Engine) beginGroup(g *promptGroup, rs []Reply, errs []error, at map[*chatGen]int) bool {
	if len(g.replies) == 0 {
		return false
	}
	sessions := make([]*qwen.Session, len(g.replies))
	for j, c := range g.replies {
		sessions[j] = e.slots[c.slot]
	}
	t := time.Now()
	gens, together, err := e.lateRowsOrNoRoom(sessions, g)
	if together && g.turn {
		e.slotStats.add("prefill turns together", time.Since(t))
		e.readTogether += len(sessions)
	} else if together {
		e.slotStats.add("prefill together", time.Since(t))
		e.readTogether += len(sessions)
	} else {
		e.slotStats.add("prefill", time.Since(t))
	}
	if err != nil {
		for _, c := range g.replies {
			e.slots[c.slot].Reset(e.bk)
			e.slotBusy[c.slot], e.slotFirst[c.slot], e.slotTokens[c.slot], e.slotPrompt[c.slot] = false, 0, 0, nil
		}
		if sw, ok := e.bk.(engine.Sweeper); ok {
			sweepAfterNoRoom(sw)
		}
		if together := len(g.replies) > 1; together && e.promptBudget() > 1 {
			e.promptHalvings++
			log.Printf("memdoorllm: no room on the device for %d prompts of up to %d tokens read together: %d tokens a forward from now on (MEMDOORLLM_PROMPT_ROWS_TOKENS)", len(g.replies), g.longest, e.promptBudget())
			// Read again after the next step, in smaller groups, not after a
			// reply ends: 18 short prompts after a burst of 40 long ones,
			// whose pools still held 8,640 MiB, waited 15–19 s for 500
			// tokens of the replies decoding (Inkling 2 Mini, RTX 5090).
			err = fmt.Errorf("%w: %w", ErrNoRoomUntilStep, err)
		}
	}
	for j, c := range g.replies {
		i := at[c]
		if err != nil {
			rs[i], errs[i] = nil, err
			continue
		}
		e.joinSlot(c.slot, len(g.prompts[j]))
		e.markBegun(c.slot)
		c.g = gens[j]
	}
	return err != nil
}

// lateRowsOrNoRoom begins the group's replies: together (BeginLateRows), or
// each as BeginLate begins it where they cannot be read together; ErrNoRoom
// when the device had no room.
func (e *Engine) lateRowsOrNoRoom(sessions []*qwen.Session, g *promptGroup) (gens []*qwen.Gen, together bool, err error) {
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		if !noRoom(r) {
			panic(r)
		}
		gens, together, err = nil, false, errors.Join(ErrNoRoom, errors.New(r.(string)))
	}()
	if len(sessions) > 1 && g.turn {
		if gens = qwen.BeginLateTurns(e.bk, e.ink2, sessions, g.prompts, g.nGen, g.ps); gens != nil {
			return gens, true, nil
		}
	} else if len(sessions) > 1 {
		if gens = qwen.BeginLateRows(e.bk, e.ink2, sessions, g.prompts, g.nGen, g.ps); gens != nil {
			return gens, true, nil
		}
	}
	gens = make([]*qwen.Gen, len(sessions))
	for j, s := range sessions {
		func() {
			if n := e.promptPieces(); n > 0 {
				chunk := s.PrefillChunk
				s.PrefillChunk = n // as beginSlot reads a prompt with nothing to step between
				defer func() { s.PrefillChunk = chunk }()
			}
			gens[j] = s.BeginLate(e.bk, g.prompts[j], g.nGen[j], g.ps[j])
		}()
	}
	return gens, false, nil
}
