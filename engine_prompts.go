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
	"github.com/guregodevo/memdoorllm/qwen35"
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
	if e.endToEnd() != nil {
		return e.Slots() > 1 && (promptRows() || promptRounds())
	}
	return e.ink2 != nil && e.fixedRowsOn() && envvar.Getenv("MEMDOORLLM_INKLING_PROMPT_ROWS") == "1"
}

// promptRounds is MEMDOORLLM_PROMPT_ROUNDS=1, opt-in until measured: on a
// model whose forward lays prompts end to end (Qwen4), the prompts waiting
// are read as llama.cpp's server reads them, a round of at most the budget
// (MEMDOORLLM_PROMPT_ROWS_TOKENS, 2,048) at each BeginChats, shared equally
// by its prompts, a step of the replies decoding between rounds. A prompt
// with more left than its share reads its share and goes back to the
// server's queue (ErrReadOn), and a prompt that arrives meanwhile shares the
// next round. Read whole, a prompt of 5,051 tokens that came a moment after
// another waited the other's 2.6 s read before its own (first tokens 2.58
// and 5.14 s; llama.cpp 3.7 and 3.7, RTX 3090, Qwen4-35B-A3B).
func promptRounds() bool { return envvar.Getenv("MEMDOORLLM_PROMPT_ROUNDS") == "1" }

// ErrReadOn is BeginChats' answer for a prompt read in part
// (MEMDOORLLM_PROMPT_ROUNDS): it goes back to the server's queue and is read
// on, from where it stopped, after the next step.
var ErrReadOn = fmt.Errorf("%w: a prompt read in part, read on", ErrNoRoomUntilStep)

// promptRows is MEMDOORLLM_PROMPT_ROWS=1, opt-in for a model on streams
// (Qwen4: slower on 8 agents, docs/performance.md finding 370): the prompts
// waiting are read in one forward (qwen35.Model.PrefillRows), their tokens
// end to end, and each reply's
// first token is its next step's. Read at each call.
func promptRows() bool { return envvar.Getenv("MEMDOORLLM_PROMPT_ROWS") == "1" }

// startsBeforeStep is how many of the requests BeginChats is given begin
// before the next step, the rest sent back to wait for it, as the server
// begins MEMDOORLLM_PREFILL_ALL requests a round when it reads them one at
// a time; 0 for no bound. A model reading prompts end to end only (Qwen4's
// streams): begun all at once, a burst of 40
// prompts of 1,213 tokens held 40 conversations' caches of their own
// before a step stacked them, the device ran out of room 17 to 51 times,
// and the burst fell from 1,257 to 1,142 tok/s (RTX 5090).
func (e *Engine) startsBeforeStep() int {
	if e.endToEnd() == nil {
		return 0
	}
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_PREFILL_ALL")); err == nil && n > 0 {
		return n
	}
	return max(defaultPrefillAll, 0)
}

// rowsPrefiller is the model that reads several prompts in one forward.
func (e *Engine) rowsPrefiller() qwen.RowsPrefiller {
	if m := e.endToEnd(); m != nil {
		return m
	}
	return e.ink2
}

// endToEnd is the model when it reads prompts together, their tokens end
// to end (qwen35.Model.ReadsEndToEnd: on streams), nil otherwise.
func (e *Engine) endToEnd() *qwen35.Model {
	if e.q35 != nil && e.q35.ReadsEndToEnd() {
		return e.q35
	}
	return nil
}

// promptRoom reports whether the device has room for a forward of n
// tokens of prompts read together, before it is taken (AGENTS.md rule 19).
// True for a model whose forward asks elsewhere (Inkling 2: stackRoom,
// roomToGoOn) and where the device does not say what is free.
func (e *Engine) promptRoom(n int) bool {
	m := e.endToEnd()
	return m == nil || deviceRoom(e.bk, m.PromptBytes(n))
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
	e.slotSessions()
	if len(e.others) > 0 {
		return e.beginGroups(qs, errs)
	}
	e.drainSteps()
	ids := make([][]int32, 0, len(qs))
	for i, q := range qs {
		if errs[i] == nil {
			ids = append(ids, q.ids)
		}
	}
	e.dropIdle(ids)
	return e.beginAll(qs, errs)
}

// beginAll is BeginChats with the prompts encoded (errs set for those that
// failed to) and the engine's lock held.
func (e *Engine) beginAll(qs []encodedChat, errs []error) ([]Reply, []error) {
	rs := make([]Reply, len(qs))
	var grp *promptGroup
	at := map[*chatGen]int{}
	if e.promptRowsOn() {
		grp = &promptGroup{budget: e.promptBudget(), endToEnd: e.endToEnd() != nil}
		if grp.endToEnd && promptRounds() {
			// Each prompt's share of the round: the budget over the
			// prompts given, as llama.cpp's equal split of a batch.
			n := 0
			for _, err := range errs {
				if err == nil {
					n++
				}
			}
			grp.share = max(grp.budget/max(n, 1), 1)
		}
		grp.flush = func() {
			noRoom := e.beginGroup(grp, rs, errs, at) || grp.noRoom
			*grp = promptGroup{budget: e.promptBudget(), endToEnd: grp.endToEnd, share: grp.share, flush: grp.flush, noRoom: noRoom}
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
	limit := e.startsBeforeStep()
	for i, q := range qs {
		e.promptsWaiting = max(waiting-i-1, 0)
		if errs[i] != nil {
			continue
		}
		if limit > 0 && i >= limit {
			errs[i] = fmt.Errorf("%w: %d prompts begin before a step (MEMDOORLLM_PREFILL_ALL)", ErrNoRoomUntilStep, limit)
			continue
		}
		if grp != nil {
			read := len(q.ids)
			if slot := e.pickSlot(q.ids); slot >= 0 {
				read, _ = e.leftToRead(slot, q.ids)
			}
			if grp.full(read) {
				grp.flush()
			}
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
	flush  func() // reads the prompts set aside and empties the group
	noRoom bool   // a group read before found no room
	budget int
	// endToEnd: the forward lays the prompts' tokens end to end, none
	// padded (Qwen4), so the budget counts their sum.
	endToEnd bool
	longest  int  // the most tokens a prompt set aside has left to read
	on       bool // the prompts go on with the conversations their slots hold
	inPlace  bool // and are read where their keys and values are (readsInPlace)
	replies  []*chatGen
	prompts  [][]int32
	nGen     []int
	ps       []qwen.SampleParams
	// share is each prompt's tokens a round (MEMDOORLLM_PROMPT_ROUNDS), 0
	// for whole prompts; take is what each prompt set aside reads.
	share int
	take  []int
}

// slice is the tokens a prompt of read left to read reads with the group.
func (g *promptGroup) slice(read int) int {
	if g.share > 0 {
		return min(read, g.share)
	}
	return read
}

// tokens is the tokens of the prompts set aside, not read yet; 0 for nil.
func (g *promptGroup) tokens() int {
	if g == nil {
		return 0
	}
	n := 0
	if g.share > 0 {
		for _, t := range g.take {
			n += t
		}
		return n
	}
	for _, p := range g.prompts {
		n += len(p)
	}
	return n
}

// full reports whether a prompt of n tokens would pass the group's budget,
// every prompt padded to the longest.
func (g *promptGroup) full(n int) bool {
	if g.endToEnd {
		return len(g.replies) > 0 && g.tokens()+n > g.budget
	}
	return len(g.replies) > 0 && (len(g.replies)+1)*max(g.longest, n) > g.budget
}

// takes reports whether the prompt for slot is read with the group: a
// conversation that begins (the slot holds another, or none, and nothing
// marked is shared with any slot), on the device, within the budget.
func (g *promptGroup) takes(e *Engine, slot int, ids []int32, maxTok int) bool {
	why := g.refuses(e, slot, ids, maxTok)
	if why != "" {
		e.slotStats.add("rows refused: "+why, 0)
	}
	return why == ""
}

// refuses is why takes refuses the prompt for slot, "" when it takes it:
// counted with MEMDOORLLM_BATCH_STATS=1.
func (g *promptGroup) refuses(e *Engine, slot int, ids []int32, maxTok int) string {
	read, on := e.leftToRead(slot, ids)
	whole := read
	read = g.slice(read)
	if len(ids) < 3 || maxTok < 1 || read > g.budget || g.full(read) || e.slots[slot].Parked() {
		return "short, no reply, past the budget, the group full or parked"
	}
	if m := e.endToEnd(); m != nil && m.KeysBudget() > 0 && len(ids)-1 > m.KeysBudget() && !qwen35.PromptKeysOnDevice(e.bk) {
		return "past the indexers' budget" // past the indexer's budget PrefillRows reads nothing, and the whole group is read one at a time
	}
	if g.endToEnd && g.share == 0 && 2*whole > g.budget {
		// A prompt that leaves no room for a second is read as one is read
		// alone (beginSlot): set aside, each of a burst of 40 prompts of
		// 1,213 tokens was a group of one, its slot taken back from the
		// batch first, and 17 to 51 of them found no room on the device
		// (Qwen4-35B-A3B, RTX 5090: first token p50 2.9 s to 4.1 s).
		return "no room for a second"
	}
	if !e.promptRoom(g.tokens() + read) {
		return "no room on the device" // read after the group, alone, where a prompt asks for its own room
	}
	if len(g.replies) > 0 && g.on != on && !g.endToEnd {
		return "padded to the longest" // padded to the longest: whole prompts and what is left of others are not read together
	}
	if len(g.replies) > 0 && on && g.inPlace != e.readsInPlace(slot) {
		return "in place and not" // one forward reads on the batch's cells, or on caches of their own
	}
	if on {
		if e.readInPart(slot) {
			return "" // its caches are its own, no copy out of the batch: the forward's room is promptRoom's
		}
		if !e.roomToGoOn(g, slot, len(ids)) {
			return "no room to go on"
		}
		return ""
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
			return "a shared prefix" // a prefix the prefill reads from, or marks
		}
	}
	return ""
}

// add sets a prompt aside, read of its tokens left to read; on is whether
// it goes on with the conversation its slot holds (leftToRead).
func (g *promptGroup) add(c *chatGen, ids []int32, maxTok int, p qwen.SampleParams, read int, on bool) {
	g.replies = append(g.replies, c)
	g.prompts = append(g.prompts, ids)
	g.nGen = append(g.nGen, maxTok)
	g.ps = append(g.ps, p)
	g.take = append(g.take, g.slice(read))
	g.longest = max(g.longest, read)
	g.on = on
}

// readOn is MEMDOORLLM_INKLING_READ_ON=0 to turn off reading together the
// prompts that go on with the conversations their slots hold.
func readOn() bool { return envvar.Getenv("MEMDOORLLM_INKLING_READ_ON") != "0" }

// leftToRead is the tokens of ids a forward reads on slot, and whether the
// prompt goes on with the conversation the slot holds: it begins with that
// conversation's prompt (its reply comes back in the template's form, so
// the caches are cut back to the prompt's end first). Such prompts are read
// together after what their slots hold (qwen.BeginLateRows), as vLLM reads
// the chunks of every waiting prompt in one step: 8 agents' next turns, 108
// tokens each after 766 held, were read one at a time, 62 ms each with the
// other replies waiting.
func (e *Engine) leftToRead(slot int, ids []int32) (int, bool) {
	s := e.slots[slot]
	if s == nil || !readOn() || s.Parked() || len(s.IDs) == 0 {
		return len(ids), false
	}
	n := sharedPrefix(s.IDs, ids)
	if e.readInPart(slot) && n == len(s.IDs) && n <= len(ids)-2 {
		// A prompt read in part (ErrReadOn) goes on at the end of what it
		// read, its caches' own end: no mark is brought back, however
		// short.
		return len(ids) - n, true
	}
	if n < qwen.MarkMinTokens() || n > len(ids)-2 || !e.sameConversation(slot, n) {
		return len(ids), false
	}
	return len(ids) - n + 2, true // from the mark below where they part
}

// readInPart reports whether slot holds a first prompt read in part
// (ErrReadOn): its first token just past what it holds (beginGroup).
func (e *Engine) readInPart(slot int) bool {
	s := e.slots[slot]
	return s != nil && len(s.IDs) > 0 && e.slotFirst[slot] == len(s.IDs)+1
}

// roomToGoOn reports whether the device has room to read a prompt of n
// tokens that goes on, with the group's: its conversation is copied out of
// the batch's cells, and the forward then holds every conversation of the
// group joined to its new tokens beside what it had. Without the check, 8
// agents after the bursts (27.7 GB in use) found no room in the forward:
// the conversations were dropped and read again whole, 345 tok/s against
// 411 read one at a time (Inkling 2 Mini, RTX 5090). True where the device
// does not say what is free.
func (e *Engine) roomToGoOn(g *promptGroup, slot, n int) bool {
	if m := e.endToEnd(); m != nil {
		// Its conversation copied out of the batch's stacks, beside the
		// group's forward.
		return deviceRoom(e.bk, int64(n)*m.Desc.TokenBytes()+m.PromptBytes(g.tokens()+n))
	}
	if e.ink2 == nil || e.readsInPlace(slot) {
		return true // read where its keys and values are: nothing is copied
	}
	return deviceRoom(e.bk, e.ink2.CacheBytes(n)+e.ink2.CacheBytes(n+g.tokens()))
}

// goOn readies slot for a prompt that goes on with its conversation, read
// with others: the last prompt's marks to host memory and the slot's row
// taken back from the batch, its conversation kept. The slot is busy from
// now on.
func (e *Engine) goOn(slot, read int) {
	t := time.Now()
	if qwen.MarksToHost(e.bk, e.slots, true) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
		t = time.Now()
	}
	if e.moveRowsOn() {
		e.settleStep(slot) // as beginSlot: the step in flight taken in, the row out of the stacks
		e.slotStats.add("settle", time.Since(t))
	} else if !e.readsInPlace(slot) {
		e.reclaimSlot(slot)
		e.slotStats.add("reclaim", time.Since(t))
	}
	e.slotBusy[slot] = true
	if e.slotStats != nil {
		e.slotStats.prefill += read
	}
}

// readsInPlace reports whether slot's conversation is read on where its
// keys and values are, a row parked in the batch's cells: nothing is taken
// back from the batch or copied (inkling2.Model.ReadsInPlace).
func (e *Engine) readsInPlace(slot int) bool {
	s := e.slots[slot]
	return e.ink2 != nil && s != nil && e.ink2.ReadsInPlace(s.Caches)
}

// dropEnded is off with MEMDOORLLM_INKLING_DROP_ENDED=0: a conversation
// whose reply ended at the batch's last step is then taken back from the
// batch before a prompt that shares nothing with it is read, as before.
var dropEnded = envvar.Getenv("MEMDOORLLM_INKLING_DROP_ENDED") != "0"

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
	if pk, ok := e.slotDecoder.(rowParker); ok && (pk.DropParked(e.slots[slot].Caches) ||
		(dropEnded && pk.Park(e.slots[slot].Caches) && pk.DropParked(e.slots[slot].Caches))) {
		// Parked in the batch's cells and dropped below: its blocks are
		// freed where they are, nothing copied out first. A reply that
		// ended at the batch's last step is still a row of it, parked by
		// no step since: it is parked here first. Taken back instead,
		// each of 39 conversations of a burst of 40 was copied out of
		// the cells, 8.9 ms each, for a prompt that shares nothing with
		// it (finding 281).
		e.slotStats.add("drop parked", time.Since(t))
	} else if e.moveRowsOn() {
		e.settleStep(slot) // as beginSlot: the step in flight taken in, the row out of the stacks
		e.slotStats.add("settle", time.Since(t))
	} else {
		e.reclaimSlot(slot)
		e.slotStats.add("reclaim", time.Since(t))
	}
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
	if together {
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
		if gens[j] == nil {
			// Read in part: the slot holds the prompt so far, free for the
			// request's return. A first prompt keeps its slot as the same
			// conversation (sameConversation) by a first token just past
			// what is read, its own length again once read whole.
			read := len(e.slots[c.slot].IDs)
			if e.slotFirst[c.slot] == len(g.prompts[j]) {
				e.slotFirst[c.slot] = read + 1
			}
			e.slotBusy[c.slot], e.slotTokens[c.slot], e.slotPrompt[c.slot] = false, 0, nil
			rs[i], errs[i] = nil, fmt.Errorf("%w: %d of %d tokens", ErrReadOn, read, len(g.prompts[j]))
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
	if g.share > 0 {
		if gens = qwen.ReadLateRows(e.bk, e.rowsPrefiller(), sessions, g.prompts, g.nGen, g.ps, g.take); gens != nil {
			return gens, true, nil
		}
	} else if len(sessions) > 1 || e.readsInPlace(g.replies[0].slot) {
		if gens = qwen.BeginLateRows(e.bk, e.rowsPrefiller(), sessions, g.prompts, g.nGen, g.ps); gens != nil {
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
