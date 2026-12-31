package llm

import (
	"errors"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"log"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
)

// parallel is how many replies a server decodes together (MEMDOORLLM_PARALLEL).
// 1, the default, decodes one at a time, as before.
var parallel = envInt("MEMDOORLLM_PARALLEL", 1)

// fixedRows (MEMDOORLLM_FIXED_ROWS=1) decodes every slot as a row of its own,
// held while the slot has no reply: a reply that ends leaves its row in
// place, and a new one is written into its slot's row after its prefill.
// The batch's stacks and its recorded step then stay while replies come
// and go, where otherwise each change takes every row back, stacks them
// again and records the step again. Off, the batch is the replies, as before.
// Qwen3.5, and Inkling 2 on pooled rows (fixedRowsOn).
var fixedRows = envvar.Getenv("MEMDOORLLM_FIXED_ROWS") == "1"

// prefillSlice (MEMDOORLLM_PREFILL_SLICE=N, on fixed rows) reads a prompt N
// tokens at a time and decodes a step of the running replies between the
// slices: a prompt of the 27B stopped every stream for its ~400 ms on an
// RTX 5090, 0.54 s at an arrival against vLLM's 0.17, which reads prompt
// chunks in the forwards that decode (r61). Fixed rows keep the batch's
// stacks and its recorded step while a slot is prefilled, which is what a
// step between slices needs; moving rows keep them when the slot is no row
// of the batch (keepsStepFor), and there N caps the chunk the backend
// chose. On moving rows it is on, at movingSlice tokens, with nothing set;
// on fixed rows it is asked for. 0: the prompt in one piece.
var prefillSlice = envInt("MEMDOORLLM_PREFILL_SLICE", -1)

// movingSlice is the slice on moving rows when MEMDOORLLM_PREFILL_SLICE is not
// set: of the sizes measured (384 to 1,024, finding 128) the one that left
// the fewest stops of 0.3 s at an arrival on an RTX 5090.
const movingSlice = 512

// sliceTokens is the slice a prompt is read in on moving rows, 0 for one
// piece.
func sliceTokens() int {
	if prefillSlice < 0 {
		return movingSlice
	}
	return prefillSlice
}

// slicesOn: on moving rows a prompt is read in slices of at most
// prefillSlice tokens with a step of the replies decoding between them.
func (e *Engine) slicesOn() bool {
	return sliceTokens() > 0 && e.deltaRows() && e.moveRowsOn()
}

// PromptsWaiting tells the engine how many prompts wait behind the one the
// server begins next. With any, the prompt is read in one piece: 20 prompts
// at once read in slices gave the replies begun 3 steps a prompt, at 1 to
// 19 rows, and the last prompt its first token 1.2 s later (a burst of 20 of
// the 27B 710–723 → 676–677 tok/s, RTX 5090, 2026-12-05).
func (e *Engine) PromptsWaiting(n int) {
	for _, g := range e.groups() {
		g.promptsWaiting = n
	}
}

// keepsStepFor: the batch's recorded step stays while slot reads a prompt
// in slices (slicesOn), so that a step between two slices is the step
// replayed, ~20 ms at 20 rows of the 27B, not a step run plain and recorded
// again, ~120 ms (finding 113: the first token 0.12 s later, a burst 4.5%
// lower). Only when no other prompt waits, slot is no row of the batch,
// none of its caches is a row of a stack, and the replies of the last step
// would replay it (replaysBetween); else the step is settled as before and
// the prompt read in one piece.
func (e *Engine) keepsStepFor(slot int) bool {
	return e.slicesOn() && e.promptsWaiting == 0 && e.slotStep != nil && !slices.Contains(e.slotStep, slot) &&
		!e.slots[slot].Lent() && e.replaysBetween() != nil
}

// repliesBetween is the replies a step beside a prompt decodes: the replies
// of the last StepChats that are not finished. ok is false when one of them
// is done and not finished: its row is in the batch's stacks until the
// server finishes it, and a step of the others alone rebuilt the stacks
// without it ("a reused slot's row read past a stack rebuilt smaller between
// slices", finding 113). False too when another reply has begun since that
// step.
func (e *Engine) repliesBetween() (live []Reply, gens []*qwen.Gen, ok bool) {
	for _, r := range e.stepReplies {
		c, isChat := r.(*chatGen)
		if !isChat {
			return nil, nil, false
		}
		if !e.slotBusy[c.slot] {
			continue // finished since the last step
		}
		if r.Done() {
			return nil, nil, false
		}
		live, gens = append(live, r), append(gens, c.g)
	}
	busy := 0
	for i, b := range e.slotBusy {
		if b && !e.isPaused(i) {
			busy++
		}
	}
	if busy != len(live) {
		// A reply begun since the last step has not decoded with the
		// others: the batch changes at the next step whatever is done now,
		// and a step recorded for these rows is recorded for nothing (the
		// last prompt of a burst of 20: its first token 0.2 s later, the
		// burst 1.8% lower, RTX 5090, the 27B, 2026-12-05).
		return nil, nil, false
	}
	return live, gens, len(live) > 0
}

// replaysBetween is the replies a step between two slices decodes, nil for
// no step: repliesBetween, when their step is the recorded one run again. A
// step that stacks rows or records asks the device for memory in the middle
// of a prompt: with none, the batch was left half moved, the prompt put
// back in the queue as if it had found no room itself, and the next step
// read freed tensors (8 agents of the 27B, a SIGSEGV in the join's layout,
// 2026-12-05).
func (e *Engine) replaysBetween() []Reply {
	live, gens, ok := e.repliesBetween()
	st, isStepper := e.slotDecoder.(qwen.BatchStepper)
	if !ok || !isStepper || !qwen.WouldReplay(st, gens) {
		return nil
	}
	return live
}

// recordBeforeSlices runs the batch's next steps, two at most, until its
// step is recorded, before slot reads a prompt in slices: a reply that
// joined or ended just before leaves the batch with no recorded step for a
// step or two, and a prompt that came then was read in one piece (with
// arrivals 1.5 s apart, give or take 0.6 s, 0.7 to 1.45 of the 5.5 stops of
// 0.3 s a stream saw stayed, RTX 5090, the 27B, 2026-12-05). They are the
// steps StepChats was to run next, run before the prompt takes any memory;
// a failure in one is a step's. It reports whether a step ran.
func (e *Engine) recordBeforeSlices(slot int) (ran bool) {
	if !e.slicesOn() || e.promptsWaiting > 0 || e.slots[slot].Lent() {
		return false
	}
	st, isStepper := e.slotDecoder.(qwen.BatchStepper)
	if !isStepper {
		return false
	}
	defer func() {
		if r := recover(); r != nil {
			panic(fmt.Sprintf("llm: a step before a prompt's slices failed: %v", r))
		}
	}()
	for i := 0; i < 2; i++ {
		live, gens, ok := e.repliesBetween()
		if !ok || qwen.WouldReplay(st, gens) {
			return ran
		}
		for _, r := range live {
			if r.(*chatGen).slot == slot {
				return ran
			}
		}
		e.stepChats(live)
		e.drainSteps()
		ran = true
	}
	return ran
}

// stepBetween decodes one token of the replies of the last StepChats that
// are not done, between two slices of a prompt (prefillSlice). On moving
// rows only a step that replays (replaysBetween), and a failure in it is the
// batch's, not the prompt's: it goes up as a step's failure does, to the
// reset of every session.
func (e *Engine) stepBetween() {
	e.stepBetweenOwn()
	for _, g := range e.groups() {
		if g != e && g.slotDecoder != nil {
			g.stepBetweenOwn() // the other groups' replies are no part of this prompt
		}
	}
}

// stepBetweenOwn is stepBetween of this row group's replies.
func (e *Engine) stepBetweenOwn() {
	var live []Reply
	if e.fixedRowsOn() {
		byslot := make([]*qwen.Gen, len(e.slots))
		for _, r := range e.stepReplies {
			if !r.Done() {
				live = append(live, r)
				byslot[r.(*chatGen).slot] = r.(*chatGen).g
			}
		}
		// Only a step that replays, as on moving rows (replaysBetween): one
		// that stacks rows or records would pool every row again, the
		// conversation whose prompt is being read among them, half read
		// and its row taken back. A burst's second prompt, read in slices
		// after one plain step: a nil pointer in the pool the first
		// conversation was lent to, every reply failed (RTX 5090, the 27B,
		// 20 prompts of 3,000 tokens, 2026-12-07).
		rows := e.rowsInUse()
		if rs, ok := e.slotDecoder.(qwen.RowStepper); !rowsBetweenAny && (!ok || !qwen.RowsWouldReplay(rs, rows, byslot[:len(rows)])) {
			return
		}
	} else {
		live = e.replaysBetween()
		defer func() {
			if r := recover(); r != nil {
				panic(fmt.Sprintf("llm: a step between a prompt's slices failed: %v", r))
			}
		}()
	}
	if len(live) == 0 {
		return
	}
	t := time.Now()
	e.between = true
	defer func() { e.between = false }()
	e.stepChats(live)
	// A step launched ahead (engine.GPUPipe) is collected before the prompt
	// goes on: nothing but StepChats runs beside a step in flight.
	e.drainSteps()
	e.stepsBetween += time.Since(t)
}

// rowsBetweenAny is MEMDOORLLM_ROWS_BETWEEN_ANY=1: on rows in place any step
// runs between a prompt's slices, as before the check in stepBetween.
var rowsBetweenAny = envvar.Getenv("MEMDOORLLM_ROWS_BETWEEN_ANY") == "1"

// beginLate (MEMDOORLLM_BEGIN_LATE=1) leaves a prompt's last token to the next
// batched step on moving rows too, as fixed rows do: a prompt read its
// last token in a forward of its own, ~20 ms of a 27B prompt on an
// RTX 5090 (r59: 3.7 ms to build and ~15 to compute), every weight read
// for one token. The reply's first token then comes with the step.
var beginLate = envvar.Getenv("MEMDOORLLM_BEGIN_LATE") == "1"

// residentLogger is a backend that prints what its buffers hold
// (ggml with MEMDOORLLM_GGML_MEMLOG=1).
type residentLogger interface{ LogResident(after string) }

// ErrNoSlot is BeginChat's answer when every slot holds a reply.
var ErrNoSlot = errors.New("llm: every slot holds a reply")

// tokensHeld is what the busy slots hold against tokenBudget.
func (e *Engine) tokensHeld() int {
	n, _ := e.held()
	return n
}

// held is the tokens the busy slots hold against tokenBudget, and the
// replies they are.
func (e *Engine) held() (tokens, replies int) {
	for _, g := range e.groups() {
		t, r := g.ownHeld()
		tokens, replies = tokens+t, replies+r
	}
	return tokens, replies
}

// ownHeld is held of this row group alone.
func (e *Engine) ownHeld() (tokens, replies int) {
	for i, busy := range e.slotBusy {
		if busy {
			tokens, replies = tokens+e.slotTokens[i], replies+1
		}
	}
	return tokens, replies
}

// ErrNoRoom is BeginChat's answer when a prompt's prefill found no room on
// the device. Only that prompt's slot is dropped: the replies decoding keep
// their rows, and the prompt can begin again once one of them ends. Four
// coder conversations of ~19k tokens on an RTX 5090: one prefill out of
// room failed the three replies decoding beside it as well (#141).
var ErrNoRoom = errors.New("llm: no room on the device for this prompt")

// ErrNoRoomUntilStep is ErrNoRoom for a prompt that has room once the next
// step pools the conversations begun (Engine.stackRoom): the server
// begins it after that step, not after a reply ends.
var ErrNoRoomUntilStep = fmt.Errorf("%w until the next step", ErrNoRoom)

// ErrTooLong is a prompt the device cannot hold even alone, by the token
// budget: sent again it finds no more room.
var ErrTooLong = errors.New("llm: the prompt is longer than this device holds")

// A Reply is a chat reply in progress: BeginChat makes one, StepChats
// advances it a token, FinishChat ends it.
type Reply interface{ Done() bool }

// chatGen is the Engine's Reply: a generation on one slot's session.
type chatGen struct {
	grp    *Engine // the row group holding its slot (nil: the engine's own)
	slot   int
	g      *qwen.Gen
	opened bool // the prompt ended inside the think block
	order  int  // the replies' order of arrival
	// onBudget is Options.OnBudget.
	onBudget func(int)
	// onPaused is Options.OnPaused.
	onPaused func()
}

func (c *chatGen) Done() bool { return c.g.Done() }

// deltaRows is whether the model decodes its replies together on a
// qwen35.BatchDecoder: Qwen3.5's family, and Qwen4, made of its layers.
func (e *Engine) deltaRows() bool { return e.q35 != nil }

// Slots is how many replies StepChats decodes together: MEMDOORLLM_PARALLEL on a
// Qwen3.5 text model or on Inkling 2, whose batch decoders read the weights
// once for every reply; 1 on any other model, and with MEMDOORLLM_PARALLEL unset.
func (e *Engine) Slots() int {
	if parallel < 2 || (!e.deltaRows() && e.ink2 == nil) {
		return 1
	}
	return parallel
}

// slotDecoder is the model's batch decoder (qwen35.BatchDecoder,
// inkling2.BatchDecoder): one decode step of every reply in one forward.
type slotDecoder interface {
	qwen.BatchStepper
	// Settle ends the batch's recorded step, the caches set at their
	// lengths; Drop ends it for caches about to be dropped.
	Settle()
	Drop()
	// Ran is how the last Step ran: "replay", "record" or "plain".
	Ran() string
}

// rowParker is a batch decoder that keeps an ended reply's row where it is
// (inkling2.BatchDecoder on cells), false when it cannot.
type rowParker interface {
	Park(caches []qwen.LayerCache) bool
	// DropParked frees a parked conversation's blocks, its caches left
	// empty; false when it is not parked.
	DropParked(caches []qwen.LayerCache) bool
}

// KVBlocks is the key/value store's blocks in use and in all, as vLLM
// counts its KV cache (vllm:kv_cache_usage_perc): 0, 0 on a decoder that
// keeps no paged store. Called on the engine's thread.
func (e *Engine) KVBlocks() (used, total int) {
	if c, ok := e.slotDecoder.(interface{ Cells() (int, int) }); ok {
		used, total = c.Cells()
	}
	for _, g := range e.others {
		u, t := g.KVBlocks()
		used, total = used+u, total+t
	}
	return used, total
}

// drainSteps collects the batched step launched ahead, if any
// (qwen.DrainSteps, engine.GPUPipe): every entry to the engine but
// StepChats calls it under mlxComputeMu, before it reads or changes a
// session, a row or a cache.
func (e *Engine) drainSteps() {
	if e.slotDecoder != nil {
		qwen.DrainSteps(e.bk, e.slotDecoder)
	}
}

// fixedRowsOn is whether the slots decode as fixed rows (MEMDOORLLM_FIXED_ROWS):
// on a Qwen3.5 model, and on Inkling 2 when its rows are pooled
// (MEMDOORLLM_INKLING_ROWS=1 on ggml). Inkling 2's per-conversation batch holds
// no row, and decodes as with MEMDOORLLM_FIXED_ROWS unset.
func (e *Engine) fixedRowsOn() bool {
	return fixedRows && !e.rowsApart && !e.inCells && (e.deltaRows() || (e.ink2 != nil && e.ink2.PoolsRows()))
}

// placeRows decides, before slot reads a prompt that with its reply holds
// need tokens, whether the Qwen3.5 rows stay in place. In place, each row
// stacked has room in the pools of keys and values for the longest
// conversation and the pools' spare, and a conversation that waits keeps
// its row: nothing is given up for room (giveUpWaiting). So the rows stay
// in place while rows x (longest + spare) tokens fit rowsInPlaceTokens;
// past it the replies decode on moving rows, which hold a request back and
// move the conversations that wait to host memory. 20 prompts of 4,000
// tokens failed every reply on rows in place, and 20 of 3,000 ran (RTX
// 5090, the 27B, 2026-12-07, finding 157).
//
// The rows change place only while no reply decodes: every row then goes
// back to its conversation (settleSlots) with nothing reading the stacks.
// A prompt that needs the other place while replies decode gets ErrNoRoom
// and waits for them, as one the token budget holds back. Called under
// mlxComputeMu, nothing in flight.
func (e *Engine) placeRows(slot, need int) error {
	if !fixedRows || e.inCells || !e.deltaRows() || rowsInPlaceTokens <= 0 {
		return nil
	}
	hi, longest := slot+1, need
	for i, s := range e.slots {
		if i == slot || s == nil || s.Parked() || (!e.slotBusy[i] && len(s.IDs) == 0) {
			continue
		}
		hi = max(hi, i+1)
		longest = max(longest, len(s.IDs), e.slotTokens[i])
	}
	rows := len(e.slots)
	if rowsInUse {
		rows = min(rows, (hi+e.promptsWaiting+3)/4*4)
	}
	spare := qwen35.PoolSpare()
	if e.spareInPlace {
		spare = 2048
	}
	apart := rows*(longest+spare) > rowsInPlaceTokens
	if apart == e.rowsApart {
		return nil
	}
	if e.tokensHeld() > 0 {
		if !apart {
			return nil // they fit in place again: once no reply decodes
		}
		return fmt.Errorf("%w: %d rows of up to %d tokens pass the %d held as rows in place, and replies decode", ErrNoRoom, rows, longest, rowsInPlaceTokens)
	}
	e.settleSlots()
	e.rowsApart = apart
	if !apart {
		// Back in place, the conversations that wait are dropped, and read
		// again at their next call: each holds caches of its own, and the
		// first step would stack them beside the pools it makes. 12 such
		// conversations held 4.1 GB, the pools of 20 rows took 4.0 GB and
		// the step 3.25 GB: no room on a 32 GB card, and a SIGSEGV in the
		// next prompt (RTX 5090, the 27B, 2026-12-07).
		for i, o := range e.slots {
			if i != slot && o != nil && o != e.startsFrom && !e.slotBusy[i] && o.Caches != nil && !o.Parked() {
				o.Reset(e.bk)
			}
		}
	}
	if e.spareInPlace {
		// The spare the engine gave the pools in place is theirs alone.
		if apart {
			os.Unsetenv("MEMDOORLLM_POOL_SPARE")
		} else {
			os.Setenv("MEMDOORLLM_POOL_SPARE", "2048")
		}
	}
	if e.slotStats != nil {
		log.Printf("rows in place: %v (%d rows of up to %d tokens and %d to spare, %d held in place)", !apart, rows, longest, spare, rowsInPlaceTokens)
	}
	return nil
}

// padForSlots turns padded cache reads on when replies decode together
// (MEMDOORLLM_GGML_PADDECODE=1 for the process): a batched step, plain or
// recorded, then reads every cache padded to the recorded step's bucket, as
// a reply decoded alone with replay does, and greedy replies decoded
// together are the replies decoded alone. Exact reads round a few logits
// differently and can flip a near tie. MEMDOORLLM_PARALLEL unset leaves the
// reads as they were.
func (e *Engine) padForSlots() {
	if e.Slots() > 1 && envvar.Getenv("MEMDOORLLM_GGML_PADDECODE") == "" {
		os.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	}
}

// slotSessions makes the slots' sessions once. Slot 0 is the main session,
// so a server that decoded one reply at a time before keeps its prefix.
func (e *Engine) slotSessions() {
	if e.slots != nil {
		return
	}
	n := e.Slots()
	e.splitGroups(n)
	if e.groupSlots > 0 {
		n = e.groupSlots
	}
	e.slots = make([]*qwen.Session, n)
	e.slotBusy = make([]bool, n)
	e.slotTokens = make([]int, n)
	e.slotUsed = make([]int, n)
	e.slotFirst = make([]int, n)
	e.slotPrompt = make([][]int32, n)
	e.beginning = -1
	if rm, ok := e.bk.(engine.RoomMaker); ok && e.lead == nil {
		rm.OnNoRoom(e.giveUpWaiting)
		if rc, ok := e.bk.(engine.RoomCounter); ok {
			rc.OnRoomCount(e.waitingHeld)
		}
		if len(e.others) > 0 {
			rm.OnNoRoom(e.giveUpAny)
		}
		resolveParkBudget()
	}
	newSession := e.newSlotSession()
	e.slots[0] = e.session
	if e.ink2 != nil && (e.vision != nil || e.session.Speculator != nil) {
		// Inkling 2's main session is no slot when it reads pictures, which
		// a batch does not (a request with one is served alone, on the main
		// session, between the batch's steps), or when it speculates with
		// the draft head, whose cache a batched step does not feed.
		e.slots[0] = newSession()
	}
	for i := 1; i < n; i++ {
		e.slots[i] = newSession()
	}
	if e.ink2 != nil {
		e.slotDecoder = e.ink2.NewBatchDecoder()
	} else {
		bd := e.q35.NewBatchDecoder()
		bd.Rows = n
		e.slotDecoder = bd
	}
	if e.fixedRowsOn() && e.deltaRows() && envvar.Getenv("MEMDOORLLM_POOL_SPARE") == "" {
		// A pool with room for a few more turns: a reply that joins a
		// pool with no room for it stacks every row again. Inkling 2's
		// full visits are rings on fixed rows, which a reply joins at any
		// step: their spare stays the default, 32 KiB a slot a row of
		// Inkling 2 Mini.
		os.Setenv("MEMDOORLLM_POOL_SPARE", "2048")
		e.spareInPlace = true
	}
	e.slotStats = newBatchStats()
}

// newSlotSession is how a slot's session is made: Inkling 2's without the
// draft head, whose cache a batched step does not feed.
func (e *Engine) newSlotSession() func() *qwen.Session {
	if e.ink2 != nil {
		return e.ink2.NewBatchSession
	}
	return e.q35.NewSession
}

// settleSlots ends the batch's recorded step and takes back the rows the
// slots lent to it: before a slot is used alone or the batch changes.
func (e *Engine) settleSlots() {
	e.slotDecoder.Settle()
	if f, ok := e.slotDecoder.(interface{ Forget() }); ok {
		f.Forget() // the steps kept run on the stacks the rows leave
	}
	qwen.Release(e.bk, e.slots)
	e.slotStep, e.rowOrder = nil, nil
	e.rowsHeld = 0
}

// moveRowsOn: rows stay in the batch's stacks across a change of the batch
// (engine.MoveRows, Qwen3.5 without fixed rows): the next step builds its
// stacks from the old ones, and only a reply that ends takes its row back.
func (e *Engine) moveRowsOn() bool {
	return engine.MoveRows && e.ink2 == nil && !e.fixedRowsOn()
}

// settleStep ends the batch's recorded step and takes back slot's rows
// alone (moveRowsOn): the other rows stay in the stacks. slot -1 takes
// none back.
func (e *Engine) settleStep(slot int) {
	e.slotDecoder.Settle()
	if slot >= 0 {
		qwen.Reclaim(e.bk, e.slots, slot)
		if f, ok := e.bk.(interface{ FlushOwned() }); ok {
			f.FlushOwned() // the row's copies run before the stacks change
		}
	}
	e.slotStep = nil
}

// restackSlots takes every row back from the batch and frees the old
// stacks, for the next step to stack the rows again (fixed rows: a reply
// that could not join, or a pool with no room left). The next step's pool
// is made while the rows' copies are held; the old pool held too ran a
// 6-slot 27B out of a 48 GB card.
func (e *Engine) restackSlots(why string) {
	e.restacks++
	if e.slotStats != nil {
		// With MEMDOORLLM_BATCH_STATS=1: why, at once. A restack of many rows can
		// run out of memory before the stats' next line.
		busy := 0
		for _, b := range e.slotBusy {
			if b {
				busy++
			}
		}
		log.Printf("fixed rows: every row taken back and stacked again: %s (%d of %d slots busy)", why, busy, len(e.slots))
	}
	e.settleSlots()
	if sw, ok := e.bk.(engine.Sweeper); ok {
		sw.Sweep()
	}
}

// growPools gives the batch's pools of keys and values room for what
// every slot's reply reaches (qwen.GrowPools), the recorded step ended
// first: the rows stay in the stacks. A pool was sized for the replies
// known when it was made, and a later, longer one filled it mid-reply:
// every row was then taken back and stacked again, which 20 rows of the
// 27B had no memory for (r64). On a backend whose pools do not grow the
// rows are stacked again, as before.
func (e *Engine) growPools() {
	e.slotDecoder.Settle()
	if e.deltaRows() && qwen.GrowPools(e.slots, qwen35.PoolSpare()) {
		e.poolGrows++
		return
	}
	e.restackSlots(qwen.PoolFullAt(e.slots))
}

// pickSlot is the free slot for a prompt, -1 when every slot is busy: the
// slot that holds its conversation (sameConversation), the one sharing the
// longest prefix; else an empty slot; else the least recently used. An
// agent's next call lands on the slot that holds its conversation, and a
// new conversation leaves the others' slots alone: taking the free slot
// with the longest shared prefix, 8 agents with one system prompt of 8,004
// tokens wrote over each other's conversations, 12 of 20 slots empty, and
// read 442k prompt tokens in 300 s where their own slots would have read
// ~100k (RTX 5090, the 27B, 2026-12-05). The least recently used among
// equals; with engine.RowPrefix on fixed rows the first among equals: the
// replies stay in the first slots, which are the ones a step computes.
func (e *Engine) pickSlot(ids []int32) int {
	firstSlots := (engine.RowPrefix > 0 || (e.ink2 != nil && e.rowsInUseOn())) && e.fixedRowsOn()
	older := func(i, than int) bool { return than < 0 || (!firstSlots && e.slotUsed[i] < e.slotUsed[than]) }
	same, sameLen, empty, other := -1, -1, -1, -1
	for i, s := range e.slots {
		if e.slotBusy[i] {
			continue
		}
		n := sharedPrefix(s.IDs, ids)
		switch {
		case e.sameConversation(i, n):
			if n > sameLen || (n == sameLen && older(i, same)) {
				same, sameLen = i, n
			}
		case len(s.IDs) == 0:
			if older(i, empty) {
				empty = i
			}
		case older(i, other):
			other = i
		}
	}
	switch {
	case same >= 0:
		return same
	case empty >= 0:
		return empty
	}
	return other
}

// toFirstFree moves the conversation a prompt was given to the first slot
// with no reply, and that slot's conversation to the one it left: where
// the rows in use are stacked, a reply in a late slot stacks every row
// before it. Only while both conversations hold their own caches (neither
// is a row of a stack): then the move is two entries swapped. An agent
// given slot 16, the first with no conversation after a burst of 40, made
// 8 agents 40 rows: 165 tok/s to 113 (Inkling 2 Mini, RTX 5090,
// 2026-12-07). Where rows wait in the stacks the replies are packed as
// they decode (packSlots).
func (e *Engine) toFirstFree(slot int) int {
	if !e.fixedRowsOn() || !e.rowsInUseOn() {
		return slot
	}
	return e.firstFree(slot)
}

// firstFree is toFirstFree's move.
func (e *Engine) firstFree(slot int) int {
	for f := 0; f < slot; f++ {
		if e.slotBusy[f] {
			continue
		}
		if e.slots[f].Lent() || e.slots[slot].Lent() {
			if e.lateSlotTooWide(slot, f) {
				return f
			}
			if !idleRowsBack() {
				return slot
			}
			// The idle conversation's row comes back to its own caches,
			// the other rows staying where they are (as for a prefill,
			// setAside), and the two conversations swap: the new reply
			// decodes in the first free row, not past rows that only wait
			// for a follow-up, which every step would compute.
			for _, i := range []int{f, slot} {
				if e.slots[i].Lent() {
					e.reclaimSlot(i)
				}
			}
			if e.slots[f].Lent() || e.slots[slot].Lent() {
				return slot
			}
		}
		e.slots[f], e.slots[slot] = e.slots[slot], e.slots[f]
		e.slotUsed[f], e.slotUsed[slot] = e.slotUsed[slot], e.slotUsed[f]
		e.slotTokens[f], e.slotTokens[slot] = e.slotTokens[slot], e.slotTokens[f]
		e.slotFirst[f], e.slotFirst[slot] = e.slotFirst[slot], e.slotFirst[f]
		e.slotPrompt[f], e.slotPrompt[slot] = e.slotPrompt[slot], e.slotPrompt[f]
		return f
	}
	return slot
}

// idleRowsBack is MEMDOORLLM_IDLE_ROWS_BACK=1: a prompt that would take a
// slot past an idle conversation still a row of the pools takes that row
// back (qwen.Reclaim) and moves to the first free slot (firstFree).
// Otherwise every step of its reply also computes the rows before it: one
// stream after one other request 9.6 ms a step where alone it is 7.5, 4
// streams behind idle conversations 8 rows where 4 hold the replies
// (Inkling 2 Mini, RTX 5090, 2026-12-11).
func idleRowsBack() bool { return envvar.Getenv("MEMDOORLLM_IDLE_ROWS_BACK") == "1" }

// lateSlotTooWide reports whether a new conversation given slot, past the
// few rows an Inkling 2 step stacks (rowsFew), takes slot f below it, whose
// idle conversation is a row of the pools: there the prompt replaces that
// conversation, as on any idle slot, instead of the conversations being
// swapped. Only when every slot's pools would pass the budget: one reply on
// slot 8 of 64 made every step stack 64 rows, 14.5 GiB against 11.3, and
// the step's pool failed every reply (a burst of 64 prompts of 1,100 words
// after its first 8 replies ended, Inkling 2 Mini, RTX 5090).
func (e *Engine) lateSlotTooWide(slot, f int) bool {
	s := e.slots[slot]
	return e.ink2 != nil && e.poolBudget > 0 && slot >= rowsFew && f < rowsFew &&
		s != nil && len(s.IDs) == 0 && !s.Lent() &&
		e.ink2.PoolBytes(len(e.slots), e.inklingLongest()) > e.poolBudget
}

// setCells gives a model its store of cells (MEMDOORLLM_CELLS): its memory is
// taken here, and only the store as a whole asks the device for more or gives
// some back (engine_elastic.go), never a conversation.
// Sized from the device, a prompt is read before, for what its graph takes
// (qwen35.Model.PlanCells) and because the first forward takes memory the
// model keeps (4,953 MiB free before it, 2,457 after, Qwen4-35B-A3B-4bit-text
// on an RTX 3090).
func (e *Engine) setCells(b engine.Backend, a arch) {
	cellsHeld = false // a model opened before this one may have had a store
	n := qwen35.CellsWanted()
	if n == 0 {
		return
	}
	if n == qwen35.CellsAuto {
		dm, ok := b.(engine.DeviceMemory)
		if !ok || dm.DeviceFree() < 0 {
			log.Printf("memdoorllm: MEMDOORLLM_CELLS=auto: the device does not tell its free memory; conversations are kept in pools")
			return
		}
		state := max(a.stateBytes, e.q35.Desc.StateBytes()) * hyperStateCopies / 2
		plan := e.q35.PlanCells(b)
		if plan == nil || plan.Fit(state, true) < cellsLeast {
			log.Printf("memdoorllm: MEMDOORLLM_CELLS=auto: no store fits in %d MiB free; conversations are kept in pools", dm.DeviceFree()>>20)
			return
		}
		// Room for every slot's states to begin with; one reply alone may
		// take what the others' would (growCells).
		most := plan.Fit(state, true)
		n = min(max(plan.Fit(int64(e.Slots())*state, false), cellsLeast), most)
		if n > 4*cellsGrow {
			// Not all of the room: the first steps keep some of it, and the
			// store shrank at the first request, 1.09 s to its first token
			// against 0.28 to 0.38 (Qwen3-0.6B, RTX 3090, 2026-12-25). It
			// grows when it runs out.
			n -= cellsGrow
		}
		e.elastic = &elasticCells{start: n, most: most, state: state, room: plan.Room}
		log.Printf("memdoorllm: a store of %d tokens for all conversations, up to %d for one alone, of %d MiB free; %d MiB kept for a prompt's chunk, as measured, %d at its largest, and %d a reply for its states", n, most, dm.DeviceFree()>>20, plan.Room(n, false)>>20, plan.Room(most, true)>>20, state>>20)
	}
	if !e.q35.SetCells(b, n) {
		e.elastic = nil
		log.Printf("memdoorllm: MEMDOORLLM_CELLS: this model or backend keeps its conversations in pools")
		return
	}
	// The replies decoding together are held to the store, so that none
	// finds it full: a block each for the last one's end, and no state
	// counted, which lie beside it.
	budget := max(1, n-e.Slots()*engine.CellBlock)
	if e.elastic != nil {
		budget = e.elastic.most - engine.CellBlock
	}
	if _, set := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET"); !set || tokenBudget <= 0 || tokenBudget > budget {
		tokenBudget = budget
	}
	stateTokens, cellsHeld, e.inCells = 0, true, true
	engine.RowPrefix, engine.HoldByGate = 0, false // for rows that stay in place
}

// cellsHeld is whether the conversations' memory is a store of cells taken
// at start (setCells).
var cellsHeld bool

// decoding is the conversations of the slots that are busy.
func (e *Engine) decoding() []*qwen.Session {
	var ss []*qwen.Session
	for i, s := range e.slots {
		if e.slotBusy[i] && i != e.beginning && s != nil && !e.isPaused(i) {
			ss = append(ss, s)
		}
	}
	return ss
}

// cellsRoom makes room in the store of cells (MEMDOORLLM_CELLS) for the
// prompt ids on slot, -1 for none, to be of tokens and each of others to take
// one more: the conversations that wait for their next call stay in the
// store, and the least recently used are dropped, to be read again at that
// call. False when too few blocks are free with none left to drop. The
// blocks the prompt will share with another conversation (startFromShared)
// are not asked for, and that conversation is kept until the prompt has
// started from it, unless only its own blocks make the room.
func (e *Engine) cellsRoom(slot int, ids []int32, tokens int, others []*qwen.Session) bool {
	if e.q35 == nil {
		return true
	}
	var s *qwen.Session
	keep, share := 0, 0
	if slot >= 0 {
		s = e.slots[slot]
		if e.inCells && qwen35.ShareBlocks && len(ids) > 1 {
			var src, at int
			src, at, keep, _ = e.sharedSource(slot, ids)
			if forkPrefix && src >= 0 && e.slots[src].InPlace() {
				share, e.startsFrom = at, e.slots[src]
			}
		}
	}
	for {
		short := e.q35.CellsShort(s, keep, share, tokens, others)
		if short == 0 {
			return true
		}
		if e.growCells(short) {
			continue
		}
		if !e.dropWaiting() {
			if share == 0 {
				return false
			}
			share, e.startsFrom = 0, nil
		}
	}
}

// dropWaiting drops the least recently used conversation that waits in the
// store for its next call, false for none.
func (e *Engine) dropWaiting() bool {
	lru := -1
	for i, w := range e.slots {
		if e.slotBusy[i] || i == e.beginning || w == nil || w == e.startsFrom || !w.InPlace() || (w.Lent() && e.beginning >= 0) {
			continue
		}
		if lru < 0 || e.slotUsed[i] < e.slotUsed[lru] {
			lru = i
		}
	}
	if lru < 0 {
		return false
	}
	w, n := e.slots[lru], len(e.slots[lru].IDs)
	if w.Lent() {
		qwen.DropRow(e.bk, e.slots, lru)
	} else {
		w.Reset(e.bk)
	}
	e.slotFirst[lru] = 0
	if e.slotStats != nil {
		e.slotStats.dropped++
	}
	log.Printf("memdoorllm: the store of cells is full: the conversation waiting on slot %d (%d tokens) is dropped, and read again at its next call", lru, n)
	return true
}

// giveUpWaiting gives the backend, out of room in the middle of an
// allocation, the caches of the least recently used conversation that waits
// for its next call (engine.RoomMaker); none when no conversation waits.
// That conversation is read again at its next call. Without it a step that
// found no room failed every reply and dropped every conversation: 8
// agents' conversations of 10k to 25k tokens fill an RTX 5090 beside the
// replies the token budget lets in, which counts the replies decoding and
// not the conversations waiting (2026-12-05). Never the conversation the
// prompt being read started from (startsFrom). Called by the backend, inside
// one of its calls: it calls nothing of the backend.
func (e *Engine) giveUpWaiting() []engine.Tensor {
	keeper, _ := e.bk.(engine.HostNower)
	kept := map[int]bool{} // rows of a stack, or nothing on the device: left as they are
	for {
		lru := -1
		for i, s := range e.slots {
			if e.slotBusy[i] || i == e.beginning || kept[i] || s == nil || s.Caches == nil || s.Parked() {
				continue
			}
			if s == e.startsFrom {
				// The prompt being read started from this conversation: its
				// keys and values are slices of this one's, recorded and not
				// computed yet. Freed now, the prompt's next flush read freed
				// memory (8 agents of the 27B: "CUDA error: an illegal memory
				// access", the server gone, 2026-12-05).
				continue
			}
			if lru < 0 || e.slotUsed[i] < e.slotUsed[lru] {
				lru = i
			}
		}
		if lru < 0 {
			return nil
		}
		s := e.slots[lru]
		tokens := len(s.IDs)
		var ts []engine.Tensor
		if keeper != nil && parkBudget > 0 {
			t := time.Now()
			var parked bool
			ts, parked = s.Park(keeper.ToHostNow)
			if parked && len(ts) > 0 {
				if e.slotStats != nil {
					e.slotStats.parked++
				}
				log.Printf("memdoorllm: no room on the device: the conversation waiting on slot %d (%d tokens) is moved to host memory (%d MiB, %d ms), and brought back at its next call",
					lru, tokens, s.ParkedBytes()>>20, time.Since(t).Milliseconds())
				return append(ts, e.forgetParkedOver(lru)...)
			}
		} else {
			ts = s.GiveUp()
		}
		if len(ts) == 0 {
			kept[lru] = true
			continue
		}
		e.slotFirst[lru] = 0
		if e.slotStats != nil {
			e.slotStats.dropped++
		}
		log.Printf("memdoorllm: no room on the device: the conversation waiting on slot %d (%d tokens) is dropped, and read again at its next call", lru, tokens)
		return ts
	}
}

// waitingHeld is the device tensors giveUpWaiting can give up: those of
// every waiting conversation it would take, nothing given up.
func (e *Engine) waitingHeld() []engine.Tensor {
	var ts []engine.Tensor
	for i, s := range e.slots {
		if e.slotBusy[i] || i == e.beginning || s == nil || s == e.startsFrom || s.Parked() {
			continue
		}
		ts = append(ts, s.Held()...)
	}
	return ts
}

// dropIdle drops the conversations no reply holds, the least recently used
// first, while more than idleKeep of them hold caches on the device, before
// prompts begin; never one that ids, the prompts' tokens, resume.
func (e *Engine) dropIdle(prompts [][]int32) {
	if idleKeep <= 0 || idleKeep >= len(e.slots) {
		return
	}
	sw, ok := e.bk.(engine.Sweeper)
	fr, ok2 := e.bk.(engine.Freer)
	if !ok || !ok2 {
		return
	}
	skip := map[int]bool{}
	for _, ids := range prompts {
		if slot := e.pickSlot(ids); slot >= 0 {
			skip[slot] = true
		}
	}
	idle := func(i int) bool {
		s := e.slots[i]
		return !e.slotBusy[i] && i != e.beginning && s != nil && s.Caches != nil && !s.Parked() && s != e.startsFrom
	}
	n := 0
	for i := range e.slots {
		if idle(i) {
			n++
		}
	}
	for n > idleKeep {
		lru := -1
		for i := range e.slots {
			if idle(i) && !skip[i] && (lru < 0 || e.slotUsed[i] < e.slotUsed[lru]) {
				lru = i
			}
		}
		if lru < 0 {
			return
		}
		skip[lru] = true
		n--
		ts := e.slots[lru].GiveUp()
		if len(ts) == 0 {
			continue // a row of a stack: left as it is
		}
		sw.Unpin(ts...)
		fr.Free(ts...)
		e.slotFirst[lru] = 0
		if e.slotStats != nil {
			e.slotStats.dropped++
		}
	}
}

// forgetParkedOver drops parked conversations, the least recently used
// first and never the one on slot keep, while they take more host memory
// than parkBudget; it returns the device tensors they still held. Called
// from giveUpWaiting: it calls nothing of the backend.
func (e *Engine) forgetParkedOver(keep int) []engine.Tensor {
	var ts []engine.Tensor
	for {
		total, lru := int64(0), -1
		for i, s := range e.slots {
			if s == nil || !s.Parked() {
				continue
			}
			total += int64(s.ParkedBytes())
			if i == keep || i == e.beginning || e.slotBusy[i] {
				continue
			}
			if lru < 0 || e.slotUsed[i] < e.slotUsed[lru] {
				lru = i
			}
		}
		if total <= parkBudget || lru < 0 {
			return ts
		}
		tokens := len(e.slots[lru].IDs)
		ts = append(ts, e.slots[lru].Forget()...)
		e.slotFirst[lru] = 0
		if e.slotStats != nil {
			e.slotStats.dropped++
		}
		log.Printf("memdoorllm: parked conversations pass %d MiB of host memory (MEMDOORLLM_PARK_MB): the one on slot %d (%d tokens) is dropped, and read again at its next call", parkBudget>>20, lru, tokens)
	}
}

// startFromShared starts the conversation a prompt begins on slot from the
// tokens another slot's conversation shares with it and is marked at: the
// system prompt agents share. Its keys and values are copied and its
// recurrent state made from the mark (qwen.Session.ForkFrom); the prompt
// then reads what follows. With no conversation marked there yet, this
// prompt is marked where it parts from the nearest one (Session.MarkAt), so
// the next conversation starts from this one. Nothing when the slot's own
// conversation gives as much (its next turn). 8 agents of the 27B whose
// conversations begin with one system prompt of 8,004 tokens read it again
// at each new conversation: ~100k of the ~350k prompt tokens of 150 calls
// (RTX 5090, 2026-12-05). MEMDOORLLM_FORK_PREFIX=0 turns it off. With
// MEMDOORLLM_SHARE_BLOCKS=1 the keys and values in a store of cells are not
// copied: both conversations hold the same whole blocks.
func (e *Engine) startFromShared(slot int, ids []int32) {
	if !forkPrefix || len(ids) < 2 {
		return
	}
	dst := e.slots[slot]
	src, at, own, shared := e.sharedSource(slot, ids)
	if src >= 0 {
		t := time.Now()
		if dst.ForkFrom(e.bk, e.slots[src], ids[:at]) {
			e.startsFrom = e.slots[src]
			e.forked++
			if e.inCells && e.q35 != nil {
				// Into the store, where the rest of the prompt is read.
				// Left in buffers of its own, the first token read after it
				// made them as long as the reply may get: 2.4 GiB for
				// max_tokens 128,000, and prompts of 3,000 tokens found no
				// room beside two long replies (Qwen4-35B-A3B, RTX 5090,
				// 2026-12-26).
				e.q35.IntoCells(e.bk, dst.Caches)
			}
			e.slotStats.add("from a shared prefix", time.Since(t))
			return
		}
	}
	if shared > own {
		dst.MarkAt = shared
	}
}

// sharedSource is the slot whose conversation a prompt on slot starts from,
// -1 when the slot's own gives as much, and the tokens it starts with; own is
// what the slot's own conversation gives, and shared the most tokens the
// prompt shares with another one.
func (e *Engine) sharedSource(slot int, ids []int32) (src, at, own, shared int) {
	dst := e.slots[slot]
	own = sharedPrefix(dst.IDs, ids)
	if own < len(dst.IDs) {
		own = dst.MarkAtOrBelow(own) // not its next turn: what it can return to
	}
	src, at = -1, own
	for i, s := range e.slots {
		if i == slot || s == nil {
			continue
		}
		have := s.IDs
		if e.slotBusy[i] && e.slotPrompt[i] != nil {
			have = e.slotPrompt[i] // a reply decodes: the prompt it answers
		}
		n := min(sharedPrefix(have, ids), len(ids)-1)
		shared = max(shared, n)
		if m := s.MarkAtOrBelow(n); m > at {
			src, at = i, m
		}
	}
	return src, at, own, shared
}

// sameConversation is whether a prompt that shares n tokens with slot i is
// the conversation the slot holds, further on or cut back (its next turn, a
// reply made again, an edited or rewound turn): it shares the prompt that
// conversation began with. Sharing less, a system prompt, it is another
// conversation.
func (e *Engine) sameConversation(i, n int) bool {
	return e.slotFirst[i] > 0 && n >= e.slotFirst[i]-1
}

func sharedPrefix(a, b []int32) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// BeginChat prefills msgs on a free slot and samples the reply's first
// token: Chat's prompt, sampling and token budget. It returns ErrNoSlot when
// every slot is busy, and a nil Reply when opts.Cancel fired during the
// prefill. A message with images is refused: the slots read text only.
func (e *Engine) BeginChat(msgs []Message, opts Options, onDelta func(string)) (Reply, error) {
	q, err := e.encodeChat(ChatRequest{Msgs: msgs, Opts: opts, OnDelta: onDelta})
	if err != nil {
		return nil, err
	}
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.slotSessions()
	g := e.groupFor(q.ids, nil)
	g.drainSteps()
	g.dropIdle([][]int32{q.ids})
	g.resumePaused()
	return g.beginEncoded(q, nil)
}

// ChatRequest is one request of BeginChats: BeginChat's arguments.
type ChatRequest struct {
	Msgs    []Message
	Opts    Options
	OnDelta func(string)
}

// encodedChat is a request's prompt encoded, its sampling and its budget.
type encodedChat struct {
	ids     []int32
	p       qwen.SampleParams
	maxTok  int
	opts    Options
	encoded time.Duration
}

// encodeChat encodes a request's prompt, outside the engine's lock.
func (e *Engine) encodeChat(r ChatRequest) (encodedChat, error) {
	for _, m := range r.Msgs {
		if len(m.Images) > 0 {
			return encodedChat{}, errors.New("llm: a batched reply reads text only")
		}
	}
	te := time.Now()
	ids := e.tok.Encode(e.prompt(r.Msgs, r.Opts))
	p, maxTok := e.sampleParams(r.Opts, r.OnDelta)
	maxTok = e.replyBudget(r.Opts, maxTok, len(ids))
	return encodedChat{ids: ids, p: p, maxTok: maxTok, opts: r.Opts, encoded: time.Since(te)}, nil
}

// beginEncoded is BeginChat with the prompt encoded and the engine's lock
// held. With grp, a prompt it takes (promptGroup.takes) is set aside on its
// slot and read with the group's (beginGroup); its reply is nil until then.
func (e *Engine) beginEncoded(q encodedChat, grp *promptGroup) (Reply, error) {
	ids, p, maxTok, opts := q.ids, q.p, q.maxTok, q.opts
	e.slotStats.add("encode", q.encoded)
	slot := e.pickSlot(ids)
	if slot < 0 {
		return nil, ErrNoSlot
	}
	need := len(ids) + maxTok
	e.beginNeed = need // toFirstFree counts it among the rows' longest
	defer func() { e.beginNeed = 0 }()
	slot = e.toFirstFree(slot)
	began := !e.sameConversation(slot, sharedPrefix(e.slots[slot].IDs, ids))
	e.beginning = slot
	defer func() { e.beginning, e.startsFrom = -1, nil }()
	// The budget less the states of the replies decoding and this one's,
	// where the measured model counts them apart (stateTokens): the room
	// is shared by the replies there are, not the most there may be.
	held, replies := e.held()
	if alone := tokenBudget - stateTokens; tokenBudget > 0 && len(ids)+1 > alone {
		// Its prompt passes what the device holds of one conversation
		// with nothing else held: read, it found no room tens of seconds
		// in (Qwen4-35B-A3B's 64k prompt on an RTX 3090 failed at 42,752
		// tokens, finding 443). It is refused before.
		return nil, fmt.Errorf("%w: a prompt of %d tokens, where this card holds %d of one conversation (memdoorllm explain --context %d)", ErrTooLong, len(ids), alone, len(ids)+maxTok)
	}
	if len(e.paused) > 0 {
		return nil, fmt.Errorf("%w: %d replies are paused and go on first", ErrNoRoom, len(e.paused))
	}
	if e.inCells {
		// A reply is counted by the cells it holds, not by the most it may
		// come to: one that outgrows the store pauses another (pauseFor).
		need = len(ids) + 1
	} else if budget := tokenBudget - (replies+1)*stateTokens; tokenBudget > 0 && held > 0 && held+need > budget {
		// Beside the replies decoding, this one's tokens would pass what
		// the device holds: it waits for one of them to end, as a prompt
		// whose prefill found no room does.
		return nil, fmt.Errorf("%w: %d tokens beside %d, a budget of %d", ErrNoRoom, need, held, budget)
	}
	if err := e.placeRows(slot, need); err != nil {
		return nil, err
	}
	if err := e.poolRoom(slot, need); err != nil {
		return nil, err
	}
	room := len(ids) + 1 + grp.tokens() + e.cellsMargin(len(ids))
	if !e.stateRoom(slot, room) && replies > 0 {
		return nil, fmt.Errorf("%w: no room for one more reply's states beside %d", ErrNoRoom, replies)
	}
	if !e.cellsRoom(slot, ids, room, e.decoding()) {
		if replies == 0 && grp.tokens() == 0 {
			return nil, fmt.Errorf("%w: a prompt of %d tokens, more than the store of cells holds (MEMDOORLLM_CELLS)", ErrTooLong, len(ids))
		}
		return nil, fmt.Errorf("%w: %d tokens beside %d replies, too few cells free", ErrNoRoom, len(ids), replies)
	}
	if err := e.stackRoom(slot, need, len(ids)+grp.tokens()); err != nil {
		return nil, err
	}
	if grp != nil && !grp.takes(e, slot, ids, maxTok) {
		grp.flush() // the prompts set aside are read before this one
	} else if grp != nil {
		c := &chatGen{grp: e, slot: slot, opened: e.opensThinking(opts), order: e.nextOrder(), onPaused: opts.OnPaused, onBudget: opts.OnBudget}
		read, on := e.leftToRead(slot, ids)
		if on {
			grp.inPlace = e.readsInPlace(slot)
			e.goOn(slot, read)
		} else {
			e.setAside(slot, ids)
		}
		e.slotTokens[slot] = need
		e.slotPrompt[slot] = ids
		if began {
			e.slotFirst[slot] = len(ids)
		}
		grp.add(c, ids, maxTok, p, read, on)
		return c, nil
	}
	g, err := e.beginSlotOrNoRoom(slot, ids, maxTok, p)
	if err == nil && g != nil {
		e.slotTokens[slot] = need
		e.slotPrompt[slot] = ids
		if began {
			e.slotFirst[slot] = len(ids)
		}
	}
	if err != nil {
		return nil, err
	}
	if g == nil {
		return nil, nil
	}
	return &chatGen{grp: e, slot: slot, g: g, opened: e.opensThinking(opts), order: e.nextOrder(), onPaused: opts.OnPaused, onBudget: opts.OnBudget}, nil
}

// beginSlotOrNoRoom is beginSlot, or ErrNoRoom when the device had no room
// for the prefill: the slot's session is dropped (its caches may hold part
// of the prompt) and the device's dropped results swept. Any other failure
// goes on up, to the server's reset of every session. Called under
// mlxComputeMu.
func (e *Engine) beginSlotOrNoRoom(slot int, ids []int32, maxTok int, p qwen.SampleParams) (g *qwen.Gen, err error) {
	g, err = e.beginSlotCaught(slot, ids, maxTok, p)
	if err != nil && e.smallerChunk(slot, ids) {
		s := e.slots[slot]
		was := s.MaxChunk
		s.MaxChunk = leastChunk
		g, err = e.beginSlotCaught(slot, ids, maxTok, p)
		s.MaxChunk = was
	}
	k, ok := e.slotDecoder.(interface{ DropEmpty() })
	if err == nil || !ok || !e.fixedRowsOn() {
		return g, err
	}
	for i, busy := range e.slotBusy {
		if busy && i != slot {
			return g, err // a reply decodes in the pools: the prompt waits for one to end
		}
	}
	// Nothing decodes: the pools are kept for this conversation alone
	// (reclaimSlot), with every cell empty, and they are the room the
	// prompt did not find. With 40 rows on an RTX 5090 a lone prompt of
	// 3,000 tokens of Inkling 2 Mini failed every time, 3.1 GiB free
	// beside 8.6 GiB of empty pools (finding 270). They go, and the prompt
	// is read once more. Pools for every slot at this conversation's
	// length have no room either ("no room on the device for a key and
	// value pool" at 6,000 tokens): while one this long is held the rows
	// are pooled by need (rowsOfReplies), as they were before #319.
	k.DropEmpty()
	e.permShort = len(ids)
	log.Printf("memdoorllm: no room on the device for the prompt on slot %d (%d tokens): the empty pools are let go and it is read again", slot, len(ids))
	return e.beginSlotCaught(slot, ids, maxTok, p)
}

// leastChunk is the chunk a prompt is read in when a larger one found no
// room on the device.
const leastChunk = 256

// smallerChunk says that a prompt that found no room is read once more, in
// chunks of leastChunk, and makes what room there is for it. A chunk is
// planned from the memory free before it, and the prompt's own states come
// after: two prompts of 12,000 words of Qwen4-35B-A3B, the second asked 694
// MiB for a chunk of 1,024 tokens with 681 free and was refused (RTX 3090,
// 2026-12-25).
func (e *Engine) smallerChunk(slot int, ids []int32) bool {
	if e.q35 == nil || len(ids) <= leastChunk || (e.slots[slot].MaxChunk > 0 && e.slots[slot].MaxChunk <= leastChunk) {
		return false
	}
	log.Printf("memdoorllm: no room on the device for the prompt on slot %d (%d tokens): it is read again in chunks of %d", slot, len(ids), leastChunk)
	return e.stateRoom(slot, len(ids)+1) && e.cellsRoom(slot, ids, len(ids)+1, e.decoding())
}

// beginSlotCaught is beginSlot with the backend's no-room panic as ErrNoRoom.
func (e *Engine) beginSlotCaught(slot int, ids []int32, maxTok int, p qwen.SampleParams) (g *qwen.Gen, err error) {
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		if !noRoom(r) {
			panic(r)
		}
		e.slots[slot].Reset(e.bk)
		e.slotBusy[slot] = false
		e.slotFirst[slot] = 0
		if sw, ok := e.bk.(engine.Sweeper); ok {
			sweepAfterNoRoom(sw)
		}
		g, err = nil, fmt.Errorf("%w: %v", ErrNoRoom, r)
	}()
	return e.beginSlot(slot, ids, maxTok, p), nil
}

// sweepAfterNoRoom sweeps the device after a prompt found no room. A sweep
// first computes what is recorded, and the prompt's chunk may be: recorded
// when a cache buffer found no room, not computed, and with no more room
// now. That flush then fails too, inside the recovery, and failed every
// reply with it (8 agents of the 27B with the other conversations in host
// memory already: "no room on the device for a batch of 1235 results, 0 of
// them held", RTX 5090, 2026-12-05). A flush that fails drops what it was
// to compute, so the sweep made again has nothing to compute and frees what
// the prompt left.
func sweepAfterNoRoom(sw engine.Sweeper) {
	if !sweptWithRoom(sw) {
		sw.Sweep()
	}
}

// sweptWithRoom sweeps and reports whether the sweep found room; another
// failure goes on up.
func sweptWithRoom(sw engine.Sweeper) (ok bool) {
	defer func() {
		if r := recover(); r != nil {
			if !noRoom(r) {
				panic(r)
			}
			ok = false
		}
	}()
	sw.Sweep()
	return true
}

// noRoom is whether a panic is the ggml backend finding no room on the
// device (ggml.go: "ggml: no room on the device for ...").
func noRoom(r any) bool {
	s, ok := r.(string)
	return ok && strings.HasPrefix(s, "ggml: no room on the device")
}

// beginSlot prefills ids on the free slot and begins its reply: BeginChat
// once the slot is picked. Called under mlxComputeMu.
func (e *Engine) beginSlot(slot int, ids []int32, maxTok int, p qwen.SampleParams) *qwen.Gen {
	t := time.Now()
	sliced := false // the prompt is read in slices with steps between (keepsStepFor)
	if qwen.MarksToHost(e.bk, e.slots, true) > 0 {
		e.slotStats.add("marks to host", time.Since(t)) // the last prompt's, before this one is read
		t = time.Now()
	}
	if e.fixedRowsOn() {
		e.reclaimSlot(slot) // the prefill uses the slot alone
		e.slotStats.add("reclaim", time.Since(t))
	} else if e.moveRowsOn() {
		if e.recordBeforeSlices(slot) {
			e.slotStats.add("steps before a prompt", time.Since(t))
			t = time.Now()
		}
		if sliced = e.keepsStepFor(slot); !sliced && e.slicesOn() {
			_, _, ok := e.repliesBetween()
			qwen.LogPipe(fmt.Sprintf("engine: slot %d reads its prompt in one piece: %d prompts waiting, the step's slots %v, replies to step %v, they replay %v, the slot a row %v",
				slot, e.promptsWaiting, e.slotStep, ok, e.replaysBetween() != nil, e.slots[slot].Lent()))
		}
		if !sliced {
			e.settleStep(slot) // the prefill uses the slot alone; the others stay stacked
			e.slotStats.add("settle", time.Since(t))
		}
	} else {
		e.settleSlots() // the prefill uses the slot alone
		e.slotStats.add("settle", time.Since(t))
	}
	if s := e.slots[slot]; s.Parked() {
		// The conversation was moved to host memory for room (giveUpWaiting):
		// back before its prompt is read, unless the prompt shares nothing
		// with it.
		t = time.Now()
		if sharedPrefix(s.IDs, ids) == 0 {
			s.Reset(e.bk)
		} else {
			s.Unpark(e.bk)
		}
		e.slotStats.add("from host", time.Since(t))
	}
	e.startFromShared(slot, ids)
	if e.slotStats != nil {
		e.slotStats.prefill += len(ids) - sharedPrefix(e.slots[slot].IDs, ids)
	}
	t = time.Now()
	var g *qwen.Gen
	if r := e.resuming; r != nil {
		s := e.slots[slot]
		maxChunk, between := s.MaxChunk, s.BetweenChunks
		if sliced {
			s.MaxChunk, s.BetweenChunks = sliceTokens(), e.stepBetween
			e.stepsBetween = 0
		}
		func() {
			defer func() { s.MaxChunk, s.BetweenChunks = maxChunk, between }()
			if r.Reread(e.bk) {
				g = r
			}
		}()
	} else if e.fixedRowsOn() || (beginLate && e.deltaRows() && e.Slots() > 1) {
		s := e.slots[slot]
		if prefillSlice > 0 && e.replaysRows() && e.fixedRowsOn() {
			chunk, between := s.PrefillChunk, s.BetweenChunks
			if e.slicesHelp(slot) {
				s.PrefillChunk, s.BetweenChunks = prefillSlice, e.stepBetween
			} else {
				s.PrefillChunk = e.promptPieces()
			}
			e.stepsBetween = 0
			defer func() { s.PrefillChunk, s.BetweenChunks = chunk, between }()
		}
		g = s.BeginLate(e.bk, ids, maxTok, p) // the last token in the next step
	} else if s := e.slots[slot]; sliced {
		maxChunk, between := s.MaxChunk, s.BetweenChunks
		s.MaxChunk, s.BetweenChunks = sliceTokens(), e.stepBetween
		e.stepsBetween = 0
		func() {
			defer func() { s.MaxChunk, s.BetweenChunks = maxChunk, between }()
			g = s.Begin(e.bk, ids, maxTok, p)
		}()
		// One more token for the replies decoding before this one joins
		// them: the join and the step after it then make a gap of their
		// own, not one with the prompt's last slice.
		e.stepBetween()
	} else {
		g = e.slots[slot].Begin(e.bk, ids, maxTok, p)
	}
	e.slotStats.add("prefill", time.Since(t)-e.stepsBetween)
	e.stepsBetween = 0
	e.joinSlot(slot, len(ids))
	if g == nil {
		return nil
	}
	e.markBegun(slot)
	return g
}

// reclaimSlot takes slot's row back from the batch for its prompt
// (qwen.Reclaim). When the conversation will decode alone, one row in use,
// the last row taken back leaves its stacks and their recorded step for
// it to join (qwen.RelendEmpty), on a decoder that keeps them. Otherwise
// stacks kept so are let go before the prompts are read: kept through a
// burst of 40 prompts after 12 replies, their pools left no room for the
// prompts' forward (RTX 5090, 2026-12-12).
func (e *Engine) reclaimSlot(slot int) {
	reclaim := func() { qwen.Reclaim(e.bk, e.slots, slot) }
	k, ok := e.slotDecoder.(interface {
		KeepIfEmptied(take func())
		DropEmpty()
	})
	switch {
	case !ok:
		reclaim()
	case len(e.rowsInUse()) == 1 || permRows:
		k.KeepIfEmptied(reclaim)
	default:
		reclaim()
		k.DropEmpty()
	}
}

// joinSlot is what follows a slot's prefill: on fixed rows the pools given
// room for the replies and the slot's conversation written into its row
// (or every row stacked again).
func (e *Engine) joinSlot(slot, prompt int) {
	memLog, _ := e.bk.(residentLogger)
	if memLog != nil {
		memLog.LogResident(fmt.Sprintf("slot %d prefill of %d tokens", slot, prompt))
	}
	if e.fixedRowsOn() {
		t := time.Now()
		if qwen.PoolsShort(e.slots) {
			// The reply reaches past the pools' room: more room before it joins.
			e.growPools()
			e.slotStats.add("grow", time.Since(t))
		}
		t = time.Now()
		if rows := e.rowsInUse(); !qwen.Relend(e.bk, rows, slot) && !qwen.RelendEmpty(e.bk, e.slotDecoder, rows, slot) {
			e.restackSlots(fmt.Sprintf("slot %d could not join its row", slot))
			e.slotStats.add("relend failed", time.Since(t))
		} else {
			e.slotStats.add("relend", time.Since(t))
		}
		if memLog != nil {
			memLog.LogResident(fmt.Sprintf("slot %d join", slot))
		}
	}
}

// markBegun marks a slot's reply begun: the slot busy and the most
// recently used.
func (e *Engine) markBegun(slot int) {
	e.slotBusy[slot] = true
	e.slotClock++
	e.slotUsed[slot] = e.slotClock
}

// StepChats decodes one token of every reply not done, in one forward. Keep
// the replies' order from step to step: the model keeps the batch's stacked
// state while the rows stay the same.
func (e *Engine) StepChats(rs []Reply) {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	if len(e.others) == 0 {
		e.stepChats(rs)
	} else {
		e.stepGroups(rs)
	}
	if p, ok := e.bk.(interface{ JITProfileTick() }); ok {
		p.JITProfileTick() // the JIT's routing profile (MEMDOORLLM_GGML_JIT_PROFILE=1)
	}
}

// stepChats is StepChats with the engine's lock held: a prefill in slices
// calls it between two slices (stepBetween).
func (e *Engine) stepChats(rs []Reply) {
	for _, r := range rs {
		if engine.GPUPipe && !e.fixedRowsOn() && r.Done() { // on fixed rows a reply that ended is a row held: the set changes and the step in flight is taken in below
			// A step launched ahead (engine.GPUPipe), collected by another
			// call, ended this reply: the caller finishes it, and settles its
			// row, before the batch steps again. A step over the replies
			// left would take the row out of the stacks behind the engine,
			// and the finish would then read freed stacks (r93b).
			return
		}
	}
	if e.inCells {
		if e.beginning < 0 {
			e.resumePaused()
			for _, r := range rs {
				if r.Done() {
					return // ended by the step in flight: finished first
				}
			}
		}
		var ok bool
		if rs, ok = e.pauseFor(rs); !ok || len(rs) == 0 {
			return
		}
	}
	e.stepReplies = rs
	e.allReleased = false
	gens := make([]*qwen.Gen, 0, len(rs))
	set := make([]int, 0, len(rs))
	for _, r := range rs {
		c := r.(*chatGen)
		gens = append(gens, c.g)
		set = append(set, c.slot)
	}
	if engine.RoomyRows && e.moveRowsOn() && !e.fixedRowsOn() {
		// The rows that stay keep their place: the last ones move into the
		// rows that left, and the new ones come after (a reply's tokens are
		// its own, whatever its row).
		order := rowsKept(e.rowOrder, set)
		e.rowOrder = order
		bySlot := make(map[int]int, len(set))
		for i, slot := range set {
			bySlot[slot] = i
		}
		// A step between two slices of a prompt decodes stepReplies in
		// their order (repliesBetween): the rows' order, or it would not
		// be this step replayed.
		inRows, was := make([]Reply, len(rs)), slices.Clone(gens)
		for i, slot := range order {
			inRows[i], gens[i] = rs[bySlot[slot]], was[bySlot[slot]]
		}
		e.stepReplies, set = inRows, order
	}
	if !slices.Equal(set, e.slotStep) || (e.fixedRowsOn() && !qwen.RowsPiped()) {
		e.drainSteps() // another set of rows: the step in flight is taken in first
	}
	if t := time.Now(); qwen.MarksToHost(e.bk, e.slots, false) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
	}
	if e.fixedRowsOn() {
		t0 := time.Now()
		if !slices.Equal(set, e.slotStep) && e.slotStats != nil {
			e.slotStats.changes++
		}
		if e.ink2 != nil {
			// The replies that ended: their rows back, the others' in
			// place (a held row's caches are not written).
			for _, i := range e.slotStep {
				if !slices.Contains(set, i) {
					t := time.Now()
					if pk, ok := e.slotDecoder.(rowParker); ok && pk.Park(e.slots[i].Caches) {
						// Its keys and values stay in the cells: no copy
						// out while the other rows wait.
						e.slotStats.add("park", time.Since(t))
						continue
					}
					qwen.Reclaim(e.bk, e.slots, i)
					e.slotStats.add("take back", time.Since(t))
				}
			}
		}
		e.slotStep = set
		if qwen.PoolsShort(e.slots) {
			e.drainSteps() // the pools are made again: nothing in flight on them
			e.growPools()
			e.slotStats.add("grow", time.Since(t0))
		}
		if engine.RowPrefix > 0 && e.deltaRows() {
			e.packSlots(rs)
			for i, r := range rs {
				set[i] = r.(*chatGen).slot
			}
			e.slotStep = set
		}
		byslot := make([]*qwen.Gen, len(e.slots))
		for i, g := range gens {
			byslot[set[i]] = g
		}
		t := time.Now()
		rows := e.rowsInUse()
		qwen.StepRows(e.bk, e.slotDecoder.(qwen.RowStepper), rows, byslot[:len(rows)])
		e.ranStep(len(gens), time.Since(t))
		return
	}
	if !slices.Equal(set, e.slotStep) {
		// Another set of rows than last step: a row that left still holds
		// its part of the old stack.
		t := time.Now()
		if e.moveRowsOn() {
			e.settleStep(-1) // the next step builds its stacks from the old ones
		} else {
			e.settleSlots()
		}
		e.slotStats.add("settle", time.Since(t))
		if e.slotStats != nil {
			e.slotStats.changes++
		}
		e.slotStep = set
	}
	t := time.Now()
	qwen.StepBatch(e.bk, e.slotDecoder, gens)
	qwen.LogPipe(fmt.Sprintf("engine: %d rows, slots %v, the step %s", len(gens), set, e.slotDecoder.Ran()))
	e.ranStep(len(gens), time.Since(t))
}

// stepPathNames are the ways a batched decode step runs (a decoder's Ran):
// replayed from its recording, recorded, or computed as it comes.
var stepPathNames = [3]string{"replay", "record", "plain"}

// ranStep counts the batched step of rows replies that just ran, by its
// path.
func (e *Engine) ranStep(rows int, d time.Duration) {
	kind := e.slotDecoder.Ran()
	if i := slices.Index(stepPathNames[:], kind); i >= 0 {
		e.stepPaths[i].Add(1)
	}
	e.slotStats.step(kind, rows, d)
	e.slotStats.flush()
}

// DeviceBytes is the memory of the devices the model is on, together, as
// the backend reads it, and how many they are; 0 with no such backend. A
// plan's statistics are kept by it (PlanStats), so what measures a server
// reads it from the server.
func (e *Engine) DeviceBytes() (total int64, devices int) {
	d, ok := e.bk.(interface{ DeviceTotal() int64 })
	if !ok {
		return 0, 0
	}
	devices = 1
	if n, ok := e.bk.(interface{ Devices() int }); ok {
		devices = n.Devices()
	}
	return d.DeviceTotal(), devices
}

// StepPaths is the batched decode steps since the model opened by how they
// ran (replay, record, plain), and the steps not recorded since the
// process began by why (engine.NotRecorded). A box whose steps are plain
// decodes the same tokens many times slower and fails nothing: these are
// the counts that say so. Any thread may call it.
func (e *Engine) StepPaths() (paths, notRecorded map[string]int64) {
	paths = make(map[string]int64, len(stepPathNames))
	for i, name := range stepPathNames {
		paths[name] = e.stepPaths[i].Load()
	}
	return paths, engine.NotRecordedCounts()
}

// rowsInUse is the slots a step on rows in place stacks: up to the last
// one that holds a reply or a conversation, by fours, not every slot. The
// stacks and the pools of keys and values then have those rows: 20 slots
// with one conversation of 4,000 tokens held 32 pools of 239 MiB, 20 rows
// each (finding 155). A conversation that begins past them stacks the rows
// again (Relend fails). MEMDOORLLM_ROWS_IN_USE=0: every slot.
func (e *Engine) rowsInUse() []*qwen.Session {
	if !e.rowsInUseOn() {
		return e.slots
	}
	if e.ink2 != nil {
		return e.slots[:e.rowsOfReplies()]
	}
	hi := 0
	for i, s := range e.slots {
		if e.slotBusy[i] || i == e.beginning || (s != nil && len(s.IDs) > 0) {
			hi = i + 1
		}
	}
	// The prompts waiting behind the one begun take the next slots: a
	// burst's first step stacks its rows once, and the others join them.
	hi += e.promptsWaiting
	// Never fewer than the rows stacked: the prompts waiting come and go
	// between two steps, and a step over fewer rows than the stacks hold
	// stacked them again (8 agents: the device full within two turns, then
	// a SIGSEGV in the fifth conversation's prompt, 2026-12-07).
	e.rowsHeld = max(e.rowsHeld, min(len(e.slots), (hi+3)/4*4))
	return e.slots[:e.rowsHeld]
}

// rowsInUseOn: a step stacks the slots in use, not every slot. Set by
// hand for the Qwen3.5 family (rowsInUse); for Inkling 2 on unless
// MEMDOORLLM_ROWS_IN_USE=0: its batch pools the rows it is given again
// whenever they change, and one reply among 40 slots decoded at 28.2 tok/s
// against 83.1 with one slot (RTX 5090, finding 158).
func (e *Engine) rowsInUseOn() bool {
	if e.ink2 != nil {
		return envvar.Getenv("MEMDOORLLM_ROWS_IN_USE") != "0"
	}
	return rowsInUse
}

// rowsOfReplies is the rows an Inkling 2 step stacks: the slots up to the
// last one that holds a reply, the prompts waiting behind it counted in. A
// conversation that waits past them keeps its own caches. 1, 2, 4 or 8
// rows, then every slot; the count comes down only while no reply decodes.
func (e *Engine) rowsOfReplies() int {
	if permRows && (e.permShort == 0 || e.inklingLongest() < e.permShort) {
		e.rowsHeld = len(e.slots)
		return e.rowsHeld
	}
	hi, busy, decoding := 0, 0, false
	for i := range e.slots {
		if e.slotBusy[i] || i == e.beginning {
			hi = i + 1
			busy++
			decoding = decoding || (e.slotBusy[i] && i != e.beginning)
		}
	}
	// A prompt waiting takes the first free slot, one below hi while there
	// is one. Counted past hi, 8 agents with one prompt waiting were 9 rows
	// and went to every slot: 166 tok/s to 114 (RTX 5090, 2026-12-07).
	need := e.rowsToStack(hi, busy, e.inklingLongest)
	switch {
	case need > e.rowsHeld:
		e.rowsHeld = need
	case !decoding:
		e.rowsHeld = max(need, 1)
	}
	return e.rowsHeld
}

// rowsToStack is the rows a step stacks for the slots up to hi, busy of
// them, the longest conversation at longest() tokens: the prompts waiting
// counted in, unless their pools would pass the budget.
func (e *Engine) rowsToStack(hi, busy int, longest func() int) int {
	need := inklingRows(min(len(e.slots), max(hi, busy+e.promptsWaiting)), len(e.slots))
	if e.promptsWaiting > 0 && e.poolBudget > 0 && e.ink2.PoolBytes(need, longest()) > e.poolBudget {
		// The prompts waiting are counted in so that they join rows already
		// pooled; rows for them that would not fit beside these replies'
		// failed the step that pooled them: 20 prompts of up to 16,384
		// tokens, the first step's pools 13.4 GiB with 14.8 free.
		need = inklingRows(min(len(e.slots), hi), len(e.slots))
	}
	return need
}

// permRows (MEMDOORLLM_INKLING_PERM_ROWS=1): the pools hold
// every slot from the first step on and are kept when the last row leaves.
var permRows = envvar.Getenv("MEMDOORLLM_INKLING_PERM_ROWS") == "1"

// rowsFew is the most rows an Inkling 2 step stacks short of every slot
// (rowsOfReplies).
const rowsFew = 8

// inklingRows is the rows an Inkling 2 step stacks for n in use among
// slots: 1, 2, 4 or 8, then every slot. Past a few rows, every slot at
// once: rows that grow while replies decode are taken back and pooled
// again, and with the device nearly full a row that cannot be given back
// is dropped, its reply with it. A burst of 40 after 15 conversations grew
// 8, 16, 32, 40: a reply at token 1,144 went on over a cache of 5, and
// every step was recorded again, 1.9 s each (RTX 5090, 2026-12-07). At a
// few rows there is room to give them back.
func inklingRows(n, slots int) int {
	switch {
	case n > rowsFew:
		return slots
	case n > 2:
		return min((n+3)/4*4, slots) // 3 slots in use of 3 are 3 rows, not 4
	}
	return n
}

// inklingLongest is the most tokens a reply of the rows an Inkling 2 step
// stacks holds by its end: the busy slots' and the prompt's being begun.
func (e *Engine) inklingLongest() int {
	n := e.beginNeed
	for i, busy := range e.slotBusy {
		if busy {
			n = max(n, e.slotTokens[i])
		}
	}
	return n
}

// poolRoom: on Inkling 2's fixed rows, an error wrapping ErrNoRoom when the
// pools of the rows a step stacks, once slot holds a reply of need tokens,
// would pass e.poolBudget beside the replies decoding: the prompt waits for
// one of them to end, as one past the token budget does. Before, it was
// admitted and pooling failed every reply: 20 prompts with up to 16,384
// tokens each asked for 13.4 GiB of pools with 14.8 free (RTX 5090).
func (e *Engine) poolRoom(slot, need int) error {
	if e.ink2 == nil || e.poolBudget <= 0 || !e.fixedRowsOn() || e.tokensHeld() == 0 {
		return nil
	}
	hi, busy, longest := slot+1, 1, need
	for i, b := range e.slotBusy {
		if b && i != slot {
			hi, busy, longest = max(hi, i+1), busy+1, max(longest, e.slotTokens[i])
		}
	}
	rows := max(e.rowsHeld, inklingRows(min(len(e.slots), max(hi, busy)), len(e.slots)))
	if b := e.ink2.PoolBytes(rows, longest); b > e.poolBudget {
		return fmt.Errorf("%w: pools of %d rows of up to %d tokens, %.1f GiB, pass the %.1f GiB the device holds for them, and replies decode",
			ErrNoRoom, rows, longest, float64(b)/(1<<30), float64(e.poolBudget)/(1<<30))
	}
	return nil
}

// stackFree is the backend's free device memory, -1 unknown
// (engine.DeviceMemory); a test sets another.
var stackFree = func(b engine.Backend) int64 {
	if dm, ok := b.(engine.DeviceMemory); ok {
		return dm.DeviceFree()
	}
	return -1
}

// stackRoom: on Inkling 2's fixed rows before the first step, an error
// wrapping ErrNoRoomUntilStep when that step could not pool the rows beside
// the caches the conversations begun hold. vLLM admits a prompt only when
// its KV blocks can be allocated. Here a conversation read keeps caches of
// its own, every token of every visit, until the first step copies it into
// its row of the pools. That step makes the pools visit by visit and frees
// each visit's caches once copied, so the caches to read, and then the
// pools, must each fit in the device's free memory with one visit's pool
// beside them. 33 prompts of 1,139 tokens held 10.7 GB of caches before the
// first step, the device was full, and the step's first pool failed every
// reply (a burst of 40 on Inkling 2 Mini, RTX 5090). The prompt waits for
// that step, not for a reply to end. Once rows are pooled nothing is
// checked: the device's free memory counts the tensors the collector has
// not finalized as held, and checking the steps that stack more rows
// refused one prompt in 25 steps (a burst of 40: 435 tok/s, 640 without).
func (e *Engine) stackRoom(slot, need, reading int) error {
	if e.ink2 == nil || e.poolBudget <= 0 || !e.fixedRowsOn() || e.tokensHeld() == 0 {
		return nil
	}
	own := 0 // tokens the conversations begun hold in caches of their own
	hi, busy, longest := slot+1, 1, need
	for i, b := range e.slotBusy {
		if s := e.slots[i]; s != nil && s.Lent() {
			return nil // rows are pooled
		}
		if b && i != slot {
			hi, busy, longest = max(hi, i+1), busy+1, max(longest, e.slotTokens[i])
			own += len(e.slotPrompt[i]) // a session's IDs are the turn before until its reply ends
		}
	}
	rows := e.rowsToStack(hi, busy, func() int { return longest })
	free := stackFree(e.bk)
	if free < 0 {
		return nil
	}
	pools, toRead, holds := e.ink2.PoolBytes(rows, longest), e.ink2.CacheBytes(reading), e.ink2.CacheBytes(own)
	margin := e.ink2.VisitPoolBytes(rows, longest) + int64(workingBytes)
	if toRead+margin <= free && pools+margin <= free+holds {
		return nil
	}
	return fmt.Errorf("%w: pools of %d rows, %.1f GiB, beside %.1f GiB of caches held and %.1f to read, %.1f GiB free",
		ErrNoRoomUntilStep, rows, float64(pools)/(1<<30), float64(holds)/(1<<30), float64(toRead)/(1<<30), float64(free)/(1<<30))
}

// promptPieces is the chunk a prompt read with no step between its pieces
// takes on fixed rows that replay their steps: four slices, not the memory
// free at the moment (the backend's own size, 0). In a burst that was small
// pieces, 40 prompts read in 39 to 44 s against 27; a lone prompt of 838
// tokens on Inkling 2 Mini was read in pieces of 512 and 326 once the pools
// had grown, 262–289 ms against 176–216 whole (RTX 5090).
func (e *Engine) promptPieces() int {
	if prefillSlice > 0 && e.replaysRows() && e.fixedRowsOn() {
		return 4 * prefillSlice
	}
	return 0
}

// slicesHelp reports whether reading slot's prompt in slices buys
// anything: a reply is decoding, which the steps between the slices keep
// moving, and no other prompt waits. Each slice is a forward of its own,
// about 85 ms on Inkling 2 Mini whatever its tokens (RTX 5090): with
// nothing decoding they only delay the first token, 0.68 s to 0.85 for
// 1,138 tokens, and with prompts waiting each one waits for every slice
// before it, a burst of 40 read in 32.5 s where whole prompts took 27.1.
// As on moving rows, which slice only with no prompt waiting (slicesOn).
// MEMDOORLLM_SLICE_ALWAYS=1 slices every prompt.
func (e *Engine) slicesHelp(slot int) bool {
	if sliceAlways {
		return true
	}
	if e.promptsWaiting > 0 {
		return false
	}
	for i, busy := range e.slotBusy {
		if busy && i != slot {
			return true
		}
	}
	return false
}

var sliceAlways = envvar.Getenv("MEMDOORLLM_SLICE_ALWAYS") == "1"

// replaysRows reports that the decoder can tell whether a step on rows in
// place is a recorded step run again (qwen.RowsWouldReplay). The blocks
// that step the replies while a prompt is read ask for this, not for a
// model: a prompt read in slices with a step between them (prefillSlice).
func (e *Engine) replaysRows() bool {
	_, ok := e.slotDecoder.(interface {
		ReplaysRows(offsets []int, caches [][]qwen.LayerCache, on []bool) bool
	})
	return ok
}

// StackFirst reports that the replies begun should take a step before
// another prompt is read: on rows in place with nothing stacked yet. That
// step stacks the rows in use, empty ones for the prompts waiting, and
// each prompt read after it joins its row in place, its own caches freed
// as it does. With every prompt of a burst read first, the first step
// stacked them all at once: 20 prompts of 3,000 tokens held 4.1 GB of
// caches, 4.4 GB of pools beside them and a graph of 3.25 GB, and every
// reply failed for room (RTX 5090, the 27B, 2026-12-07, finding 157).
func (e *Engine) StackFirst() bool {
	for _, g := range e.others {
		if g.StackFirst() {
			return true
		}
	}
	if !e.fixedRowsOn() || !e.deltaRows() || !stackFirst {
		return false
	}
	busy := false
	for i, s := range e.slots {
		if s != nil && s.Lent() {
			return false
		}
		busy = busy || e.slotBusy[i]
	}
	return busy
}

// stackFirst is MEMDOORLLM_STACK_FIRST=0 to turn StackFirst off.
var stackFirst = envvar.Getenv("MEMDOORLLM_STACK_FIRST") != "0"

// rowsInUse is MEMDOORLLM_ROWS_IN_USE=1: rows in place stack the slots in
// use, by fours, not every slot. Off by default: the stacks then grow
// while conversations are held, and each growth holds the old rows, the new
// pools and a step's graph at once. Two groups of 8 agents one after the
// other: 22.0 GB held, 3.8 GB of pools and a step of 3.25 GB to grow to 20
// rows, no room and a SIGSEGV (RTX 5090, the 27B, 2026-12-07, finding
// 157). Every slot stacked once, nothing grows.
var rowsInUse = envvar.Getenv("MEMDOORLLM_ROWS_IN_USE") == "1"

// packSlots moves the last replies into the free slots before them
// (engine.RowPrefix on fixed rows): the replies are then the first slots,
// the ones a step computes. A free slot's conversation moves to the slot
// the reply left, its rows with it. rs are the replies being decoded.
func (e *Engine) packSlots(rs []Reply) {
	sw, ok := e.slotDecoder.(interface{ SwapRows(i, j int) })
	if !ok {
		return
	}
	for {
		free, last := -1, -1
		for i, busy := range e.slotBusy {
			if busy {
				last = i
			} else if free < 0 {
				free = i
			}
		}
		if free < 0 || last < free {
			return
		}
		if !slices.ContainsFunc(rs, func(r Reply) bool { return r.(*chatGen).slot == last }) {
			return // a reply not in this step holds the slot: its slot is not ours to change
		}
		t := time.Now()
		// The rows stacked, not every slot: a join is checked against the
		// stacks' rows, and with 8 of 20 stacked every pack failed and
		// stacked the rows again, 15 times in 10 s of 8 agents, until the
		// device was full (a SIGSEGV, 2026-12-07; main since #216).
		rows := e.rowsInUse()
		if last >= len(rows) {
			return
		}
		swapped, joined := qwen.SwapRows(e.bk, rows, free, last)
		if !swapped {
			return
		}
		e.slotBusy[free], e.slotBusy[last] = true, false
		e.slotTokens[free], e.slotTokens[last] = e.slotTokens[last], 0
		e.slotUsed[free], e.slotUsed[last] = e.slotUsed[last], e.slotUsed[free]
		e.slotFirst[free], e.slotFirst[last] = e.slotFirst[last], e.slotFirst[free]
		e.slotPrompt[free], e.slotPrompt[last] = e.slotPrompt[last], nil
		for _, r := range rs {
			if c := r.(*chatGen); c.slot == last {
				c.slot = free
			}
		}
		sw.SwapRows(free, last)
		if !joined {
			e.restackSlots(fmt.Sprintf("the conversation moved from slot %d could not join slot %d", free, last))
			e.slotStats.add("pack failed", time.Since(t))
			return
		}
		e.slotPacks++
		e.slotStats.add("pack", time.Since(t))
	}
}

// ResetSessions drops every session's conversation and the batch's
// recorded step, after an engine call failed partway (out of device
// memory): a session's caches may hold a prefill or a step that never
// ended. Each session reads its next prompt from the first token.
func (e *Engine) ResetSessions() {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	for _, g := range e.others {
		g.resetSessions()
	}
	e.resetSessions()
}

func (e *Engine) resetSessions() {
	e.drainSteps()
	if a, ok := e.bk.(interface{ AbortStep() }); ok {
		a.AbortStep()
	}
	if e.slotDecoder != nil {
		e.slotDecoder.Drop()
	}
	for _, s := range append([]*qwen.Session{e.session, e.utilSession}, e.slots...) {
		if s != nil {
			s.Reset(e.bk)
		}
	}
	for i := range e.slotBusy {
		e.slotBusy[i] = false
		e.slotTokens[i] = 0
		e.slotFirst[i] = 0
		e.slotPrompt[i] = nil
	}
	e.slotStep, e.rowOrder, e.paused, e.pausedBeside = nil, nil, nil, nil
	if sw, ok := e.bk.(engine.Sweeper); ok {
		sw.Sweep()
	}
	if e.elastic != nil && e.q35 != nil {
		// The store as it began, empty: one that had taken the whole device
		// failed the next request as it did the last (#552).
		if n, _ := e.q35.Cells(); n >= e.elastic.start && !e.q35.ResizeCells(e.bk, e.elastic.start) {
			log.Printf("memdoorllm: the store of cells stays at %d tokens after a failure", n)
		}
	}
}

// FinishChat ends a reply, done or not, frees its slot and returns its text.
func (e *Engine) FinishChat(r Reply) string {
	c := r.(*chatGen)
	g := c.group(e)
	text, _ := g.reply(g.finishSlot(c), c.opened)
	return text
}

// everyReplyDone reports whether the last step's replies, two at least,
// have all ended.
func (e *Engine) everyReplyDone() bool {
	if len(e.stepReplies) < 2 {
		return false
	}
	for _, r := range e.stepReplies {
		if !r.Done() {
			return false
		}
	}
	return true
}

// rowCopySpare is the device memory left free beside a row's copy, with an
// eighth of the copy: the graph that copies computes nothing else.
const rowCopySpare = 64 << 20

// takeRowBack takes the row of slot's reply, which ended, out of the batch,
// and reports whether its conversation was dropped for it. The row's copy
// is for the conversation's next turn, and needs its size beside the stacks
// it is copied from: a Qwen4-35B-A3B reply that ended at the 75,428 tokens an
// RTX 3090 holds asked 1,720 MiB of 237, and the engine failed with the
// reply whole and not yet sent (#515). Without that room the row comes back
// a few layers at a time when no other reply decodes (settleSlots), and
// without room for that the conversation is dropped, to be read again.
func (e *Engine) takeRowBack(slot int) (dropped bool) {
	tokens := e.slotTokensHeld(slot)
	need, free := int64(tokens)*rowTokenBytes, stackFree(e.bk)
	if need == 0 || free < 0 || need+need/8+rowCopySpare <= free+e.waitingBytes() {
		e.settleStep(slot)
		return false
	}
	alone := true
	for i, busy := range e.slotBusy {
		alone = alone && (!busy || i == slot)
	}
	if layers := len(e.slots[slot].Caches); alone && layers > 0 && 4*qwen.MoveChunk+need/int64(layers) <= free {
		log.Printf("memdoorllm: the reply on slot %d ended whole; its conversation (%d tokens, %d MiB) comes back a few layers at a time, %d MiB are free",
			slot, tokens, need>>20, free>>20)
		e.settleSlots()
		return false
	}
	log.Printf("memdoorllm: the reply on slot %d ended whole; its conversation (%d tokens) is dropped, and read again at its next call: keeping it takes %d MiB, %d are free",
		slot, tokens, need>>20, free>>20)
	e.slotDecoder.Settle()
	qwen.DropRow(e.bk, e.slots, slot)
	e.slotStep = nil
	return true
}

// slotTokensHeld is how many tokens slot's caches hold.
func (e *Engine) slotTokensHeld(slot int) int {
	n := 0
	for _, c := range e.slots[slot].Caches {
		if kv, ok := c.(*qwen.KVCache); ok {
			n = max(n, kv.Len())
		}
	}
	return n
}

// waitingBytes is at least what giveUpWaiting can free, counted at two
// bytes an element, the least a cache holds on a device.
func (e *Engine) waitingBytes() int64 {
	var n int64
	for _, t := range e.waitingHeld() {
		k := int64(2)
		for _, d := range t.Shape() {
			k *= int64(d)
		}
		n += k
	}
	return n
}

// finishSlot is FinishChat's part on the engine: the reply's tokens.
func (e *Engine) finishSlot(c *chatGen) []int32 {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	dropped := false
	if i := slices.IndexFunc(e.paused, func(p *chatGen) bool { return p == c }); i >= 0 {
		// Ended while it was paused: no row to take back, nothing held.
		e.paused = slices.Delete(e.paused, i, i+1)
		dropped = true
	} else if e.moveRowsOn() {
		t := time.Now()
		qwen.LogPipe(fmt.Sprintf("engine: finish slot %d", c.slot))
		switch {
		case e.allReleased:
			// Its row came back with the others'.
		case e.everyReplyDone():
			// Every reply of the batch ended on this step: the rows come
			// back a few layers at a time, each layer's stack or pool
			// freed before the next (settleSlots). One reply at a time,
			// the 20th row was taken back beside the pools of all 20 and
			// the 19 copies before it: 32.0 GB on a 32 GB card with the
			// 27B, 28.2 this way (finding 147).
			e.settleSlots()
			e.allReleased = true
		default:
			dropped = e.takeRowBack(c.slot) // the batch loses this row; the others stay stacked
		}
		e.slotStats.add("settle", time.Since(t))
	} else if !e.fixedRowsOn() {
		t := time.Now()
		e.settleSlots() // the batch loses a row
		e.slotStats.add("settle", time.Since(t))
	}
	e.slotBusy[c.slot] = false
	e.slotTokens[c.slot] = 0
	e.slotPrompt[c.slot] = nil
	toks := c.g.Finish()
	if dropped {
		e.slots[c.slot].IDs = nil // Finish named the tokens of caches it no longer has
		e.slotFirst[c.slot] = 0
	}
	if e.moveRowsOn() && !slices.Contains(e.slotBusy, true) {
		// The last reply of the batch: its stacks and pools have no row
		// left and went unfreed until the next request's first sweep. 20
		// replies of the 27B that ended on one step left 29.3 GB held on a
		// 32 GB card (finding 147).
		if sw, ok := e.bk.(engine.Sweeper); ok {
			sw.Sweep()
		}
	}
	return toks
}

// rowsKept is the rows' order for a step over now, after one over before
// (slots, in their rows' order): a slot of both keeps its row, a row that
// left is taken by the last row, and the new slots come after, so a
// change moves as few rows as left (engine.RoomyRows).
func rowsKept(before, now []int) []int {
	rows := append(make([]int, 0, len(now)), before...)
	for i := 0; i < len(rows); {
		if slices.Contains(now, rows[i]) {
			i++
			continue
		}
		rows[i] = rows[len(rows)-1]
		rows = rows[:len(rows)-1]
	}
	for _, s := range now {
		if !slices.Contains(rows, s) {
			rows = append(rows, s)
		}
	}
	return rows
}
