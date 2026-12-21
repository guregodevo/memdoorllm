package llm

import (
	"log"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// rowGroups is MEMDOORLLM_ROW_GROUPS=2: the slots are two row groups, each its
// own batch and recorded step, stepped one after the other (vLLM's
// pipeline parallelism, a batch for each stage). Over two GPUs (#448) a step
// of one group runs its first device's layers while the other group's runs
// the second's: the devices work at once, where one batch keeps each
// waiting half the step. Each step is launched ahead (engine.GPUPipe): a
// group's tokens are collected and its next step queued while the other
// group's step runs.
var rowGroups = envvar.Getenv("MEMDOORLLM_ROW_GROUPS") == "2"

// splitGroups makes the second row group on the first BeginChat, for n
// slots: the engine keeps n-n/2 of them, its twin n/2. Qwen3.5's family
// only, at 4 slots and more, over two devices and more: on one the groups
// only halve each step's rows (one RTX 3090, 40 short: 401.8 tok/s and a
// first token of 18.7 s).
func (e *Engine) splitGroups(n int) {
	if !rowGroups || e.lead != nil || e.twin != nil || !e.deltaRows() || n < 4 {
		return
	}
	if d, ok := e.bk.(interface{ Devices() int }); !ok || d.Devices() < 2 {
		return
	}
	t := &Engine{bk: e.bk, window: e.window, tok: e.tok, mtype: e.mtype, stops: e.stops, vocab: e.vocab,
		modelDir: e.modelDir, experts: e.experts, q35: e.q35, ink2: e.ink2, ink: e.ink, poolBudget: e.poolBudget,
		lead: e, groupSlots: n / 2}
	t.st = e.st
	t.session = e.newSlotSession()()
	e.twin, e.groupSlots = t, n-n/2
	defer t.slotSessions()
}

// peer is the other row group, nil with one.
func (e *Engine) peer() *Engine {
	if e.twin != nil {
		return e.twin
	}
	return e.lead
}

// group is the row group that holds c's slot.
func (c *chatGen) group(e *Engine) *Engine {
	if c.grp != nil {
		return c.grp
	}
	return e
}

// busySlots is how many of the group's slots hold a reply.
func (e *Engine) busySlots() int {
	n := 0
	for _, b := range e.slotBusy {
		if b {
			n++
		}
	}
	return n
}

// groupFor is the row group a prompt of ids begins in, taken[k] prompts
// already given to group k: the group holding its conversation, else the
// one with fewer replies, of those with a free slot.
func (e *Engine) groupFor(ids []int32, taken [2]int) *Engine {
	if e.twin == nil {
		return e
	}
	gs := [2]*Engine{e, e.twin}
	free := func(k int) int { return len(gs[k].slots) - gs[k].busySlots() - taken[k] }
	best, bestLen := -1, 0
	for k, g := range gs {
		if free(k) <= 0 {
			continue
		}
		for i, s := range g.slots {
			if g.slotBusy[i] || s == nil {
				continue
			}
			if n := sharedPrefix(s.IDs, ids); g.sameConversation(i, n) && n > bestLen {
				best, bestLen = k, n
			}
		}
	}
	if best >= 0 {
		return gs[best]
	}
	a, b := gs[0].busySlots()+taken[0], gs[1].busySlots()+taken[1]
	if free(1) > 0 && (b < a || free(0) <= 0) {
		return gs[1]
	}
	return gs[0]
}

// stepGroups is StepChats over two row groups: each group's replies, in
// their order, stepped by their group, the first group's launched before
// the second's is collected.
func (e *Engine) stepGroups(rs []Reply) {
	var a, b []Reply
	for _, r := range rs {
		if r.(*chatGen).group(e) == e {
			a = append(a, r)
		} else {
			b = append(b, r)
		}
	}
	t0 := time.Now()
	if len(a) > 0 {
		e.stepChats(a)
	}
	t1 := time.Now()
	if len(b) > 0 {
		e.twin.stepChats(b)
	}
	if groupLog {
		gl.a += t1.Sub(t0)
		gl.b += time.Since(t1)
		if !gl.last.IsZero() {
			gl.out += t0.Sub(gl.last)
		}
		gl.last = time.Now()
		if gl.n++; gl.n == 200 {
			log.Printf("row groups: 200 rounds of %d+%d rows, a round: first group %.2f ms, second %.2f, outside %.2f",
				len(a), len(b), ms(gl.a)/200, ms(gl.b)/200, ms(gl.out)/200)
			gl = groupTimes{last: gl.last}
		}
	}
}

// groupLog is MEMDOORLLM_GROUP_LOG=1: where a round of the two groups goes.
var groupLog = envvar.Getenv("MEMDOORLLM_GROUP_LOG") == "1"

type groupTimes struct {
	a, b, out time.Duration
	n         int
	last      time.Time
}

var gl groupTimes

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// beginGroups is BeginChats over two row groups: each prompt given a group
// (groupFor), each group's prompts begun together.
func (e *Engine) beginGroups(qs []encodedChat, errs []error) ([]Reply, []error) {
	gs := [2]*Engine{e, e.twin}
	var at [2][]int
	var taken [2]int
	for i, q := range qs {
		if errs[i] != nil {
			continue
		}
		k := 0
		if e.groupFor(q.ids, taken) == e.twin {
			k = 1
		}
		at[k] = append(at[k], i)
		taken[k]++
	}
	rs := make([]Reply, len(qs))
	waiting := e.promptsWaiting
	for k, g := range gs {
		if len(at[k]) == 0 {
			continue
		}
		sub, subErrs := make([]encodedChat, len(at[k])), make([]error, len(at[k]))
		ids := make([][]int32, len(at[k]))
		for j, i := range at[k] {
			sub[j], ids[j] = qs[i], qs[i].ids
		}
		g.drainSteps()
		g.dropIdle(ids)
		g.promptsWaiting = max(waiting-len(qs), 0) + len(sub)
		got, gotErrs := g.beginAll(sub, subErrs)
		for j, i := range at[k] {
			rs[i], errs[i] = got[j], gotErrs[j]
		}
	}
	e.promptsWaiting, e.twin.promptsWaiting = max(waiting-len(qs), 0)+sentBack(errs), max(waiting-len(qs), 0)+sentBack(errs)
	return rs, errs
}

// giveUpEither is the backend's call for room with two row groups: the
// engine's idle conversations first, then the twin's. A conversation that
// is a row of the twin's step in flight is a row of a stack, which
// giveUpWaiting leaves where it is.
func (e *Engine) giveUpEither() []engine.Tensor {
	if ts := e.giveUpWaiting(); len(ts) > 0 {
		return ts
	}
	return e.twin.giveUpWaiting()
}
