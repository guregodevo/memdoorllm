package llm

import (
	"fmt"
	"log"
	"strconv"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// rowGroups is MEMDOORLLM_ROW_GROUPS=N: the slots are N row groups, each its
// own batch and recorded step, stepped one after the other (vLLM's
// pipeline parallelism, a batch for each stage). Over several GPUs (#448) a
// step of one group runs its first device's layers while the next group's
// runs the second's, and so on: the devices work at once, where one batch
// keeps each waiting for the others. Each step is launched ahead
// (engine.GPUPipe): a group's tokens are collected and its next step queued
// while the other groups' steps run. At most one group a device.
var rowGroups = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_ROW_GROUPS"))
	return n
}()

// gpuDevices is the GPUs the ggml backend splits a model over
// (MEMDOORLLM_GGML_DEVICES), 1 when not set.
func gpuDevices() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_DEVICES"))
	return max(n, 1)
}

// splitGroups makes the row groups after the first on the first BeginChat,
// for n slots: as many as rowGroups, the backend's devices and n/2 allow
// (two slots a group at least), the slots shared out evenly, the engine's
// own group taking what is left over. Qwen3.5's family only, over two
// devices and more: on one the groups only cut each step's rows (one
// RTX 3090, two groups, 40 short: 401.8 tok/s and a first token of 18.7 s).
func (e *Engine) splitGroups(n int) {
	if rowGroups < 2 || e.lead != nil || len(e.others) > 0 || !e.deltaRows() {
		return
	}
	d, ok := e.bk.(interface{ Devices() int })
	if !ok {
		return
	}
	g := min(rowGroups, d.Devices(), n/2)
	if g < 2 {
		return
	}
	each := n / g
	for range g - 1 {
		t := &Engine{bk: e.bk, window: e.window, tok: e.tok, mtype: e.mtype, stops: e.stops, vocab: e.vocab,
			modelDir: e.modelDir, experts: e.experts, q35: e.q35, ink2: e.ink2, ink: e.ink, poolBudget: e.poolBudget,
			lead: e, groupSlots: each}
		t.st = e.st
		t.session = e.newSlotSession()()
		e.others = append(e.others, t)
	}
	e.groupSlots = n - each*(g-1)
	for _, t := range e.others {
		defer t.slotSessions()
	}
}

// groups is every row group, the engine's own first; just e with one.
func (e *Engine) groups() []*Engine {
	if e.lead != nil {
		return e.lead.groups()
	}
	return append([]*Engine{e}, e.others...)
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
// already given to group k (nil: none): the group holding its
// conversation, else the one with fewest replies, of those with a free
// slot.
func (e *Engine) groupFor(ids []int32, taken []int) *Engine {
	gs := e.groups()
	if len(gs) == 1 {
		return e
	}
	took := func(k int) int {
		if k < len(taken) {
			return taken[k]
		}
		return 0
	}
	free := func(k int) int { return len(gs[k].slots) - gs[k].busySlots() - took(k) }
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
	pick, load := 0, -1
	for k, g := range gs {
		if free(k) <= 0 {
			continue
		}
		if l := g.busySlots() + took(k); load < 0 || l < load {
			pick, load = k, l
		}
	}
	return gs[pick]
}

// groupIndex is g's place in gs, -1 for none.
func groupIndex(gs []*Engine, g *Engine) int {
	for k := range gs {
		if gs[k] == g {
			return k
		}
	}
	return -1
}

// stepGroups is StepChats over the row groups: each group's replies, in
// their order, stepped by their group, one group's launched before the
// next one's is collected.
func (e *Engine) stepGroups(rs []Reply) {
	gs := e.groups()
	by := make([][]Reply, len(gs))
	for _, r := range rs {
		if k := groupIndex(gs, r.(*chatGen).group(e)); k >= 0 {
			by[k] = append(by[k], r)
		}
	}
	if groupLog && len(gl.t) != len(gs) {
		gl = groupTimes{t: make([]time.Duration, len(gs))}
	}
	t0 := time.Now()
	for k, g := range gs {
		t := time.Now()
		if len(by[k]) > 0 {
			g.stepChats(by[k])
		}
		if groupLog {
			gl.t[k] += time.Since(t)
		}
	}
	if !groupLog {
		return
	}
	if !gl.last.IsZero() {
		gl.out += t0.Sub(gl.last)
	}
	gl.last = time.Now()
	if gl.n++; gl.n == 200 {
		rows, each := make([]string, len(gs)), make([]string, len(gs))
		for k := range gs {
			rows[k] = strconv.Itoa(len(by[k]))
			each[k] = fmt.Sprintf("%.2f", ms(gl.t[k])/200)
		}
		log.Printf("row groups: 200 rounds of %s rows, a round: the groups %s ms, outside %.2f",
			strings.Join(rows, "+"), strings.Join(each, ", "), ms(gl.out)/200)
		gl = groupTimes{t: make([]time.Duration, len(gs)), last: gl.last}
	}
}

// groupLog is MEMDOORLLM_GROUP_LOG=1: where a round of the groups goes.
var groupLog = envvar.Getenv("MEMDOORLLM_GROUP_LOG") == "1"

type groupTimes struct {
	t    []time.Duration // each group's steps
	out  time.Duration   // between rounds
	n    int
	last time.Time
}

var gl groupTimes

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// beginGroups is BeginChats over the row groups: each prompt given a group
// (groupFor), each group's prompts begun together.
func (e *Engine) beginGroups(qs []encodedChat, errs []error) ([]Reply, []error) {
	gs := e.groups()
	at := make([][]int, len(gs))
	taken := make([]int, len(gs))
	for i, q := range qs {
		if errs[i] != nil {
			continue
		}
		if k := groupIndex(gs, e.groupFor(q.ids, taken)); k >= 0 {
			at[k] = append(at[k], i)
			taken[k]++
		}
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
	for _, g := range gs {
		g.promptsWaiting = max(waiting-len(qs), 0) + sentBack(errs)
	}
	return rs, errs
}

// giveUpAny is the backend's call for room with several row groups: each
// group's idle conversations in turn. A conversation that is a row of a
// group's step in flight is a row of a stack, which giveUpWaiting leaves
// where it is.
func (e *Engine) giveUpAny() []engine.Tensor {
	for _, g := range e.groups() {
		if ts := g.giveUpWaiting(); len(ts) > 0 {
			return ts
		}
	}
	return nil
}
