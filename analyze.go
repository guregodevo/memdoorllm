package llm

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// AnalyzeShape is one load Analyze runs: Streams conversations decoded
// together, each a prompt of about Tokens tokens and a reply of Reply.
type AnalyzeShape struct{ Streams, Tokens, Reply int }

// analyzeShapes are the loads Analyze runs when it is given none: each
// number of streams at each length from a short conversation to the
// model's window (those past it left out), so that the memory model's fit
// sees streams and tokens vary apart (PlanStats.MemModel) and a plan for a
// long context is read from loads, not drawn out of short ones. Short
// replies. Run from the smallest; none at least as large as one the device
// had no room for is tried.
func analyzeShapes(window int) []AnalyzeShape {
	var s []AnalyzeShape
	for _, n := range []int{1, 2, 4, 8, 16, 24, 32} {
		for _, t := range []int{256, 2048, 8192, 32768, 131072} {
			if window <= 0 || t+analyzeReply <= window {
				s = append(s, AnalyzeShape{n, t, analyzeReply})
			}
		}
	}
	return s
}

// analyzeReply is the tokens a load's replies decode.
const analyzeReply = 32

// Analyze measures what a plan is made from, as a database's ANALYZE
// (#500): it opens the model in modelDir with as many slots as the largest
// of shapes (analyzeShapes for none), runs each load in this process (its
// prompts begun, its replies stepped together to their end, then
// finished), reads the devices' memory in use from the backend before the
// load and after each prompt and step, and keeps a point a load (MemPoint)
// in the checkpoint's statistics for this card (PlanStats.Save), where a
// server's opening (resolveMeasured) and a plan (Explain) read them. A load
// the device has no room for is kept as such, and ends the run: the fit
// leaves it out. The planner calls it when it has no fit (Explain), and a
// server opening with none (OpenPlanned);
// so does memdoorllm analyze run. It measures a GPU: on the CPU it fails.
// log, when not nil, gets a line a load.
func Analyze(modelDir string, shapes []AnalyzeShape, log io.Writer) (PlanStats, error) {
	if len(shapes) == 0 {
		shapes = analyzeShapes(ContextLength(modelDir))
	}
	most := 0
	for _, s := range shapes {
		most = max(most, s.Streams)
	}
	// The slots the loads need, no budget and the constants: what is
	// measured is the memory, not a plan's limits on it.
	defer setForAnalyze(map[string]string{
		"MEMDOORLLM_PARALLEL":     strconv.Itoa(most),
		"MEMDOORLLM_TOKEN_BUDGET": "0",
		"MEMDOORLLM_PLAN_STATS":   "0",
	})()
	keepParallel, keepBudget := parallel, tokenBudget
	parallel, tokenBudget = most, 0
	defer func() { parallel, tokenBudget = keepParallel, keepBudget }()

	e, err := Open(modelDir)
	if err != nil {
		return PlanStats{}, err
	}
	defer e.Close()
	d, ok := e.bk.(interface {
		DeviceTotal() int64
		DeviceFree() int64
	})
	if !ok || d.DeviceTotal() <= 0 {
		return PlanStats{}, errors.New("llm: analyze measures a GPU's memory, and this backend has none")
	}
	total, devices := e.DeviceBytes()
	used := func() int64 { return total - d.DeviceFree() }
	stats := LoadPlanStats(modelDir, total, devices)
	stats.Model, stats.Points = modelDir, nil
	// The smallest load first: ggml-cuda's pool of temporaries keeps what
	// it grew to, so a load after a larger one would read the larger's
	// peak; in this order what an earlier load left is no more than the
	// next needs. A load the device has no room for ends the run having
	// measured the rest.
	shapes = slices.Clone(shapes)
	slices.SortStableFunc(shapes, func(a, b AnalyzeShape) int {
		return cmp.Compare(a.Streams*(a.Tokens+a.Reply), b.Streams*(b.Tokens+b.Reply))
	})
	// What is in use with the model loaded and nothing served: one base for
	// every load, as the fit reads it.
	// The JIT's tuning first, to the end: the loads then meet the kernels
	// a tuned server runs, and no step of theirs tunes a site (a timing
	// round's batch was the largest of every step it ran in).
	seen := map[engine.Backend]bool{}
	for _, g := range e.groups() {
		kt, ok := g.bk.(engine.KernelTuner)
		if !ok || seen[g.bk] {
			continue
		}
		seen[g.bk] = true
		t0 := time.Now()
		stats.Kernels = append(stats.Kernels, kt.JITTuneAll(analyzeTuneLimit)...)
		if log != nil {
			fmt.Fprintf(log, "analyze: the JIT tuned in %.1f s: %s\n", time.Since(t0).Seconds(), kernelsSaid(stats.Kernels))
		}
	}
	// Each result's code named, for what a peak held: a stack read an op,
	// which a measuring run affords.
	for _, g := range e.groups() {
		if r, ok := g.bk.(engine.PeakReader); ok {
			r.TraceSites(true)
		}
	}
	base := used()
	if log != nil {
		fmt.Fprintf(log, "analyze: base %.2f GB in use, held %s\n", float64(base)/1e9, heldSaid(e.MemoryMetrics().Held))
	}
	var refused []AnalyzeShape
	for i, s := range shapes {
		if slices.ContainsFunc(refused, func(r AnalyzeShape) bool { return s.Streams >= r.Streams && s.Tokens >= r.Tokens }) {
			continue // no smaller than a load the device had no room for
		}
		p, said, err := e.analyzeLoad(s, i, base, used)
		// Every load from the same base: no conversation of one stays on
		// the device for the next (dropIdle's way), and one that failed
		// leaves nothing half done (a reset, as the server does after an
		// engine failure).
		if p.NoRoom > 0 {
			e.ResetSessions()
		} else {
			for _, g := range e.groups() {
				g.dropAllIdle()
			}
		}
		if err != nil {
			return stats, err
		}
		if p.Tokens == 0 {
			p.Tokens = s.Tokens + s.Reply // none finished: the load asked for
		}
		stats.Points = append(stats.Points, p)
		if log != nil {
			fmt.Fprintf(log, "analyze: %d streams of %d tokens: %.2f -> %.2f GB in use%s; held at the peak %s\n",
				p.Streams, p.Tokens, float64(p.Base)/1e9, float64(p.Peak)/1e9, noRoomSaid(p.NoRoom), heldSaid(p.Held))
			for _, ph := range []struct {
				name string
				f    *ForwardStats
				line string
			}{{"prompts", p.Prompt, said.prompt}, {"steps", p.Step, said.step}} {
				if ph.f != nil {
					fmt.Fprintf(log, "analyze:   %s: %d forwards, results p50 %.0f MiB, p99 %.0f, max %.0f; the largest: %s\n",
						ph.name, ph.f.N, float64(ph.f.P50)/(1<<20), float64(ph.f.P99)/(1<<20), float64(ph.f.Max)/(1<<20), ph.line)
				}
			}
		}
		if p.NoRoom > 0 {
			refused = append(refused, s)
		}
	}
	return stats, stats.Save(modelDir)
}

// analyzeLoad runs shape s, the n-th load, on e: its point.
// said names the largest results of the largest forward of each phase.
func (e *Engine) analyzeLoad(s AnalyzeShape, n int, base int64, used func() int64) (p MemPoint, said struct{ prompt, step string }, err error) {
	p = MemPoint{Base: base, Peak: used()}
	// What the engine's buffers held when the device's use peaked, by what
	// for: where the peak went.
	seen := func() {
		if u := used(); u > p.Peak {
			p.Peak, p.Held = u, e.MemoryMetrics().Held
		}
	}
	// The forwards' batches of results by phase (the prompts' reads and
	// the rows joining, then the steps), and what the largest held at its
	// peak, by op and by the code that recorded it.
	pr, _ := e.bk.(engine.PeakReader)
	bp, _ := e.bk.(engine.BatchPeaker)
	phase := func(into **ForwardStats, line *string) {
		if pr == nil || bp == nil {
			return
		}
		f := forwardStats(pr.BatchSizes())
		if f.N > 0 {
			f.ByOp, *line = pr.BatchPeakOps()
			*into = &f
		}
		bp.ResetBatchPeak()
	}
	if bp != nil {
		bp.ResetBatchPeak()
	}
	defer phase(&p.Step, &said.step)
	var live []Reply
	// Each reply is finished as soon as it is done, before the next step,
	// as the server does: a done reply's row stays in the batch's stacks
	// until it is finished, and a step of the others alone rebuilt them
	// without it (finding 113; a freed pool read in Release here).
	finish := func(r Reply) {
		if c, ok := r.(*chatGen); ok {
			// The conversation's tokens: its prompt and its reply.
			if g := c.group(e); c.slot < len(g.slots) && g.slots[c.slot] != nil {
				p.Tokens = max(p.Tokens, len(g.slots[c.slot].IDs))
			}
		}
		e.FinishChat(r)
	}
	defer func() {
		if r := recover(); r != nil {
			if !strings.Contains(fmt.Sprint(r), "no room") {
				panic(r)
			}
			// Out of device memory inside a forward: the batch may be half
			// moved, and only a reset (the caller's) clears it.
			p.NoRoom++
		}
	}()
	opts := Options{Temp: 0, MaxTokens: s.Reply}
	for i := 0; i < s.Streams; i++ {
		r, err := e.BeginChat([]Message{{Role: "user", Content: analyzePrompt(n, i, s.Tokens)}}, opts, nil)
		if errors.Is(err, ErrNoRoom) || errors.Is(err, ErrNoSlot) {
			p.NoRoom++
			phase(&p.Prompt, &said.prompt)
			return p, said, nil
		}
		if err != nil {
			return p, said, err
		}
		if r == nil {
			continue
		}
		seen()
		p.Streams++
		if r.Done() {
			finish(r)
			continue
		}
		live = append(live, r)
	}
	phase(&p.Prompt, &said.prompt)
	for len(live) > 0 {
		e.StepChats(live)
		seen()
		kept := live[:0]
		for _, r := range live {
			if r.Done() {
				finish(r)
			} else {
				kept = append(kept, r)
			}
		}
		live = kept
	}
	return p, said, nil
}

// dropAllIdle drops every conversation of e's slots no reply holds, as
// dropIdle drops those past idleKeep: what a load left on the device.
func (e *Engine) dropAllIdle() {
	sw, ok := e.bk.(engine.Sweeper)
	fr, ok2 := e.bk.(engine.Freer)
	if !ok || !ok2 {
		return
	}
	for i, s := range e.slots {
		if e.slotBusy[i] || i == e.beginning || s == nil || s.Caches == nil || s.Parked() || s == e.startsFrom {
			continue
		}
		ts := s.GiveUp()
		if len(ts) == 0 {
			continue // a row of a stack: left as it is
		}
		sw.Unpin(ts...)
		fr.Free(ts...)
		e.slotFirst[i] = 0
	}
}

// analyzePrompt is the prompt of conversation i of load n, about tokens
// long: a line that names it first, so no prompt shares a prefix with
// another (a shared prefix is read once and held once), then plain prose.
func analyzePrompt(n, i, tokens int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Load %d, conversation %d. Summarize the following notes in one sentence.\n", n, i)
	words := strings.Fields("the river ran past seven old mills where workers counted grain sacks each morning before the market opened and traders argued about prices weather roads and the cost of salt")
	// About 1.3 tokens a word of plain English.
	for k := 0; k < tokens*3/4; k++ {
		b.WriteString(words[(k*7+i)%len(words)])
		if k%15 == 14 {
			b.WriteString(".\n")
		} else {
			b.WriteByte(' ')
		}
	}
	return b.String()
}

// setForAnalyze sets env for Analyze's opening and gives what puts it back.
func setForAnalyze(env map[string]string) func() {
	old := map[string]*string{}
	for k, v := range env {
		if o, set := os.LookupEnv(k); set {
			old[k] = &o
		} else {
			old[k] = nil
		}
		os.Setenv(k, v)
	}
	return func() {
		for k, o := range old {
			if o == nil {
				os.Unsetenv(k)
			} else {
				os.Setenv(k, *o)
			}
		}
	}
}

// heldSaid is held by what for, the largest first, in GB.
func heldSaid(held map[string]int64) string {
	ks := make([]string, 0, len(held))
	for k := range held {
		ks = append(ks, k)
	}
	slices.SortFunc(ks, func(a, b string) int { return cmp.Compare(held[b], held[a]) })
	var parts []string
	for _, k := range ks {
		parts = append(parts, fmt.Sprintf("%s %.2f", k, float64(held[k])/1e9))
	}
	return strings.Join(parts, ", ")
}

func noRoomSaid(n int) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf(", out of device memory %d times", n)
}

// analyzeTuneLimit bounds the JIT's tuning in Analyze: a fresh Qwen4-35B
// tuned ~48 variants a site in about 7 minutes (finding 395).
const analyzeTuneLimit = 15 * time.Minute

// kernelsSaid is the kernels' plans in a line: the sites, and the buckets
// a JIT kernel runs at and by how much it beats ggml's.
func kernelsSaid(ks []engine.KernelPlan) string {
	sites := map[string]bool{}
	var parts []string
	for _, k := range ks {
		sites[k.Site] = true
		if k.Kernel != "ggml" && k.GGMLUS > 0 {
			parts = append(parts, fmt.Sprintf("%s at %d tokens %.0f/%.0f us", k.Kernel, k.Tokens, k.US, k.GGMLUS))
		}
	}
	return fmt.Sprintf("%d sites, %d of %d buckets on a JIT kernel: %s", len(sites), len(parts), len(ks), strings.Join(parts, "; "))
}
