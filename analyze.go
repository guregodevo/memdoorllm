package llm

import (
	"cmp"
	"errors"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
)

// AnalyzeShape is one load Analyze runs: Streams conversations decoded
// together, each a prompt of about Tokens tokens and a reply of Reply.
type AnalyzeShape struct {
	Streams, Tokens, Reply int
	// Stagger is the time between two prompts' arrivals, the others
	// decoding meanwhile, as the benches' staggered load (one a second);
	// 0: every prompt at once, a burst.
	Stagger time.Duration `json:",omitempty"`
}

// analyzeShapes are the loads Analyze runs when it is given none: each
// number of streams at each length from a short conversation to the
// model's window (those past it left out), so that the memory model's fit
// sees streams and tokens vary apart (PlanStats.MemModel) and a plan for a
// long context is read from loads, not drawn out of short ones. Short
// replies. Run from the smallest; none at least as large as one the device
// had no room for is tried.
//
// streams is the most the caller will serve (MEMDOORLLM_PARALLEL, 0: no
// cap): a server told 8 streams has no use for a load of 16, and that load
// can be the one that runs a 24 GB card out of memory before it answers
// (memdoorllm#526, a 2× RTX 3090 at 32k).
func analyzeShapes(window, streams int) []AnalyzeShape {
	var s []AnalyzeShape
	for _, n := range []int{1, 2, 4, 8, 16, 24, 32} {
		if streams > 0 && n > streams {
			continue
		}
		for _, t := range []int{256, 2048, 8192, 32768, 131072} {
			if window <= 0 || t+analyzeReply <= window {
				s = append(s, AnalyzeShape{Streams: n, Tokens: t, Reply: analyzeReply})
			}
		}
	}
	return s
}

// analyzeStreams is the most streams ANALYZE's loads take: those a caller
// told the server (MEMDOORLLM_PARALLEL), no cap when it told none. The
// streams of no flag are counted when the model opens, after the loads are
// chosen: capped by the 1 they start at, memdoorllm analyze run measured
// one stream only, and a server then planned 64 streams of DeepSeek V4.1
// Flash from loads that had never decoded two together (4 streams ran 30
// tok/s each, 2027-01-01).
func analyzeStreams() int {
	if _, set := envvar.Lookup("MEMDOORLLM_PARALLEL"); !set {
		return 0
	}
	return parallel
}

// noSmaller reports whether load s has as many streams and as many tokens
// as one of rs, or more.
func noSmaller(rs []AnalyzeShape, s AnalyzeShape) bool {
	return slices.ContainsFunc(rs, func(r AnalyzeShape) bool { return s.Streams >= r.Streams && s.Tokens >= r.Tokens })
}

// analyzeReply is the tokens a load's replies decode.
const analyzeReply = 256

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
// log, when not nil, gets a line a load. Shapes given are a look, not
// statistics: their loads are measured and said, nothing is saved and no
// parameter is measured (memdoorllm analyze run --shapes).
func Analyze(modelDir string, shapes []AnalyzeShape, log io.Writer) (PlanStats, error) {
	return analyze(modelDir, shapes, nil, log)
}

// AnalyzeParams is Analyze for the parameters named alone: no memory load
// is run again, and the points, the kernels' plans and the bandwidth saved
// are kept; the parameters are measured at the shape the saved loads give
// (the most streams of 2,048 tokens that fit). For a parameter added or
// changed, without the hour of loads.
func AnalyzeParams(modelDir string, names []string, log io.Writer) (PlanStats, error) {
	if len(names) == 0 {
		return PlanStats{}, errors.New("llm: analyze: no parameter named")
	}
	return analyze(modelDir, nil, names, log)
}

func analyze(modelDir string, shapes []AnalyzeShape, params []string, log io.Writer) (PlanStats, error) {
	look := shapes != nil
	if len(shapes) == 0 {
		shapes = analyzeShapes(ContextLength(modelDir), analyzeStreams())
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
		// Pools: a store of cells is sized from the device when the model
		// opens, and its memory does not grow with a load's tokens.
		"MEMDOORLLM_CELLS": "0",
	})()
	keepParallel, keepBudget := parallel, tokenBudget
	parallel, tokenBudget = most, 0
	defer func() { parallel, tokenBudget = keepParallel, keepBudget }()

	analyzing.Store(true) // an Explain it asks for a ceiling does not analyze again
	defer analyzing.Store(false)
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
	// What this run measures replaces what an earlier one did: the
	// points, the kernels, and the bursts at main's settings. The
	// parameters' cells stay.
	var at AnalyzeShape // the most streams of 2,048 tokens that fit: where the parameters are measured
	if params != nil {
		// The saved loads stay: the shape is theirs.
		for _, c := range stats.Cells {
			if c.Param == "" && c.Load == "burst" && c.PromptTokens == 2048 && c.NoRoom == 0 && c.Streams > at.Streams {
				at = AnalyzeShape{Streams: c.Streams, Tokens: c.PromptTokens, Reply: c.ReplyTokens}
			}
		}
		if at.Streams == 0 {
			return stats, errors.New("llm: analyze: no load of 2,048 tokens saved to measure the parameters at: memdoorllm analyze run first")
		}
		shapes = nil
	} else {
		stats.Model, stats.Points, stats.Kernels, stats.Bandwidth = modelDir, nil, nil, 0
		stats.Cells = slices.DeleteFunc(stats.Cells, func(c PlanCell) bool { return c.Param == "" && c.Load == "burst" })
	}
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
		if ks := kt.JITTuneAll(analyzeTuneLimit); params == nil {
			stats.Kernels = append(stats.Kernels, ks...)
		}
		if log != nil {
			fmt.Fprintf(log, "analyze: the JIT tuned in %.1f s: %s\n", time.Since(t0).Seconds(), kernelsSaid(stats.Kernels))
		}
	}
	// The card's read bandwidth, the ceiling's denominator (rule 5), over a
	// buffer far past any L2.
	for _, g := range e.groups() {
		if br, ok := g.bk.(engine.BandwidthReader); ok && stats.Bandwidth == 0 {
			stats.Bandwidth = int64(br.ReadBandwidth(512 << 20))
			if log != nil {
				fmt.Fprintf(log, "analyze: the card reads its memory at %.0f GB/s, measured\n", float64(stats.Bandwidth)/1e9)
			}
		}
	}
	// Each result's code named, for what a peak held, with
	// MEMDOORLLM_ANALYZE_SITES=1: a stack read an op, which cost a burst of
	// 8 x 1,459 tokens 0.25 s of its first token (3.05, 3.12 against 2.82,
	// 2.84 s alternated). The peak's ops are named without it.
	for _, g := range e.groups() {
		if r, ok := g.bk.(engine.PeakReader); ok && envvar.Getenv("MEMDOORLLM_ANALYZE_SITES") == "1" {
			r.TraceSites(true)
		}
	}
	base := used()
	if log != nil {
		fmt.Fprintf(log, "analyze: base %.2f GB in use, held %s\n", float64(base)/1e9, heldSaid(e.MemoryMetrics().Held))
	}
	// slow: the loads whose one stream decoded under the floor asked
	// (MEMDOORLLM_STREAM_TOKS). As many streams or more of prompts as long
	// or longer decode no faster, and are not run: at 16 and 24 streams a
	// load of DeepSeek V4.1 Flash decoded 8.7 and 7.2 tok/s a stream, and
	// its loads of 32 were minutes each on a box billed by the hour.
	var refused, slow []AnalyzeShape
	floor := streamFloor()
	for i, s := range shapes {
		if noSmaller(refused, s) {
			continue // no smaller than a load the device had no room for
		}
		if noSmaller(slow, s) {
			if log != nil {
				fmt.Fprintf(log, "analyze: %d streams of %d tokens not run: a load no larger decoded one stream under %.0f tok/s (MEMDOORLLM_STREAM_TOKS)\n", s.Streams, s.Tokens, floor)
			}
			continue
		}
		p, cell, said, err := e.analyzeLoad(s, i, base, used)
		// Every load from the same base: no conversation of one stays on
		// the device for the next (dropIdle's way), and one that failed
		// leaves nothing half done (a reset, as the server does after an
		// engine failure).
		e.clearLoad(p.NoRoom)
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
		} else if s.Tokens == 2048 && s.Streams > at.Streams {
			at = s
		}
		if cell.Streams > 0 && floor > 0 && cell.OneStream < floor {
			slow = append(slow, s)
		}
		if cell.Streams > 0 {
			stats.Cells = append(stats.Cells, cell)
			if log != nil {
				fmt.Fprintf(log, "analyze:   speed: %.1f tok/s, one stream %.1f, first token p50 %.2f s p90 %.2f, longest gap p90 %.2f s; steps replay %d, record %d, plain %d\n",
					cell.TokS, cell.OneStream, cell.FirstP50, cell.FirstP90, cell.GapP90, cell.Replay, cell.Record, cell.Plain)
			}
		}
	}
	// What the loads measured is kept before the parameters are: a run
	// that fails in them keeps the memory model and the speeds.
	if !look {
		if err := stats.Save(modelDir); err != nil {
			return stats, err
		}
	}
	ceiling := e.ceilings(modelDir, total, devices)
	for i, c := range stats.Cells {
		if c.Param == "" && c.Load == "burst" {
			stats.Cells[i].Ceiling = ceiling(c.Streams, c.PromptTokens+c.ReplyTokens)
			if log != nil {
				fmt.Fprintf(log, "analyze: %d streams of %d tokens: %.1f tok/s%s\n", c.Streams, c.PromptTokens, c.TokS, stats.Cells[i].share())
			}
		}
	}
	if look {
		return stats, nil
	}
	if at.Streams > 0 {
		if err := e.analyzeParams(at, len(shapes), base, used, ceiling, params, &stats, log); err != nil {
			return stats, err
		}
	}
	return stats, stats.Save(modelDir)
}

// ceilings is the most tok/s a load of streams conversations of tokens
// tokens allows: the bytes explain says its step reads, over the card's
// measured bandwidth (Plan.Ceiling), from the statistics saved; 0 when the
// plan has none.
func (e *Engine) ceilings(modelDir string, total int64, devices int) func(streams, tokens int) float64 {
	memo := map[[2]int]float64{}
	return func(streams, tokens int) float64 {
		k := [2]int{streams, tokens}
		if c, ok := memo[k]; ok {
			return c
		}
		p, err := Explain(modelDir, Target{DeviceBytes: total / int64(max(devices, 1)), Devices: max(devices, 1), Streams: streams, Context: tokens})
		if err != nil {
			return 0
		}
		memo[k] = p.Ceiling
		return p.Ceiling
	}
}

// analyzeParams measures each parameter the planner resolves (planParams)
// at shape s as AGENTS.md's rules 9, 18 and 20 ask of a change: in each of
// the loads a change must not lose (one prompt, a burst, staggered
// arrivals, with the peak memory), planRounds runs of each value
// alternated on this box, the others as chosen so far (coordinate
// descent); then it sets the value the planner chooses (planParam.choose)
// for the next. Then the values chosen, together, against every default,
// planRounds runs alternated. A parameter read once at start, one that
// changes the bits (no KL is measured here), or one that acts on sampling
// keeps its default, said so. What it measured replaces an earlier run's
// cells of these parameters.
func (e *Engine) analyzeParams(s AnalyzeShape, n int, base int64, used func() int64, ceiling func(streams, tokens int) float64, only []string, stats *PlanStats, log io.Writer) error {
	_, devices := e.DeviceBytes()
	loads := []struct {
		name string
		s    AnalyzeShape
	}{
		{"one", AnalyzeShape{Streams: 1, Tokens: s.Tokens, Reply: s.Reply}},
		{"burst", s},
		{"staggered", AnalyzeShape{Streams: s.Streams, Tokens: s.Tokens, Reply: s.Reply, Stagger: time.Second}},
	}
	// run measures every load once with the values set, as cells of
	// param=value, round r.
	left := 0 // runs not yet made, the chosen values' against the defaults' aside
	run := func(param, value string, r int) error {
		left--
		for k, l := range loads {
			// Every run from the same state, as arms compared must be
			// (rule 14): the sessions reset, rows a value of another kept
			// in their stacks freed (FIXED_ROWS=0's left 129 MiB free).
			if err := e.resetLoad(); err != nil {
				return err
			}
			// The same prompts in every run of a comparison: load k's
			// (the sessions reset between, nothing is reused).
			from := used()
			_, cell, _, err := e.analyzeLoad(l.s, n+k, base, used)
			if err != nil {
				return err
			}
			cell.Param, cell.Value, cell.Load, cell.Round = param, value, l.name, r
			cell.Ceiling = ceiling(cell.Streams, l.s.Tokens+l.s.Reply)
			stats.Cells = append(stats.Cells, cell)
			if log != nil && k == 0 && left >= 0 {
				fmt.Fprintf(log, "analyze: %d runs left after this one\n", left)
			}
			if log != nil {
				fmt.Fprintf(log, "analyze: %s=%s run %d, %s of %d x %d tokens: %.1f tok/s%s, one stream %.1f, first token p50 %.2f s p90 %.2f, longest gap p90 %.2f s, %.2f -> %.2f GB%s\n",
					param, value, r+1, l.name, l.s.Streams, l.s.Tokens, cell.TokS, cell.share(), cell.OneStream, cell.FirstP50, cell.FirstP90, cell.GapP90, float64(from)/1e9, float64(cell.Peak)/1e9, noRoomSaid(cell.NoRoom))
			}
		}
		if err := e.resetLoad(); err != nil {
			return err
		}
		return nil
	}
	var keep []func()
	defer func() {
		for _, k := range keep {
			k()
		}
	}()
	var chosen, defaults [][2]string
	// What will be measured, so the log can say what is left.
	type todo struct {
		par    planParam
		def    string
		values []string
	}
	var todos []todo
	for _, par := range planParams {
		if !par.Valid(e.arch, s.Streams, devices) || (only != nil && !slices.Contains(only, par.Env)) {
			continue
		}
		def := par.Default(e.arch, s.Streams)
		if _, set := envvar.Lookup(par.Env); set {
			continue // set by hand: not the planner's
		}
		why := ""
		switch {
		case par.Sampling:
			why = "acts on the tokens drawn, and ANALYZE decodes greedily"
		case !par.SameBits && !par.Chunk:
			why = "changes the bits, and ANALYZE measures its KL only for a chunk size"
		case !setParam(par.Env, def):
			why = "read once at start"
		}
		if why != "" {
			if log != nil {
				fmt.Fprintf(log, "analyze: %s %s: not measured, its default %s\n", par.Env, why, def)
			}
			continue
		}
		keep = append(keep, func() { setParam(par.Env, def); os.Unsetenv(par.Env) })
		// Values this load's requests cannot tell apart run once (#553).
		values := par.values(def, s.Streams)
		if log != nil && len(values) < len(par.Values) {
			fmt.Fprintf(log, "analyze: %s: %v of %v measured, %d requests do the same with the others\n", par.Env, values, par.Values, s.Streams)
		}
		todos = append(todos, todo{par, def, values})
		left += planRounds * len(values)
	}
	if log != nil {
		fmt.Fprintf(log, "analyze: %d runs of %d loads for %d parameters\n", left, len(loads), len(todos))
	}
	for _, t := range todos {
		par, def, values := t.par, t.def, t.values
		stats.Cells = slices.DeleteFunc(stats.Cells, func(c PlanCell) bool { return c.Param == par.Env })
		// A chunk size's KL: the prompt read in its chunks against the
		// default's, and the floor of two other chunkings (rule 9,
		// playbook 7.8).
		kl, floor := map[string]float64{}, 0.0
		if par.Chunk && !par.SameBits {
			kl, floor = e.chunkKL(e.tok.Encode(analyzePrompt(0, 0, 2048)), def, values, klChunks)
			if log != nil {
				fmt.Fprintf(log, "analyze: %s: the next token's KL against %s, a 2,048-token prompt read in chunks: %v; the floor (%d against %d): %.5f\n", par.Env, def, kl, klChunks[0], klChunks[1], floor)
			}
		}
		for r := 0; r < planRounds; r++ {
			for _, v := range values {
				setParam(par.Env, v)
				from := len(stats.Cells)
				if err := run(par.Env, v, r); err != nil {
					return err
				}
				if k, ok := kl[v]; ok {
					for i := from; i < len(stats.Cells); i++ {
						stats.Cells[i].KL, stats.Cells[i].KLFloor = k, floor
					}
				}
			}
		}
		c := par.choose(def, stats.Cells)
		setParam(par.Env, c.Chosen)
		if c.Chosen != def {
			chosen = append(chosen, [2]string{par.Env, c.Chosen})
			defaults = append(defaults, [2]string{par.Env, def})
		}
		if log != nil {
			fmt.Fprintf(log, "analyze: %s: %s (%s)\n", par.Env, c.Chosen, c.Why)
		}
	}
	stats.Cells = slices.DeleteFunc(stats.Cells, func(c PlanCell) bool { return c.Param == jointParam })
	if len(chosen) == 0 {
		return nil
	}
	for r := 0; r < planRounds; r++ {
		for _, arm := range []struct {
			name string
			set  [][2]string
		}{{"defaults", defaults}, {"chosen", chosen}} {
			for _, kv := range arm.set {
				setParam(kv[0], kv[1])
			}
			if err := run(jointParam, arm.name, r); err != nil {
				return err
			}
		}
	}
	return nil
}

// analyzeLoad runs shape s, the n-th load, on e: its point.
// said names the largest results of the largest forward of each phase.
//
// cell is the load as a burst's speed: every prompt begun at once, then
// the replies decoded together, timed on the host (the engine's, not a
// server's HTTP): its tok/s, one stream's, the first token's p50 and p90
// from the load's start, the longest gap's p90, the steps by path.
func (e *Engine) analyzeLoad(s AnalyzeShape, n int, base int64, used func() int64) (p MemPoint, cell PlanCell, said struct{ prompt, step string }, err error) {
	p = MemPoint{Base: base, Peak: used()}
	// Registered first, run last: a no-room panic from the load or from
	// what its deferred reads do after it is caught.
	defer func() {
		if r := recover(); r != nil {
			if !strings.Contains(fmt.Sprint(r), "no room") {
				panic(r)
			}
			// Out of device memory inside a forward: the batch may be half
			// moved, and only a reset (the caller's) clears it. The cell
			// was made before: it is marked here.
			p.NoRoom++
			cell.NoRoom = p.NoRoom
		}
	}()
	clocks := map[Reply]*replyClock{}
	start := time.Now()
	paths0, _ := e.StepPaths()
	defer func() { cell = e.burstCell(s, p, clocks, start, paths0) }()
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
	// Every reply runs to s.Reply tokens: a reply that ended at the
	// model's end of turn made a load's tok/s vary 2x with its prompts.
	opts := Options{Temp: 0, MaxTokens: s.Reply, IgnoreStops: true}
	steps := 0
	step := func() {
		e.StepChats(live)
		now := time.Now()
		for _, r := range live {
			if c := clocks[r]; c != nil {
				c.tokens++
				c.gap = max(c.gap, now.Sub(c.last))
				c.last = now
			}
		}
		// The device's use read after the first step (it is recorded) and
		// after the last (the caches longest, before a reply is finished),
		// not after each: a read waits on the device, and read every step
		// it cost a burst of 8 x 1,459 tokens 5-8% (199.9, 196.7 against
		// 207.4, 216.0 tok/s alternated). Between them nothing is given
		// back: ggml's pool keeps what it grew to, a graph's buffer its
		// largest, and every reply runs to one length.
		if steps++; steps == 1 || slices.ContainsFunc(live, func(r Reply) bool { return r.Done() }) {
			seen()
		}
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
	for i := 0; i < s.Streams; i++ {
		// A staggered load's next arrival: the others decode until it.
		if due := start.Add(time.Duration(i) * s.Stagger); i > 0 && s.Stagger > 0 {
			for time.Now().Before(due) {
				if len(live) == 0 {
					time.Sleep(time.Until(due))
					break
				}
				step()
			}
		}
		// It arrived when the load sent it: a burst's at the start, a
		// staggered one's at its turn, however long the others took.
		arrived := start.Add(time.Duration(i) * s.Stagger)
		r, err := e.BeginChat([]Message{{Role: "user", Content: analyzePrompt(n, i, s.Tokens)}}, opts, nil)
		if errors.Is(err, ErrNoRoom) || errors.Is(err, ErrNoSlot) {
			p.NoRoom++
			phase(&p.Prompt, &said.prompt)
			return p, cell, said, nil
		}
		if err != nil {
			return p, cell, said, err
		}
		if r == nil {
			continue
		}
		now := time.Now() // its prompt read and its first token taken
		clocks[r] = &replyClock{arrived: arrived, first: now, last: now, tokens: 1}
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
		step()
	}
	return p, cell, said, nil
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

// analyzing is set while Analyze runs on the GPU.
var analyzing atomic.Bool

// replyClock is a reply's times in a load: its arrival, its first token, its last, how
// many it took, and the longest wait between two.
type replyClock struct {
	arrived, first, last time.Time
	tokens               int
	gap                  time.Duration
}

// burstCell is load s's speed as a "burst" cell at main's settings (Param
// ""): the speed SLA's statistics (PlanStats.streamsFor).
func (e *Engine) burstCell(s AnalyzeShape, p MemPoint, clocks map[Reply]*replyClock, start time.Time, paths0 map[string]int64) PlanCell {
	c := PlanCell{Load: "burst", Streams: p.Streams, PromptTokens: s.Tokens, ReplyTokens: s.Reply, NoRoom: p.NoRoom, KL: -1, Peak: p.Peak}
	if len(clocks) == 0 {
		return c
	}
	var firsts, gaps, ones []float64
	tokens, end := 0, start
	for _, k := range clocks {
		firsts = append(firsts, k.first.Sub(k.arrived).Seconds())
		gaps = append(gaps, k.gap.Seconds())
		if d := k.last.Sub(k.first).Seconds(); d > 0 && k.tokens > 1 {
			ones = append(ones, float64(k.tokens-1)/d)
		}
		tokens += k.tokens
		if k.last.After(end) {
			end = k.last
		}
	}
	if d := end.Sub(start).Seconds(); d > 0 {
		c.TokS = float64(tokens) / d
	}
	c.OneStream = quantile(ones, 0.5)
	c.FirstP50, c.FirstP90 = quantile(firsts, 0.5), quantile(firsts, 0.9)
	c.GapP90 = quantile(gaps, 0.9)
	paths, _ := e.StepPaths()
	c.Replay = int(paths["replay"] - paths0["replay"])
	c.Record = int(paths["record"] - paths0["record"])
	c.Plain = int(paths["plain"] - paths0["plain"])
	return c
}

// quantile is xs' q-quantile (nearest rank), 0 for none.
func quantile(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	return s[min(len(s)-1, int(q*float64(len(s))))]
}

// resetLoad resets the sessions, a reset out of device memory tried once
// more: the flush that failed dropped the work it took (flushLocked), so
// the second has none of it left to run.
func (e *Engine) resetLoad() (err error) {
	for try := 0; try < 2; try++ {
		err = func() (err error) {
			defer func() {
				if r := recover(); r != nil {
					if !strings.Contains(fmt.Sprint(r), "no room") {
						panic(r)
					}
					err = fmt.Errorf("llm: analyze: a reset out of device memory: %v", r)
				}
			}()
			e.ResetSessions()
			return nil
		}()
		if err == nil {
			return nil
		}
	}
	return err
}

// clearLoad leaves nothing of a load on the device for the next: its idle
// conversations dropped (dropIdle's way), or, after one out of room, the
// sessions reset, as the server does after an engine failure.
func (e *Engine) clearLoad(noRoom int) {
	if noRoom > 0 {
		e.ResetSessions()
		return
	}
	for _, g := range e.groups() {
		g.dropAllIdle()
	}
}

// klChunks are the two chunkings whose KL against each other is a chunk
// size's floor (playbook 7.8: two other orders against each other).
var klChunks = [2]int{384, 768}

// chunkKL is, for each of values (chunk sizes, "0" whole), the next
// token's KL of prompt ids read in those chunks against them read in
// def's, over the scalesSteps tokens after it read a step at a time; and
// the floor: the KL between the prompt read in floorChunks' two sizes.
func (e *Engine) chunkKL(ids []int32, def string, values []string, floorChunks [2]int) (kl map[string]float64, floor float64) {
	from := max(1, len(ids)-scalesSteps)
	atoi := func(v string) int { n, _ := strconv.Atoi(v); return n }
	ref := e.chunkLogits(ids, from, atoi(def))
	vocab := len(ref) / (len(ids) - from)
	kl = map[string]float64{}
	for _, v := range values {
		if v == def {
			kl[v] = 0
			continue
		}
		kl[v], _ = nextTokenKL(ref, e.chunkLogits(ids, from, atoi(v)), vocab)
	}
	floor, _ = nextTokenKL(e.chunkLogits(ids, from, floorChunks[0]), e.chunkLogits(ids, from, floorChunks[1]), vocab)
	return kl, floor
}

// chunkLogits reads ids[:from] on a session of its own in chunks of chunk
// tokens (0: whole), then the rest a token a step, and gives the logits of
// those steps end to end.
func (e *Engine) chunkLogits(ids []int32, from, chunk int) []float32 {
	s := e.sm.NewSession()
	defer func() { // its caches given back, as dropAllIdle gives an idle slot's
		ts := s.GiveUp()
		if sw, ok := e.bk.(engine.Sweeper); ok {
			sw.Unpin(ts...)
		}
		if fr, ok := e.bk.(engine.Freer); ok {
			fr.Free(ts...)
		}
	}()
	if chunk > 0 {
		for k := chunk; k < from; k += chunk {
			s.Prefill(e.bk, ids[:k], nil)
		}
	}
	s.Prefill(e.bk, ids[:from], nil)
	var out []float32
	for i := from; i < len(ids); i++ {
		out = append(out, s.Prefill(e.bk, ids[:i+1], nil)...)
	}
	return out
}
