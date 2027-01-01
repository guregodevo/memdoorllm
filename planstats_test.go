package llm

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// pointsOf is the peaks a model of working bytes, cs states and ct caches a
// token a stream gives at loads of (streams, tokens), over a base of 20 GB.
func pointsOf(working int64, cs, ct float64, tokenBytes, stateBytes int64, loads ...[2]int) []MemPoint {
	const base = 20e9
	var out []MemPoint
	for _, l := range loads {
		per := cs*float64(stateBytes) + ct*float64(tokenBytes)*float64(l[1])
		out = append(out, MemPoint{Streams: l[0], Tokens: l[1], Base: base, Peak: base + working + int64(float64(l[0])*per)})
	}
	return out
}

// A MEMORY MODEL IS FITTED TO A CHECKPOINT'S OWN LOADS, in place of the
// constants one model on one card gave: 1.5 GB working, 2.2 states and 2.6
// caches a token a stream are read back from six peaks.
func TestAMemoryModelIsFittedToTheLoadsMeasured(t *testing.T) {
	const tb, st = 23040, 66.2e6
	s := PlanStats{Points: pointsOf(1.5e9, 2.2, 2.6, tb, st, [2]int{1, 400}, [2]int{4, 1400}, [2]int{8, 400}, [2]int{8, 2600}, [2]int{16, 1400}, [2]int{24, 700})}
	m, why, ok := s.MemModel(tb, st)
	if !ok {
		t.Fatalf("no fit: %s", why)
	}
	if math.Abs(float64(m.Working)-1.5e9) > 1e6 || math.Abs(m.StateCopies-2.2) > 1e-3 || math.Abs(m.TokenCopies-2.6) > 1e-3 || m.Points != 6 || m.Margin > 1e5 {
		t.Errorf("fitted %+v, want 1.5 GB working, 2.2 states, 2.6 caches, no margin", m)
	}
	// One model counts the streams and the budget: the streams it gives
	// hold their conversations within the budget it gives, where the
	// constants count the two apart (40 streams, room for 31).
	const device, context = 25.3e9, 2048
	n := m.streams(device, tb, st, context)
	if budget := m.tokenBudget(device, tb, st, n); n < 2 || n*context > budget || (n+1)*context <= m.tokenBudget(device, tb, st, n+1) {
		t.Errorf("%d streams of %d tokens in a budget of %d", n, context, budget)
	}
	// A peak past the model is kept as its margin.
	s.Points[2].Peak += 300e6
	if m, _, ok := s.MemModel(tb, st); !ok || m.Margin < 100e6 {
		t.Errorf("one peak 300 MB higher: fit %v, margin %d", ok, m.Margin)
	}
}

// A FIT SAYS WHY THERE IS NONE: too few loads, loads of one shape, loads
// that ran out of memory (which bound a model, they do not make one), and
// peaks that do not grow with the load.
func TestAMemoryModelIsNotFittedToLoadsThatDoNotSayIt(t *testing.T) {
	const tb, st = 23040, 66.2e6
	few := PlanStats{Points: pointsOf(1.5e9, 2, 2, tb, st, [2]int{1, 400}, [2]int{4, 1400})}
	if _, why, ok := few.MemModel(tb, st); ok || !strings.Contains(why, "4 needed") {
		t.Errorf("two loads: fit %v, %q", ok, why)
	}
	same := PlanStats{Points: pointsOf(1.5e9, 2, 2, tb, st, [2]int{4, 1400}, [2]int{4, 1400}, [2]int{4, 1400}, [2]int{4, 1400})}
	if _, why, ok := same.MemModel(tb, st); ok || !strings.Contains(why, "one shape") {
		t.Errorf("one load four times: fit %v, %q", ok, why)
	}
	out := PlanStats{Points: pointsOf(1.5e9, 2, 2, tb, st, [2]int{1, 400}, [2]int{4, 1400}, [2]int{8, 400}, [2]int{8, 2600})}
	out.Points[3].NoRoom = 2
	if _, _, ok := out.MemModel(tb, st); ok {
		t.Error("a load out of device memory was fitted")
	}
	pt := func(streams, tokens int, peak int64) MemPoint {
		return MemPoint{Streams: streams, Tokens: tokens, Base: 20e9, Peak: peak}
	}
	falling := PlanStats{Points: []MemPoint{pt(1, 400, 24e9), pt(4, 1400, 23e9), pt(8, 400, 22.5e9), pt(16, 1400, 21e9), pt(24, 700, 20.5e9)}}
	if _, why, ok := falling.MemModel(tb, st); ok || !strings.Contains(why, "negative") {
		t.Errorf("peaks that fall as the load grows: fit %v, %q", ok, why)
	}
	// A model with no state has two unknowns and needs three loads.
	dense := PlanStats{Points: pointsOf(2e9, 0, 3, 131072, 0, [2]int{1, 400}, [2]int{8, 1400}, [2]int{16, 700})}
	if m, why, ok := dense.MemModel(131072, 0); !ok || math.Abs(m.TokenCopies-3) > 1e-3 {
		t.Errorf("a dense model's three loads: %v %q %+v", ok, why, m)
	}
}

func cellOf(param, value, load string, tokS, first, gap float64) PlanCell {
	return PlanCell{Param: param, Value: value, Load: load, Streams: 8, TokS: tokS, OneStream: tokS / 8, FirstP50: first, FirstP90: first * 1.5, GapP90: gap, Replay: 500, KL: -1}
}

func paramOf(t *testing.T, env string) planParam {
	t.Helper()
	for _, p := range planParams {
		if p.Env == env {
			return p
		}
	}
	t.Fatalf("no parameter %s", env)
	return planParam{}
}

// runsOf is c run planRounds times, its tok/s spread by jitter around it.
func runsOf(c PlanCell, jitter float64) []PlanCell {
	out := make([]PlanCell, planRounds)
	for r := range out {
		out[r] = c
		out[r].Round = r
		out[r].TokS = c.TokS + jitter*float64(2*r-planRounds+1)/float64(planRounds-1)
	}
	return out
}

// A VALUE REPLACES MAIN'S BY RULE 9: in every load, planRounds runs each,
// no run range worse, one better in every run, and the same bits or its KL
// measured; one run each proves nothing (rule 18).
func TestAParametersValueIsChosenByRule9(t *testing.T) {
	all := paramOf(t, "MEMDOORLLM_PREFILL_ALL") // the same bits
	cells := func(cs ...PlanCell) []PlanCell {
		var out []PlanCell
		for _, c := range cs {
			out = append(out, runsOf(c, 5)...)
		}
		return out
	}
	main := cells(cellOf("", "", "burst", 1000, 2.0, 0.2), cellOf("", "", "one", 150, 0.3, 0.05))
	if c := all.choose("20", nil); c.Chosen != "20" || !strings.Contains(c.Why, "not measured here") {
		t.Errorf("nothing measured: %+v", c)
	}
	won := append(slices.Clone(main), cells(cellOf(all.Env, "40", "burst", 1100, 1.8, 0.2), cellOf(all.Env, "40", "one", 151, 0.3, 0.05))...)
	if c := all.choose("20", won); c.Chosen != "40" || !slices.Equal(c.Measured, []string{"20", "40"}) {
		t.Errorf("40 gains a burst in every run and loses nothing: %+v", c)
	}
	once := []PlanCell{cellOf("", "", "burst", 1000, 2.0, 0.2), cellOf(all.Env, "40", "burst", 1100, 1.8, 0.2)}
	if c := all.choose("20", once); c.Chosen != "20" || !strings.Contains(c.Why, "rule 18") {
		t.Errorf("one run each: %+v", c)
	}
	lost := append(slices.Clone(main), cells(cellOf(all.Env, "40", "burst", 1100, 1.8, 0.2), cellOf(all.Env, "40", "one", 130, 0.3, 0.05))...)
	if c := all.choose("20", lost); c.Chosen != "20" || !strings.Contains(c.Why, "40 loses one") {
		t.Errorf("40 gains a burst and loses one stream in every run: %+v", c)
	}
	later := append(slices.Clone(main), cells(cellOf(all.Env, "40", "burst", 1100, 2.6, 0.2))...)
	if c := all.choose("20", later); c.Chosen != "20" || !strings.Contains(c.Why, "first token") {
		t.Errorf("40 gains tok/s and its first token comes 0.6 s later: %+v", c)
	}
	noise := append(slices.Clone(main), cells(cellOf(all.Env, "40", "burst", 1008, 2.0, 0.2), cellOf(all.Env, "40", "one", 150, 0.3, 0.05))...)
	if c := all.choose("20", noise); c.Chosen != "20" || !strings.Contains(c.Why, "within the spread") {
		t.Errorf("40's runs overlap main's: %+v", c)
	}
	room := append(slices.Clone(main), cells(cellOf(all.Env, "40", "burst", 1200, 1.5, 0.2))...)
	room[len(room)-1].NoRoom = 3
	if c := all.choose("20", room); c.Chosen != "20" || !strings.Contains(c.Why, "out of device memory") {
		t.Errorf("40 is faster and ran out of memory once: %+v", c)
	}
	// A value that changes bits is not chosen on speed alone.
	kv := paramOf(t, "MEMDOORLLM_KV")
	fast := append(slices.Clone(main), cells(cellOf(kv.Env, "q8_0", "burst", 1150, 2.0, 0.2))...)
	if c := kv.choose("f16", fast); c.Chosen != "f16" || !strings.Contains(c.Why, "KL was not measured") {
		t.Errorf("q8_0 gains with no KL: %+v", c)
	}
	for i := range fast {
		if fast[i].Param == kv.Env {
			fast[i].KL, fast[i].KLFloor = 0.002, 0.001
		}
	}
	if c := kv.choose("f16", fast); c.Chosen != "f16" || !strings.Contains(c.Why, "past the floor") {
		t.Errorf("q8_0 gains with its KL past the floor: %+v", c)
	}
	for i := range fast {
		if fast[i].Param == kv.Env {
			fast[i].KLFloor = 0.003
		}
	}
	if c := kv.choose("f16", fast); c.Chosen != "q8_0" {
		t.Errorf("q8_0 gains with its KL within the floor: %+v", c)
	}
	// Together, the values chosen one at a time must win again.
	stats := PlanStats{Cells: append(slices.Clone(won),
		cells(cellOf(jointParam, "defaults", "burst", 1000, 2.0, 0.2), cellOf(jointParam, "chosen", "burst", 1002, 2.0, 0.2))...)}
	for _, c := range stats.Choices(arch{deltaNet: true}, 8, 1) {
		if c.Env == all.Env && (c.Chosen != "20" || !strings.Contains(c.Why, "together")) {
			t.Errorf("40 alone won, together within the spread: %+v", c)
		}
	}
}

// THE PLANNER HOLDS AN SLA FROM WHAT WAS MEASURED, OR REFUSES: of the
// values whose load held it, the fastest; the most streams that held it;
// and nothing promised from a load nobody ran.
func TestAnSLAIsHeldFromTheCellsMeasuredOrRefused(t *testing.T) {
	slice := paramOf(t, "MEMDOORLLM_PREFILL_SLICE")
	cells := []PlanCell{
		cellOf("", "", "staggered", 500, 0.5, 0.54),            // main's 512
		cellOf(slice.Env, "256", "staggered", 495, 0.56, 0.12), // a shorter gap, a later first token
		cellOf(slice.Env, "0", "staggered", 520, 0.5, 5.5),
	}
	gap := SLA{Load: "staggered", Gap: 0.2}
	if c, ok := slice.meet("512", cells, gap); !ok || c.Chosen != "256" {
		t.Errorf("a gap of 0.2 s: %+v, %v", c, ok)
	}
	if c, ok := slice.meet("512", cells, SLA{Load: "staggered", Gap: 1}); !ok || c.Chosen != "512" {
		t.Errorf("a gap of 1 s, 512 and 256 within the spread: %+v, %v", c, ok)
	}
	if c, ok := slice.meet("512", cells, SLA{Load: "staggered", Gap: 0.05}); ok || !strings.Contains(c.Why, "no measured value holds") {
		t.Errorf("a gap of 0.05 s nothing holds: %+v, %v", c, ok)
	}
	if c, ok := slice.meet("512", cells, SLA{Load: "agents", Gap: 1}); ok || !strings.Contains(c.Why, "nothing to promise from") {
		t.Errorf("a load nobody ran: %+v, %v", c, ok)
	}
	// A KL asked of a value whose KL nobody measured is not held.
	if c, _ := slice.meet("512", cells, SLA{Load: "staggered", Gap: 0.2, KL: 0.01}); c.Chosen == "256" {
		t.Errorf("256 with no KL held an SLA on KL: %+v", c)
	}

	stats := PlanStats{Cells: []PlanCell{cellOf("", "", "burst", 400, 1.0, 0.1), cellOf("", "", "burst", 900, 3.0, 0.1), cellOf("", "", "burst", 1100, 6.0, 0.1)}}
	stats.Cells[0].Streams, stats.Cells[1].Streams, stats.Cells[2].Streams = 4, 12, 20
	if n, tokS, _ := stats.streamsFor(SLA{Load: "burst", FirstToken: 5}, 0); n != 12 || tokS != 900 {
		t.Errorf("a first token within 5 s (p90: 1.5, 4.5, 9): %d streams at %v tok/s, want 12 at 900", n, tokS)
	}
	if n, _, why := stats.streamsFor(SLA{Load: "burst", FirstToken: 1}, 0); n != 0 || !strings.Contains(why, "4 streams: first token") {
		t.Errorf("a first token within 1 s: %d streams, %q", n, why)
	}
}

// A PLAN IS COUNTED FROM THE STATISTICS WHERE THEY EXIST: Qwen4-35B on a
// 24 GB card, whose constants gave 16 streams and a budget it could not
// hold (#488, #502), gets the streams and the budget of its own peaks, and
// the plan says what it sets that main does not.
func TestAPlanIsCountedFromTheStatistics(t *testing.T) {
	a := arch{hyper: true, tokenBytes: 23040, stateBytes: 66.2e6}
	qwen4 := qwen.Config{ModelType: "qwen4_moe"}
	in := planIn{Target: Target{DeviceBytes: 25.3e9}, checkpoint: 19.74e9, state: 66.2e6}
	none := planFor(a, qwen4, in)
	if none.Mem.Points != 0 || len(none.Env()) != 0 || !strings.Contains(none.String(), "the constants of defaults.go") {
		t.Fatalf("no statistics:\n%s", none)
	}
	stats := PlanStats{Points: pointsOf(2.5e9, 2.5, 3, 23040, 66.2e6, [2]int{1, 400}, [2]int{2, 1400}, [2]int{4, 400}, [2]int{4, 2600}, [2]int{6, 1400})}
	in.stats = &stats
	p := planFor(a, qwen4, in)
	want := (int64(25.3e9) - int64(20e9) - int64(2.5e9)) / (int64(2.5*66.2e6) + 3*23040*2048)
	if p.Mem.Points != 5 || int64(p.Streams) != want || p.Streams >= none.Streams || p.Streams*p.Context > p.TokenBudget {
		t.Errorf("%d streams (want %d, the constants' %d) of %d tokens in a budget of %d:\n%s", p.Streams, want, none.Streams, p.Context, p.TokenBudget, p)
	}
	if env := p.Env(); len(env) != 2 || !strings.HasPrefix(env[0], "MEMDOORLLM_PARALLEL=") || !strings.HasPrefix(env[1], "MEMDOORLLM_TOKEN_BUDGET=") {
		t.Errorf("the plan's env %q", env)
	}
	if p.TodoPoints != 0 || len(p.TodoCells) == 0 || !strings.Contains(p.String(), "measured, 5 loads") {
		t.Errorf("to measure: %d points, %d cells:\n%s", p.TodoPoints, len(p.TodoCells), p)
	}
	// Streams asked for are kept; the budget is the model's for them.
	in.Streams = 2
	if q := planFor(a, qwen4, in); q.Streams != 2 || !q.StreamsSet || q.TokenBudget <= p.TokenBudget {
		t.Errorf("2 streams asked: %d, a budget of %d against %d", q.Streams, q.TokenBudget, p.TokenBudget)
	}
	// An SLA with nothing measured for its load is refused, not promised.
	in.Streams, in.SLA = 0, SLA{Load: "burst", FirstToken: 2}
	if q := planWithin(a, qwen4, in); len(q.Refused) == 0 || !strings.Contains(q.Refused[0], "SLA") {
		t.Errorf("an SLA with no cell: refused %q", q.Refused)
	}
	stats.Cells = []PlanCell{cellOf("", "", "burst", 300, 1.0, 0.1)}
	stats.Cells[0].Streams = 4
	if q := planWithin(a, qwen4, in); len(q.Refused) != 0 || q.Streams != 4 {
		t.Errorf("an SLA 4 streams held: %d streams, refused %q", q.Streams, q.Refused)
	}
	// A parameter's value that holds the SLA where main's settings do not
	// is the plan's, at the streams it was measured at and no more.
	stats.Cells = []PlanCell{cellOf("", "", "burst", 300, 3.0, 0.1), cellOf("MEMDOORLLM_PREFILL_ALL", "40", "burst", 295, 1.0, 0.1)}
	stats.Cells[0].Streams, stats.Cells[1].Streams = 6, 6
	q := planWithin(a, qwen4, in)
	if len(q.Refused) != 0 || q.Streams != 6 || !slices.Contains(q.Env(), "MEMDOORLLM_PREFILL_ALL=40") || !slices.Contains(q.Env(), "MEMDOORLLM_PARALLEL=6") {
		t.Errorf("a first token of 2 s held by PREFILL_ALL=40 alone: %d streams, env %q, refused %q", q.Streams, q.Env(), q.Refused)
	}
}

// Every parameter names a default among its values, for every architecture
// and stream count it applies to.
func TestEveryParametersDefaultIsOneOfItsValues(t *testing.T) {
	for _, p := range planParams {
		for _, a := range []arch{{deltaNet: true}, {relAttn: true}, {hyper: true}, {plain: true}, {}} {
			for _, n := range []int{1, 2, 6, 20, 40} {
				if p.Valid(a, n, 2) && !slices.Contains(p.Values, p.Default(a, n)) {
					t.Errorf("%s: default %q at %d streams is not one of %v", p.Env, p.Default(a, n), n, p.Values)
				}
			}
		}
	}
}

// VALUES A LOAD'S REQUESTS CANNOT TELL APART ARE MEASURED AS ONE (#553), and
// fixed rows are not a model in the store's to measure.
func TestAnalyzeSkipsWhatItsLoadsCannotTellApart(t *testing.T) {
	var all, rows planParam
	for _, p := range planParams {
		switch p.Env {
		case "MEMDOORLLM_PREFILL_ALL":
			all = p
		case "MEMDOORLLM_FIXED_ROWS":
			rows = p
		}
	}
	for _, c := range []struct {
		def     string
		streams int
		want    []string
	}{
		{"1", 4, []string{"1", "6"}},        // 6, 20 and 40 take all 4
		{"20", 8, []string{"20", "1", "6"}}, // the default stands for 20 and 40
		{"20", 40, []string{"20", "1", "6", "40"}},
		{"1", 64, []string{"1", "6", "20", "40"}},
	} {
		if got := all.values(c.def, c.streams); !slices.Equal(got, c.want) {
			t.Errorf("PREFILL_ALL from %s at %d requests: %v, want %v", c.def, c.streams, got, c.want)
		}
	}
	if rows.Valid(arch{hyper: true}, 4, 1) || rows.Valid(arch{plain: true}, 4, 1) {
		t.Error("fixed rows are measured for a model kept in the store")
	}
	if !rows.Valid(arch{relAttn: true}, 4, 1) {
		t.Error("fixed rows are not measured for a model outside the store")
	}
}

// A CHECKPOINT'S STATISTICS ARE FOUND BY ITS DIRECTORY AND BY ITS FILE: a
// directory of one build in GGUF names that build.
func TestPlanStatsOfAGGUFAreItsDirectorys(t *testing.T) {
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	dir := t.TempDir()
	file := filepath.Join(dir, "m-00001-of-00002.gguf")
	for _, f := range []string{file, filepath.Join(dir, "m-00002-of-00002.gguf")} {
		if err := os.WriteFile(f, []byte("GGUF"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if a, b := planStatsPath(dir, 204e9, 2), planStatsPath(file, 204e9, 2); a != b {
		t.Errorf("the directory's statistics are in %s, the file's in %s", a, b)
	}
}

// WITH NO STREAMS TOLD, ANALYZE MEASURES SEVERAL TOGETHER: its loads were
// capped by the 1 an unset MEMDOORLLM_PARALLEL starts at, and a plan of 64
// streams was made from loads of one.
func TestAnalyzeWithNoStreamsToldMeasuresSeveralTogether(t *testing.T) {
	keep := parallel
	defer func() { parallel = keep }()
	parallel = 1
	most := func() int {
		n := 0
		for _, s := range analyzeShapes(40000, analyzeStreams()) {
			n = max(n, s.Streams)
		}
		return n
	}
	if n := most(); n != 32 {
		t.Errorf("no streams told: loads of up to %d streams, want 32", n)
	}
	t.Setenv("MEMDOORLLM_PARALLEL", "4")
	parallel = 4
	if n := most(); n != 4 {
		t.Errorf("4 streams told: loads of up to %d streams, want 4", n)
	}
	// A load under the floor ends those no smaller, and no other.
	slow := []AnalyzeShape{{Streams: 4, Tokens: 2048}}
	for _, c := range []struct {
		s    AnalyzeShape
		skip bool
	}{{AnalyzeShape{Streams: 8, Tokens: 2048}, true}, {AnalyzeShape{Streams: 4, Tokens: 8192}, true},
		{AnalyzeShape{Streams: 2, Tokens: 32768}, false}, {AnalyzeShape{Streams: 8, Tokens: 256}, false}} {
		if noSmaller(slow, c.s) != c.skip {
			t.Errorf("after 4 streams of 2,048 tokens under the floor, %d streams of %d: skipped %v, want %v", c.s.Streams, c.s.Tokens, !c.skip, c.skip)
		}
	}
}

// A SERVER'S STREAMS STOP WHERE ONE STREAM'S MEASURED RATE FALLS UNDER THE
// FLOOR ASKED: the memory's count with no floor, and with nothing measured.
func TestStreamsStopWhereOneStreamFallsUnderTheFloor(t *testing.T) {
	cell := func(streams int, one float64) PlanCell {
		return PlanCell{Load: "burst", Streams: streams, PromptTokens: 2048, ReplyTokens: 256, TokS: one * float64(streams), OneStream: one}
	}
	// DeepSeek V4.1 Flash on two RTX PRO 6000 (2027-01-01).
	s := PlanStats{Cells: []PlanCell{cell(1, 69), cell(2, 57), cell(4, 30), cell(8, 20)}}
	for _, c := range []struct {
		floor float64
		want  int
	}{{0, 64}, {20, 8}, {30, 4}, {50, 2}, {60, 1}, {80, 1}} {
		n, why := s.streamsAtRate(64, c.floor)
		if n != c.want || (n != 64) != (why != "") {
			t.Errorf("a floor of %.0f tok/s: %d streams (%q), want %d", c.floor, n, why, c.want)
		}
	}
	if n, why := (PlanStats{}).streamsAtRate(64, 60); n != 64 || why != "" {
		t.Errorf("nothing measured: %d streams (%q), want the memory's 64", n, why)
	}
	// A load out of memory holds no floor.
	s.Cells[1].NoRoom = 1
	if n, _ := s.streamsAtRate(64, 50); n != 1 {
		t.Errorf("2 streams out of memory: %d streams at 50 tok/s, want 1", n)
	}
}
