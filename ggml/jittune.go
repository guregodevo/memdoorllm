//go:build ggml

package ggml

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// Tuning, as a JVM's JIT tiers its code: ggml's own kernel is the baseline
// every site starts on (the interpreter); the JIT variants are compiled for
// the model's shapes and timed against it on the layer's own weights, for
// each bucket of tokens a step; the fastest is that bucket's choice (the
// plan). The plan is kept on disk beside the images, keyed by the card,
// NVRTC, the kernel's source and the shapes, so the next start of the same
// model on the same card begins with it (a JVM's AOT cache of profiles).

// jitBuckets are the tokens a step the plan is measured at; a step takes
// the smallest bucket at least its tokens.
var jitBuckets = []int{1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64}

func jitBucket(T int) int {
	for _, b := range jitBuckets {
		if T <= b {
			return b
		}
	}
	return 0
}

// jitSite is a site's shapes: an expert stack of E experts, out rows of in
// values, K experts a token, its input one a token (A1) or one a slot,
// gated or not.
type jitSite struct {
	In, Out, E, K int
	A1, Gated     bool
	Dense         bool // a dense weight [Out, In] (jitdense.go): E and K 1
}

// jitChoice is a bucket's measured choice: the variant (PT 0: ggml's
// kernel) and the times measured, in microseconds a call.
type jitChoice struct {
	V     jitMoEVariant      `json:"v"`
	Times map[string]float64 `json:"us"`
}

type jitPlanFile struct {
	Key     string                     `json:"key"`
	Buckets map[int]jitChoice          `json:"buckets"`
	Site    jitSite                    `json:"site"`
	Extra   map[string]json.RawMessage `json:"extra,omitempty"`
}

var (
	jitPlanMu sync.Mutex
	jitPlans  = map[jitSite]map[int]jitChoice{}
	// jitDiskTried: the sites whose plan on disk was looked for.
	jitDiskTried = map[jitSite]bool{}
	// jitForce is the variant a tuning run times (nil: the plan's choice).
	jitForce *jitMoEVariant
	// jitTuning is set while a site is tuned: its own choice is not read.
	jitTuning bool
)

// jitPlanned is the plan's choice for a site at T tokens: ok false when
// the bucket was not measured, base true when ggml's kernel won.
func jitPlanned(s jitSite, T int) (v jitMoEVariant, base, ok bool) {
	// A site's plan on disk is read the first time the site is looked up:
	// a process that starts with plans never runs a guess before them, and
	// its first replies are its later ones.
	jitPlanMu.Lock()
	_, have := jitPlans[s]
	tried := jitDiskTried[s]
	jitDiskTried[s] = true
	jitPlanMu.Unlock()
	if !have && !tried {
		jitLoadPlan(s)
	}
	jitPlanMu.Lock()
	defer jitPlanMu.Unlock()
	if jitForce != nil {
		return *jitForce, false, true
	}
	if jitTuning {
		return v, false, false
	}
	c, ok := jitPlans[s][jitBucket(T)]
	if !ok {
		return v, false, false
	}
	return c.V, c.V.PT == 0 || !c.clears(), true
}

// jitMargin is how much faster than ggml's a variant must time for a plan
// to run it (MEMDOORLLM_GGML_JIT_MARGIN, a fraction; 0.2 by default). A
// call is timed alone; in a step, among the others, Qwen4-35B's expert
// picks timed 1 to 16% faster lost 12 short prompts by 1 to 3% and gained
// nothing steady, while every pick timed 22% faster or more held (finding
// 398). Applied as a plan is read, from the times it holds.
var jitMargin = func() float64 {
	if f, err := strconv.ParseFloat(envvar.Getenv("MEMDOORLLM_GGML_JIT_MARGIN"), 64); err == nil && f >= 0 && f < 1 {
		return f
	}
	return 0.2
}()

// clears says the choice's variant timed under ggml's by jitMargin: a
// plan saved before the margin keeps its times, and is read under it.
func (c jitChoice) clears() bool {
	g, ok := c.Times["ggml"]
	t, ok2 := c.Times[c.V.String()]
	if !ok || !ok2 || g <= 0 {
		return true // no times to judge by: as planned
	}
	return t <= g*(1-jitMargin)
}

// jitVariants are the variants tuned for a site: those that won a bucket
// before (jitWinners), each with both spreads, where any fits; else, or with
// MEMDOORLLM_GGML_JIT_SEARCH=all, every one (jitAllVariants). Every variant
// is compiled (~0.6 s of NVRTC, one at a time) and timed at the probes: a
// fresh Qwen4-35B tuned ~48 a site, 574 images, its first request held past
// 7 minutes (finding 395).
func jitVariants(s jitSite) []jitMoEVariant {
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_SEARCH") == "all" {
		return jitAllVariants(s)
	}
	var vs []jitMoEVariant
	for _, v := range jitWinners() {
		for _, sp := range []int{0, 1} {
			v.Spread = sp
			if v.fits(s.In, s.Out) {
				vs = append(vs, v)
			}
		}
	}
	if len(vs) == 0 {
		return jitAllVariants(s)
	}
	return vs
}

// jitSeeds won a bucket twice or more in the 40 sites tuned with the whole
// search on an RTX 5090 (Qwen4-35B-A3B, Qwen3.8-27B, Inkling 2 Mini): 67 of
// 440 buckets, ggml's kernel the other 373, 27 variants in all (finding 395).
var jitSeeds = []jitMoEVariant{
	{PT: 2, Warps: 4, Unroll: 4, Pipe: 1, KSplit: 2}, {PT: 1, Warps: 8, Unroll: 4, Pipe: 1, KSplit: 2},
	{PT: 8, Warps: 8, Unroll: 4, KSplit: 2}, {PT: 2, Warps: 4, Unroll: 4, KSplit: 1, Async: 1, Stages: 3},
	{PT: 8, Warps: 8, Unroll: 4, Pipe: 1, KSplit: 4}, {PT: 8, Warps: 8, Unroll: 8, Pipe: 1, KSplit: 2},
	{PT: 8, Warps: 4, Unroll: 4, KSplit: 1, Async: 1, Stages: 3}, {PT: 4, Warps: 4, Unroll: 8, Pipe: 1, KSplit: 2},
	{PT: 1, Warps: 8, Unroll: 4, KSplit: 2}, {PT: 4, Warps: 4, Unroll: 4, Pipe: 1, KSplit: 4},
	{PT: 8, Warps: 8, Unroll: 4, Pipe: 1, KSplit: 1}, {PT: 8, Warps: 8, Unroll: 8, KSplit: 1},
	{PT: 1, Warps: 4, Unroll: 4, KSplit: 1}, {PT: 1, Warps: 4, Unroll: 4, Pipe: 1, KSplit: 1},
	{PT: 4, Warps: 8, Unroll: 4, KSplit: 2}, {PT: 2, Warps: 4, Unroll: 4, KSplit: 2, Async: 1, Stages: 3},
	{PT: 4, Warps: 4, Unroll: 4, KSplit: 2},
}

// jitWinners are jitSeeds and every variant a plan saved in the cache
// names (a JVM's profile of the runs before), spread aside, once each.
var jitWinners = sync.OnceValue(func() []jitMoEVariant {
	seen := map[jitMoEVariant]bool{}
	var out []jitMoEVariant
	add := func(v jitMoEVariant) {
		v.Spread = 0
		if v.PT == 0 || seen[v] {
			return
		}
		seen[v] = true
		out = append(out, v)
	}
	for _, v := range jitSeeds {
		add(v)
	}
	if dir := jitCacheDir(); dir != "" {
		paths, _ := filepath.Glob(filepath.Join(dir, "plan-*.json"))
		sort.Strings(paths)
		for _, p := range paths {
			raw, err := os.ReadFile(p)
			var f jitPlanFile
			if err != nil || json.Unmarshal(raw, &f) != nil {
				continue
			}
			bs := make([]int, 0, len(f.Buckets))
			for b := range f.Buckets {
				bs = append(bs, b)
			}
			sort.Ints(bs)
			for _, b := range bs {
				add(f.Buckets[b].V)
			}
		}
	}
	return out
})

// jitAllVariants are every variant: the tokens staged a pass, the warps a
// block, the unroll, the split of the inner dimension, and the ring of
// copies or not.
func jitAllVariants(s jitSite) []jitMoEVariant {
	var vs []jitMoEVariant
	add := func(v jitMoEVariant) {
		for _, sp := range []int{0, 1} {
			v.Spread = sp
			if v.fits(s.In, s.Out) {
				vs = append(vs, v)
			}
		}
	}
	for _, pt := range []int{1, 2, 4, 8} {
		for _, w := range []int{4, 8} {
			for _, u := range []int{4, 8} {
				for _, ks := range []int{1, 2, 4} {
					for _, p := range []int{0, 1} {
						add(jitMoEVariant{PT: pt, Warps: w, Unroll: u, Pipe: p, KSplit: ks})
					}
					// The ring of copies (its own load path: PIPE unused).
					for _, st := range []int{3, 4} {
						add(jitMoEVariant{PT: pt, Warps: w, Unroll: u, KSplit: ks, Async: 1, Stages: st})
					}
				}
			}
		}
	}
	return vs
}

func (v jitMoEVariant) String() string {
	if v.PT == 0 {
		return "ggml"
	}
	sp := ""
	if v.Spread == 1 {
		sp = ".s"
	}
	if v.Async == 1 {
		return fmt.Sprintf("pt%d.w%d.u%d.k%d.a%d%s", v.PT, v.Warps, v.Unroll, max(1, v.KSplit), v.Stages, sp)
	}
	return fmt.Sprintf("pt%d.w%d.u%d.p%d.k%d%s", v.PT, v.Warps, v.Unroll, v.Pipe, max(1, v.KSplit), sp)
}

// jitPlanPath is the plan's file for a site on this card.
func jitPlanPath(s jitSite) string {
	dir := jitCacheDir()
	api := jitSyms()
	if dir == "" || api == nil {
		return ""
	}
	h := sha256.New()
	fmt.Fprintf(h, "plan v3\x00sm_%d\x00nvrtc %d\x00%+v\x00", api.arch, api.nvrtc, s)
	h.Write([]byte(jitPrelude + jitMoEBody + jitRouteBody))
	// A plan timed on uniform routings is not the one timed on the model's:
	// the saved routings are part of its key.
	if data, err := os.ReadFile(jitRoutesPath(s.E, s.K)); err == nil {
		h.Write(data)
	}
	return filepath.Join(dir, "plan-"+hex.EncodeToString(h.Sum(nil))[:24]+".json")
}

// TuneMoE measures the JIT expert kernels against ggml's on an MoE layer's
// own stacks (gate: [E, out, in] for x one a token; down: [E, in', out']
// for x one a slot), K experts a token, at every bucket, unless the plan is
// on disk; the plan then picks each step's kernel. It takes about a second
// a site and bucket set on an RTX 5090; nothing without JIT kernels, with
// MEMDOORLLM_GGML_JIT_MOE off, or MEMDOORLLM_GGML_JIT_TUNE=0 (the heuristic
// of jitMoEPick then).
func (b *Backend) TuneMoE(gw, gs, gb, dw, ds, db engine.Tensor, K, groupSize, bits int, logf func(string, ...any)) {
	if !jitMoEOn() || !b.JITAvailable() || envvar.Getenv("MEMDOORLLM_GGML_JIT_TUNE") == "0" {
		return
	}
	// A training run (profiling, no routings saved yet) runs the guessed
	// variants untuned, so every bucket's route kernel records.
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_PROFILE") == "1" && jitRoutes(int(as(gw).shape[0]), K) == nil {
		b.jitStartProfile()
		logf("jit: profiling the routings; tuned at the next open")
		return
	}
	for _, st := range []struct {
		w, s, bi engine.Tensor
		a1       bool
	}{{gw, gs, gb, true}, {dw, ds, db, false}} {
		tw := as(st.w)
		E, out := tw.shape[0], tw.shape[1]
		in := tw.shape[2] * 32 / bits
		b.planSite(jitSite{In: in, Out: out, E: E, K: K, A1: st.a1}, st.w, st.s, st.bi, groupSize, bits, logf)
	}
}

// jitLoadPlan reads site's plan from disk, if there: true when it did.
func jitLoadPlan(site jitSite) bool {
	path := jitPlanPath(site)
	if path == "" {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var f jitPlanFile
	if json.Unmarshal(raw, &f) != nil || f.Site != site {
		return false
	}
	jitPlanMu.Lock()
	jitPlans[site] = f.Buckets
	jitPlanMu.Unlock()
	return true
}

// jitTuningNow reports whether a tuning run is building the calls.
func jitTuningNow() bool {
	jitPlanMu.Lock()
	defer jitPlanMu.Unlock()
	return jitTuning
}

// planSite gives site a plan: read from disk, or tuned on the weight (w,
// sc, bi) and saved.
func (b *Backend) planSite(site jitSite, w, sc, bi engine.Tensor, groupSize, bits int, logf func(string, ...any)) {
	if jitLoadPlan(site) {
		logf("jit: plan for %+v read from %s", site, jitPlanPath(site))
		return
	}
	t := &siteTune{site: site, dw: jitSiteWeight{w, sc, bi, groupSize, bits}}
	for !t.step(b) {
	}
	t.finish(logf)
}

// finish puts t's plan in and saves it beside the images.
func (t *siteTune) finish(logf func(string, ...any)) {
	site, plan := t.site, t.plan
	jitPlanMu.Lock()
	jitPlans[site] = plan
	jitPlanMu.Unlock()
	var line []string
	for _, bk := range jitBuckets {
		c := plan[bk]
		name := c.V.String()
		if c.V.PT != 0 && !c.clears() {
			name = "ggml, " + name + " short of the margin"
		}
		line = append(line, fmt.Sprintf("%d:%s(%.0f/%.0f us)", bk, name, c.Times[c.V.String()], c.Times["ggml"]))
	}
	logf("jit: tuned %+v in %.1f s (%.1f s of it timing): %v", site, time.Since(t.start).Seconds(), t.timing.Seconds(), line)
	if path := jitPlanPath(site); path != "" {
		if raw, err := json.MarshalIndent(jitPlanFile{Site: site, Buckets: plan}, "", " "); err == nil {
			_ = os.MkdirAll(filepath.Dir(path), 0o755)
			tmp := fmt.Sprintf("%s.%d.tmp", path, os.Getpid())
			if os.WriteFile(tmp, raw, 0o644) == nil {
				_ = os.Rename(tmp, path)
			}
		}
	}
	jitPendingMu.Lock()
	delete(jitQueued, site)
	jitPendingMu.Unlock()
	if t.st != nil {
		t.st.close() // its inputs and the L2 buffer go
		t.st = nil
	}
}

// The sites a model's steps meet, dense products and experts alike, each
// with one of its weights: whatever the model, a site is planned the first
// time a forward meets it, between two steps (JITProfileTick, a JVM's
// compile of a method found hot), never while a step's graph is built. No
// model or family names a site: its shapes do.
type jitSiteWeight struct {
	w, sc, bi       engine.Tensor
	groupSize, bits int
}

var (
	jitPendingMu sync.Mutex
	jitPending   = map[jitSite]jitSiteWeight{}
	// jitQueue: the sites being tuned, a slice of the work each tick
	// (siteTune); jitQueued the same, by site.
	jitQueue        []*siteTune
	jitQueued       = map[jitSite]bool{}
	jitSiteCompiles = map[jitSite]chan struct{}{}
)

// jitForgetFreed drops the sites waiting or being tuned whose weights were
// freed, their backend closed: the tuner is the process's, and another
// backend's tick timed such a site on a freed tensor and aborted (main's
// TestQwen4ReadsTogetherTheTurnsThatGoOn, after a test closed its backend
// with tuning off). Close calls it; such a site is noted again by the next
// call that has no plan for it.
func jitForgetFreed() {
	jitPendingMu.Lock()
	defer jitPendingMu.Unlock()
	freed := func(dw jitSiteWeight) bool {
		memMu.Lock()
		defer memMu.Unlock()
		for _, x := range []engine.Tensor{dw.w, dw.sc, dw.bi} {
			if t, ok := x.(*tensor); ok && t.freed {
				return true
			}
		}
		return false
	}
	for site, dw := range jitPending {
		if freed(dw) {
			delete(jitPending, site)
		}
	}
	kept := jitQueue[:0]
	for _, q := range jitQueue {
		if freed(q.dw) {
			delete(jitQueued, q.site)
			continue
		}
		kept = append(kept, q)
	}
	jitQueue = kept
}

// jitTuneTrace (MEMDOORLLM_GGML_JIT_TUNE_TRACE=1) names each timing before
// it runs, and waits for it: a fault is the last one named.
var jitTuneTrace = envvar.Getenv("MEMDOORLLM_GGML_JIT_TUNE_TRACE") == "1"

// jitTickBudget is the device time a tick gives the tuner: a step waits at
// most this (and one timing past it) for the sites tuned beside it, where a
// whole site's tune (6 to 160 s, compiles included) held it before
// (finding 395).
const jitTickBudget = 20 * time.Millisecond

// jitNoteSite is called by a call whose site has no plan: the plan on
// disk if there is one, else the site waits for the next tick.
func jitNoteSite(site jitSite, dw jitSiteWeight) {
	jitPendingMu.Lock()
	if _, ok := jitPending[site]; ok || jitQueued[site] {
		jitPendingMu.Unlock()
		return
	}
	if jitLoadPlan(site) {
		jitPendingMu.Unlock()
		return
	}
	jitPending[site] = dw
	jitPendingMu.Unlock()
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_TUNE") != "0" {
		jitCompileSite(site)
	}
}

// jitCompileSite compiles site's variants on workers (jitCompileAhead);
// the channel is closed once all are at hand.
func jitCompileSite(site jitSite) <-chan struct{} {
	jitPendingMu.Lock()
	if ch, ok := jitSiteCompiles[site]; ok {
		jitPendingMu.Unlock()
		return ch
	}
	all := make(chan struct{})
	jitSiteCompiles[site] = all
	jitPendingMu.Unlock()
	var chs []<-chan struct{}
	for _, v := range jitVariants(site) {
		chs = append(chs, jitCompileAhead(jitMoESource(site.In, site.A1, site.Gated, site.Dense, v)))
	}
	go func() {
		for _, ch := range chs {
			<-ch
		}
		close(all)
	}()
	return all
}

// jitTunePending tunes the sites met so far, a slice a tick: at most
// jitTickBudget of timings (one at least), on the sites whose variants are
// compiled (jitCompileSite), oldest first. A site runs its guess or ggml's
// kernel until its plan is in. A training run (MEMDOORLLM_GGML_JIT_PROFILE=1)
// leaves an expert site whose routings are not saved yet on the guessed
// variants, which record them; the next open tunes on them.
func (b *Backend) jitTunePending() {
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_TUNE") == "0" {
		return
	}
	jitPendingMu.Lock()
	sites := jitPending
	jitPending = map[jitSite]jitSiteWeight{}
	for site, dw := range sites {
		if !site.Dense && envvar.Getenv("MEMDOORLLM_GGML_JIT_PROFILE") == "1" && jitRoutes(site.E, site.K) == nil {
			defer b.jitStartProfile()
			continue
		}
		jitQueue = append(jitQueue, &siteTune{site: site, dw: dw, ready: jitSiteCompiles[site]})
		jitQueued[site] = true
	}
	queue := append([]*siteTune(nil), jitQueue...)
	jitPendingMu.Unlock()
	start, steps := time.Now(), 0
	for _, t := range queue {
		if t.ready != nil {
			select {
			case <-t.ready:
			default:
				continue // still compiling
			}
		}
		for steps == 0 || time.Since(start) < jitTickBudget {
			steps++
			if t.step(b) {
				t.finish(func(f string, a ...any) { fmt.Fprintf(os.Stderr, f+"\n", a...) })
				jitPendingMu.Lock()
				for i, q := range jitQueue {
					if q == t {
						jitQueue = append(jitQueue[:i], jitQueue[i+1:]...)
						break
					}
				}
				jitPendingMu.Unlock()
				break
			}
		}
		if time.Since(start) >= jitTickBudget {
			return
		}
	}
}

// jitProbes are the buckets every variant is timed at; the jitKeep best of
// them over the probes are then timed at every bucket (a JVM's tiers: a
// quick look at all, a full measure of the few).
var jitProbes = []int{2, 16, 40}

const jitKeep = 6

// jitEvictBytes is the buffer the tuner passes over before each call: twice
// the largest L2 measured (an RTX 5090's 96 MB; a B200's 126 MB fits too).
const jitEvictBytes = 256 << 20

// siteTune is a site's tune, one timing a step (step), so that a tick can
// do a slice of it: ggml's kernel and the variants timed on tokens drawn at
// random to K distinct experts each, the inputs new each round. The probes
// first: every variant at jitProbes, scored by its time over ggml's (a
// variant past twice ggml's time after one round is not timed further: on a
// head of 248,320 rows the worst take milliseconds a call); then ggml's and
// the jitKeep best at every bucket.
type siteTune struct {
	site  jitSite
	dw    jitSiteWeight
	ready <-chan struct{} // closed once its variants are compiled

	st     *siteTimer
	start  time.Time
	timing time.Duration
	all    []jitMoEVariant
	score  []float64
	probe  int     // jitProbes' index
	vi     int     // the variant timed next at the probe (-1: ggml's first)
	base   float64 // ggml's time at the probe
	keep   []jitMoEVariant
	plan   map[int]jitChoice
	bucket int // jitBuckets' index
	ki     int // keep's index timed next at the bucket (-1: ggml's first)
	cur    jitChoice
	bestT  float64
}

// step does one timing of t; done once the plan is whole.
func (t *siteTune) step(b *Backend) (done bool) {
	if t.st == nil {
		t.st = b.newSiteTimer(t.site, t.dw.w, t.dw.sc, t.dw.bi, t.dw.groupSize, t.dw.bits)
		t.all = jitVariants(t.site)
		t.score = make([]float64, len(t.all))
		t.plan = map[int]jitChoice{}
		t.vi, t.ki = -1, -1
		if t.start.IsZero() {
			t.start = time.Now()
		}
	}
	jitPlanMu.Lock()
	jitTuning = true
	jitPlanMu.Unlock()
	t0 := time.Now()
	defer func() {
		t.timing += time.Since(t0)
		jitPlanMu.Lock()
		jitTuning, jitForce = false, nil
		jitPlanMu.Unlock()
	}()
	st := t.st
	if t.probe < len(jitProbes) {
		T := jitProbes[t.probe]
		if t.vi < 0 {
			t.base, t.vi = st.time(nil, T, 0), 0
		} else {
			t.score[t.vi] += st.time(&t.all[t.vi], T, 2*t.base) / t.base
			t.vi++
		}
		if t.vi == len(t.all) {
			t.probe, t.vi = t.probe+1, -1
		}
		if t.probe == len(jitProbes) {
			order := make([]int, len(t.all))
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(i, j int) bool { return t.score[order[i]] < t.score[order[j]] })
			for _, i := range order[:min(jitKeep, len(order))] {
				t.keep = append(t.keep, t.all[i])
			}
		}
		return false
	}
	T := jitBuckets[t.bucket]
	if t.ki < 0 {
		t.cur = jitChoice{Times: map[string]float64{}}
		t.cur.Times["ggml"] = st.time(nil, T, 0)
		t.bestT, t.ki = t.cur.Times["ggml"], 0
	} else {
		v := t.keep[t.ki]
		us := st.time(&v, T, 2*t.bestT)
		t.cur.Times[v.String()] = us
		if us < t.bestT {
			t.bestT, t.cur.V = us, v
		}
		t.ki++
	}
	if t.ki == len(t.keep) {
		t.plan[T] = t.cur
		st.drop(T) // its inputs: a bucket is timed once
		t.bucket, t.ki = t.bucket+1, -1
	}
	return t.bucket == len(jitBuckets)
}

// tuneSite tunes s whole, at once (a test's tune, TuneMoE's).
func (b *Backend) tuneSite(s jitSite, w, sc, bi engine.Tensor, groupSize, bits int) map[int]jitChoice {
	t := &siteTune{site: s, dw: jitSiteWeight{w, sc, bi, groupSize, bits}}
	for !t.step(b) {
	}
	t.st.close()
	return t.plan
}

// siteTimer times a site's calls on the device: its inputs at each token
// count (the saved routings where there are), and the buffer it evicts the
// L2 with.
type siteTimer struct {
	b               *Backend
	s               jitSite
	w, sc, bi       engine.Tensor
	groupSize, bits int
	samples         []jitSample
	r               *rand.Rand
	made            map[int]siteInputs
	evict           engine.Tensor
	few             *jitFewVariant // times the few-row kernel (JITFew) in place of the matmul
}

type siteInputs struct {
	xs, ids  []engine.Tensor
	distinct float64 // the experts a call's routing touches, on average
}

// jitTimedCalls is the calls a timing makes, each with its own input.
const jitTimedCalls = 40

func (b *Backend) newSiteTimer(s jitSite, w, sc, bi engine.Tensor, groupSize, bits int) *siteTimer {
	evict := b.FromFloats(make([]float32, jitEvictBytes/4), jitEvictBytes/4)
	b.Eval(evict)
	// Pinned, as the inputs (in): a site is tuned a slice a tick, and the
	// engine's Sweep frees what a step left unpinned (finding 395).
	b.Pin(evict)
	return &siteTimer{b: b, s: s, w: w, sc: sc, bi: bi, groupSize: groupSize, bits: bits,
		samples: jitRoutes(s.E, s.K), r: rand.New(rand.NewSource(1)), made: map[int]siteInputs{}, evict: evict}
}

func (st *siteTimer) in(T int) siteInputs {
	if v, ok := st.made[T]; ok {
		return v
	}
	b, s := st.b, st.s
	A := 1
	if !s.A1 {
		A = s.K
	}
	v := siteInputs{xs: make([]engine.Tensor, jitTimedCalls), ids: make([]engine.Tensor, jitTimedCalls)}
	var real [][]int32 // the profile's routings of T tokens, if any
	for _, sm := range st.samples {
		if sm.T == T && sm.K == s.K {
			real = append(real, sm.IDs)
		}
	}
	for i := range v.xs {
		id := make([]int32, 0, T*s.K)
		if len(real) > 0 {
			id = append(id, real[i%len(real)]...)
		}
		for t := len(id) / s.K; t < T; t++ {
			for _, e := range st.r.Perm(s.E)[:s.K] {
				id = append(id, int32(e))
			}
		}
		seen := map[int32]bool{}
		for _, e := range id {
			seen[e] = true
		}
		v.distinct += float64(len(seen)) / jitTimedCalls
		x := make([]float32, T*A*s.In)
		for j := range x {
			x[j] = float32(st.r.NormFloat64())
		}
		if s.Dense {
			v.xs[i], v.ids[i] = b.FromFloats(x, 1, T, s.In), nil
			continue
		}
		v.xs[i], v.ids[i] = b.FromFloats(x, 1, T, A, 1, s.In), b.FromInt32(id, 1, T, s.K)
	}
	if s.Dense {
		v.distinct = 1
	}
	b.Eval()
	b.Pin(v.xs...)
	b.Pin(v.ids...)
	st.made[T] = v
	return v
}

// drop unpins T's inputs, timed for the last time.
func (st *siteTimer) drop(T int) {
	if v, ok := st.made[T]; ok {
		st.b.Unpin(v.xs...)
		st.b.Unpin(v.ids...)
		delete(st.made, T)
	}
}

// close unpins what st holds.
func (st *siteTimer) close() {
	for T := range st.made {
		st.drop(T)
	}
	st.b.Unpin(st.evict)
}

// time is a call's time in us at T tokens, ggml's kernel for v nil, else
// the variant: the best of two rounds after one that compiles and lays
// out. Past bound (us, 0 for none) after the first timed round, that
// round's time.
//
// Timed on the device, each call between two clocks in the graph, after a
// pass over a buffer twice an L2 or more: a step reads each layer's weights
// from memory, and 40 calls back to back on one layer's would find a third
// of them in the L2 (the JIT kernel re-reads an expert's weights for each
// chunk of slots: it gained most, 38 us against ggml's 46 here, 55 against
// 51 in the step). The host's cost of making and launching the calls is
// not counted either: replayed steps do not pay it.
func (st *siteTimer) time(v *jitMoEVariant, T int, bound float64) float64 {
	b, s, data := st.b, st.s, st.in(T)
	jitPlanMu.Lock()
	jitForce = v
	jitPlanMu.Unlock()
	best := uint64(1 << 62)
	for round := 0; round < 3; round++ {
		// Only the clocks are held: a call's result is read by its clock
		// alone, and the graph lays the next call's over it. Held, the 40
		// results of the logits' matmul at 40 tokens were a batch of
		// 1,516 MiB, all alive at its peak, at every step a site was tuned
		// (Qwen4-35B: 248,320 logits a token; Analyze, RTX 3090).
		c0, c1 := make([]engine.Tensor, jitTimedCalls), make([]engine.Tensor, jitTimedCalls)
		for i := range c1 {
			var y engine.Tensor
			ev := b.JITEvict(st.evict)
			c0[i] = b.JITClock(ev)
			if st.few != nil {
				few, err := b.JITFew(data.xs[i], st.w, st.sc, st.bi, st.groupSize, st.bits, *st.few)
				if err != nil {
					panic(err)
				}
				y = few
			} else if s.Dense {
				y = b.denseBase(data.xs[i], st.w, st.sc, st.bi, st.groupSize, st.bits, v == nil)
			} else {
				y = b.gatherBase(data.xs[i], st.w, st.sc, st.bi, data.ids[i], st.groupSize, st.bits, v == nil)
			}
			c1[i] = b.JITClock(y)
		}
		if jitTuneTrace {
			name := "ggml"
			if v != nil {
				name = v.String()
			}
			fmt.Fprintf(os.Stderr, "jit: timing %+v %s at %d tokens, round %d\n", s, name, T, round)
		}
		b.Eval(c1...)
		var d uint64
		for i := range c1 {
			d += b.ClockNS(c1[i]) - b.ClockNS(c0[i])
		}
		if round == 0 {
			continue // the first round compiles and lays out
		}
		best = min(best, d)
		if bound > 0 && float64(d)/1e3/jitTimedCalls > bound {
			break
		}
	}
	return float64(best) / 1e3 / jitTimedCalls
}

// gatherBase is GatherQuantMatmul, on ggml's kernel when base.
func (b *Backend) gatherBase(x, w, sc, bi, idx engine.Tensor, groupSize, bits int, base bool) engine.Tensor {
	if base {
		jitBaseOnly = true
		defer func() { jitBaseOnly = false }()
	}
	return b.GatherQuantMatmul(x, w, sc, bi, idx, true, groupSize, bits)
}

// denseBase is QuantMatmul, ggml's kernel when base.
func (b *Backend) denseBase(x, w, sc, bi engine.Tensor, groupSize, bits int, base bool) engine.Tensor {
	if base {
		jitBaseOnly = true
		defer func() { jitBaseOnly = false }()
	}
	return b.QuantMatmul(x, w, sc, bi, true, groupSize, bits)
}

// jitBaseOnly makes the next gathers ggml's (a tuning run's baseline).
var jitBaseOnly bool

// The profile (a JVM's profiling tier): while a bucket runs the guessed
// variant, the route kernel copies each step's routing into a device buffer,
// [count, then jitProfCap samples of jitProfStride: T, K, E, ids...]. The tuner
// times the variants on these routings, not on uniform ones: real routing
// is skewed, fewer experts with more slots each.
const (
	jitProfCap    = 512
	jitProfStride = 3 + 64*32
	jitProfEvery  = 7 // a prime: the samples go round a model's layers
)

var jitProfs sync.Map // *Backend → *tensor

// jitProfile is b's profile buffer while a training run profiles, else
// nil. It is made at the model's open (jitStartProfile), not while a
// step's graph is built: a leaf made there is laid out twice.
func (b *Backend) jitProfile() *tensor {
	if jitProfSaved.Load() {
		return nil
	}
	if p, ok := jitProfs.Load(b); ok {
		return p.(*tensor)
	}
	return nil
}

// jitStartProfile makes b's profile buffer, zeroed, on the device.
func (b *Backend) jitStartProfile() {
	if _, ok := jitProfs.Load(b); ok {
		return
	}
	p := b.FromInt32(make([]int32, 1+jitProfCap*jitProfStride), 1+jitProfCap*jitProfStride)
	b.Eval(p)
	b.Pin(p)
	jitProfs.Store(b, as(p))
}

var (
	jitProfSaved atomic.Bool
	jitProfSteps atomic.Int64
)

// JITProfileTick is called after each decode step. Every 256 steps it
// reads the profile; once full, the routings are saved beside the
// kernels (routes-E<e>-K<k>.json, a JVM's profile kept for the next run's
// compiles) and profiling stops: the next model open tunes on them.
func (b *Backend) JITProfileTick() {
	b.jitTunePending()
	if jitProfSaved.Load() || jitProfSteps.Add(1)%256 != 0 {
		return
	}
	if _, ok := jitProfs.Load(b); !ok {
		return
	}
	ss := b.jitProfiled()
	if len(ss) < jitProfCap {
		return
	}
	jitProfSaved.Store(true)
	byEK := map[[2]int][]jitSample{}
	for _, s := range ss {
		byEK[[2]int{s.E, s.K}] = append(byEK[[2]int{s.E, s.K}], s)
	}
	for ek, s := range byEK {
		if err := jitSaveRoutes(ek[0], ek[1], s); err != nil {
			fmt.Fprintf(os.Stderr, "jit: routes not saved: %v\n", err)
			continue
		}
		fmt.Fprintf(os.Stderr, "jit: saved %d routings of %d experts, top %d, to %s\n", len(s), ek[0], ek[1], jitRoutesPath(ek[0], ek[1]))
	}
}

func jitRoutesPath(E, K int) string {
	return filepath.Join(jitCacheDir(), fmt.Sprintf("routes-E%d-K%d.json", E, K))
}

func jitSaveRoutes(E, K int, s []jitSample) error {
	data, err := json.Marshal(s)
	if err != nil {
		return err
	}
	p := jitRoutesPath(E, K)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// jitRoutes are the saved routings of E experts, top K, if any.
func jitRoutes(E, K int) []jitSample {
	data, err := os.ReadFile(jitRoutesPath(E, K))
	if err != nil {
		return nil
	}
	var s []jitSample
	if json.Unmarshal(data, &s) != nil {
		return nil
	}
	return s
}

// jitSample is one step's routing: T tokens, K experts each, ids t*K+k.
type jitSample struct {
	T, K, E int
	IDs     []int32
}

// jitProfiled reads the samples the route kernels recorded.
func (b *Backend) jitProfiled() []jitSample {
	p, ok := jitProfs.Load(b)
	if !ok {
		return nil
	}
	raw := b.Ints(p.(*tensor))
	n := min((int(raw[0])+jitProfEvery-1)/jitProfEvery, jitProfCap)
	out := make([]jitSample, 0, n)
	for i := 0; i < n; i++ {
		s := raw[1+i*jitProfStride:]
		T, K, E := int(s[0]), int(s[1]), int(s[2])
		if T <= 0 || K <= 0 || T*K > jitProfStride-3 {
			continue
		}
		out = append(out, jitSample{T: T, K: K, E: E, IDs: append([]int32(nil), s[3:3+T*K]...)})
	}
	return out
}

// JITTuneAll tunes, to the end, every site the forwards so far met that
// has no plan, at most for limit, and returns the plan of every site this
// process holds (engine.KernelTuner): what a step tunes a slice of at a
// time (JITProfileTick), done before a measuring run (llm.Analyze) so that
// its loads meet the kernels a server tuned runs.
func (b *Backend) JITTuneAll(limit time.Duration) []engine.KernelPlan {
	start := time.Now()
	for time.Since(start) < limit {
		jitPendingMu.Lock()
		left := len(jitPending) + len(jitQueue)
		jitPendingMu.Unlock()
		if left == 0 {
			break
		}
		t0 := time.Now()
		b.jitTunePending()
		if time.Since(t0) < time.Millisecond {
			time.Sleep(20 * time.Millisecond) // the sites still compile
		}
	}
	jitPlanMu.Lock()
	defer jitPlanMu.Unlock()
	var out []engine.KernelPlan
	for site, plan := range jitPlans {
		for bk, c := range plan {
			kp := engine.KernelPlan{Site: fmt.Sprintf("%+v", site), Tokens: bk, Kernel: "ggml", US: c.Times["ggml"], GGMLUS: c.Times["ggml"]}
			if c.V.PT != 0 && c.clears() {
				kp.Kernel, kp.US = c.V.String(), c.Times[c.V.String()]
			}
			out = append(out, kp)
		}
	}
	slices.SortFunc(out, func(a, c engine.KernelPlan) int {
		return cmp.Or(cmp.Compare(a.Site, c.Site), cmp.Compare(a.Tokens, c.Tokens))
	})
	return out
}
