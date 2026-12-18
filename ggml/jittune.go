//go:build ggml

package ggml

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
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
	return c.V, c.V.PT == 0, true
}

// jitVariants are the variants tuned for a site: the tokens staged a pass,
// the warps a block, and, gated, fewer weights loaded ahead.
func jitVariants(s jitSite) []jitMoEVariant {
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
	start := time.Now()
	plan := b.tuneSite(site, w, sc, bi, groupSize, bits)
	jitPlanMu.Lock()
	jitPlans[site] = plan
	jitPlanMu.Unlock()
	var line []string
	for _, bk := range jitBuckets {
		c := plan[bk]
		line = append(line, fmt.Sprintf("%d:%s(%.0f/%.0f us)", bk, c.V, c.Times[c.V.String()], c.Times["ggml"]))
	}
	logf("jit: tuned %+v in %.1f s: %v", site, time.Since(start).Seconds(), line)
	if path := jitPlanPath(site); path != "" {
		if raw, err := json.MarshalIndent(jitPlanFile{Site: site, Buckets: plan}, "", " "); err == nil {
			_ = os.MkdirAll(filepath.Dir(path), 0o755)
			tmp := fmt.Sprintf("%s.%d.tmp", path, os.Getpid())
			if os.WriteFile(tmp, raw, 0o644) == nil {
				_ = os.Rename(tmp, path)
			}
		}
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
)

// jitNoteSite is called by a call whose site has no plan: the plan on
// disk if there is one, else the site waits for the next tick.
func jitNoteSite(site jitSite, dw jitSiteWeight) {
	jitPendingMu.Lock()
	defer jitPendingMu.Unlock()
	if _, ok := jitPending[site]; ok {
		return
	}
	if jitLoadPlan(site) {
		return
	}
	jitPending[site] = dw
}

// jitTunePending plans the sites met since the last tick. A training run
// (MEMDOORLLM_GGML_JIT_PROFILE=1) leaves an expert site whose routings are
// not saved yet on the guessed variants, which record them; the next open
// tunes on them.
func (b *Backend) jitTunePending() {
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_TUNE") == "0" {
		return
	}
	jitPendingMu.Lock()
	sites := jitPending
	jitPending = map[jitSite]jitSiteWeight{}
	jitPendingMu.Unlock()
	for site, dw := range sites {
		if !site.Dense && envvar.Getenv("MEMDOORLLM_GGML_JIT_PROFILE") == "1" && jitRoutes(site.E, site.K) == nil {
			b.jitStartProfile()
			continue
		}
		b.planSite(site, dw.w, dw.sc, dw.bi, dw.groupSize, dw.bits, func(f string, a ...any) { fmt.Fprintf(os.Stderr, f+"\n", a...) })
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

// tuneSite times ggml's kernel and the variants: tokens drawn at random to
// K distinct experts each, the inputs new each round.
func (b *Backend) tuneSite(s jitSite, w, sc, bi engine.Tensor, groupSize, bits int) map[int]jitChoice {
	jitPlanMu.Lock()
	jitTuning = true
	jitPlanMu.Unlock()
	defer func() {
		jitPlanMu.Lock()
		jitTuning, jitForce = false, nil
		jitPlanMu.Unlock()
	}()
	st := b.newSiteTimer(s, w, sc, bi, groupSize, bits)
	// The probes: every variant, scored by its time over ggml's; a variant
	// past twice ggml's time after one round is not timed further (on a
	// head of 248,320 rows the worst ones take milliseconds a call).
	all := jitVariants(s)
	score := make([]float64, len(all))
	for _, T := range jitProbes {
		base := st.time(nil, T, 0)
		for i := range all {
			score[i] += st.time(&all[i], T, 2*base) / base
		}
	}
	order := make([]int, len(all))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return score[order[i]] < score[order[j]] })
	var keep []jitMoEVariant
	for _, i := range order[:min(jitKeep, len(order))] {
		keep = append(keep, all[i])
	}
	plan := map[int]jitChoice{}
	for _, T := range jitBuckets {
		c := jitChoice{Times: map[string]float64{}}
		c.Times["ggml"] = st.time(nil, T, 0)
		bestT := c.Times["ggml"]
		for _, v := range keep {
			v := v
			us := st.time(&v, T, 2*bestT)
			c.Times[v.String()] = us
			if us < bestT {
				bestT, c.V = us, v
			}
		}
		plan[T] = c
	}
	return plan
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
	st.made[T] = v
	return v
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
		ys := make([]engine.Tensor, jitTimedCalls)
		c0, c1 := make([]engine.Tensor, jitTimedCalls), make([]engine.Tensor, jitTimedCalls)
		for i := range ys {
			ev := b.JITEvict(st.evict)
			c0[i] = b.JITClock(ev)
			if st.few != nil {
				y, err := b.JITFew(data.xs[i], st.w, st.sc, st.bi, st.groupSize, st.bits, *st.few)
				if err != nil {
					panic(err)
				}
				ys[i] = y
			} else if s.Dense {
				ys[i] = b.denseBase(data.xs[i], st.w, st.sc, st.bi, st.groupSize, st.bits, v == nil)
			} else {
				ys[i] = b.gatherBase(data.xs[i], st.w, st.sc, st.bi, data.ids[i], st.groupSize, st.bits, v == nil)
			}
			c1[i] = b.JITClock(ys[i])
		}
		b.Eval(ys...)
		var d uint64
		for i := range ys {
			d += b.ClockNS(c1[i]) - b.ClockNS(c0[i])
		}
		runtime.KeepAlive(ys)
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

// jitPlanSummary lists the plans, for a log.
func jitPlanSummary() string {
	jitPlanMu.Lock()
	defer jitPlanMu.Unlock()
	var out []string
	for s, p := range jitPlans {
		var bs []int
		for k := range p {
			bs = append(bs, k)
		}
		sort.Ints(bs)
		line := fmt.Sprintf("%+v:", s)
		for _, k := range bs {
			line += fmt.Sprintf(" %d=%s", k, p[k].V)
		}
		out = append(out, line)
	}
	sort.Strings(out)
	return fmt.Sprint(out)
}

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
