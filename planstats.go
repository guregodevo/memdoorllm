package llm

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"github.com/guregodevo/memdoorllm/engine"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/guregodevo/memdoorllm/envvar"
)

// PlanStats is what was measured of one checkpoint on one set of cards: a
// planner's statistics, as a database's ANALYZE keeps a table's. A plan is
// counted from them where they exist and from the constants of defaults.go
// where they do not (workingBytes, streamBytes, heldState, the token
// budget's three caches a token: each one model's figure on one card). They
// are kept beside the JIT's plans, which are the same kind of thing: what a
// card told about a model, measured once and read at the next start.
type PlanStats struct {
	Model       string
	DeviceBytes int64
	Devices     int
	// Points are the device's memory at the peak of loads of known streams
	// and tokens: what the memory model is fitted to.
	Points []MemPoint
	// Cells are loads measured with a parameter at a value (planParams).
	Cells []PlanCell
	// Kernels are the JIT's tuned kernels on this card: each site's kernel
	// at each bucket of tokens a call and its time against ggml's, tuned
	// by Analyze before its loads (engine.KernelTuner).
	Kernels []engine.KernelPlan `json:",omitempty"`
	// Bandwidth is the bytes a second the card read its memory at, measured
	// (engine.BandwidthReader): a step's ceiling is the bytes it reads
	// over it (rule 5).
	Bandwidth int64 `json:",omitempty"`
}

// jointParam names the cells of the chosen values measured together
// ("chosen") against every default ("defaults"): SCOOT's and
// AIConfigurator's check of a configuration chosen a parameter at a time.
const jointParam = "joint"

// MemPoint is one load's memory: Streams conversations of Tokens tokens
// each (a prompt and its reply) decoded together took the device from Base
// bytes in use (the weights loaded, nothing served) to Peak. NoRoom counts
// the times the run was out of device memory: such a point bounds the
// model, it is not fitted.
type MemPoint struct {
	Streams, Tokens int
	Base, Peak      int64
	NoRoom          int
	// What Analyze found the peak made of: the forwards' batches of
	// results while the load's prompts were begun (their reads, the rows
	// joining) and while its replies stepped, and what the engine's
	// buffers held at the peak, by what for (ggml's ledger). Nil for a
	// point measured by another engine than this one's.
	Prompt, Step *ForwardStats    `json:",omitempty"`
	Held         map[string]int64 `json:",omitempty"`
}

// ForwardStats is a phase's forwards by the bytes of their batch of
// results (the graph allocator's buffer): how many, their p50 and p99
// (within 1%: engine.QuantileSketch) and largest, and what the largest
// held at its peak by op ("buffer" its buffer; engine.PeakReader).
type ForwardStats struct {
	N             int
	P50, P99, Max int64
	ByOp          map[string]int64 `json:",omitempty"`
}

// PlanCell is one load measured with Param at Value: the load's name
// (one, burst, short, staggered, agents), the box's tok/s and the
// counter-metrics of AGENTS.md rule 20, the decode steps by path, and the
// next token's KL from the parameter's default where it was measured (-1:
// not measured).
type PlanCell struct {
	Param, Value string
	Load         string
	Streams      int
	PromptTokens int
	ReplyTokens  int
	TokS         float64
	OneStream    float64
	FirstP50     float64
	FirstP90     float64
	GapP90       float64
	Replay       int
	Record       int
	Plain        int
	NoRoom       int
	KL           float64
	// Round is the run's place among the alternated runs of one parameter
	// (ANALYZE: planRounds of each value, in turn), Peak the device's
	// bytes in use at the load's peak.
	Round int   `json:",omitempty"`
	Peak  int64 `json:",omitempty"`
	// KLFloor is the KL two readings the model gives alike part by (two
	// other chunkings of one prompt, playbook 7.8): a value's KL counts
	// as the same quality within it.
	KLFloor float64 `json:",omitempty"`
	// Ceiling is the most tok/s the load's step allows: the bytes the plan
	// says it reads, over the card's measured bandwidth (rule 5).
	Ceiling float64 `json:",omitempty"`
}

// share is the cell's tok/s as a share of its ceiling, said, "" with none.
func (c PlanCell) share() string {
	if c.Ceiling <= 0 {
		return ""
	}
	return fmt.Sprintf(", %.0f%% of %.0f", 100*c.TokS/c.Ceiling, c.Ceiling)
}

// worseThan is how cell m, of load, is worse than b by more than spread,
// "" when it is not: out of room more often, fewer tok/s, a later first
// token or longest gap, more steps plain.
func (m PlanCell) worseThan(b PlanCell, load string, spread float64) string {
	switch {
	case m.NoRoom > b.NoRoom:
		return load + ": out of device memory"
	case m.TokS < b.TokS*(1-spread):
		return fmt.Sprintf("%s: %.1f against %.1f tok/s", load, m.TokS, b.TokS)
	case b.FirstP50 > 0 && m.FirstP50 > b.FirstP50*(1+spread)+0.01:
		return fmt.Sprintf("%s: first token %.2f against %.2f s", load, m.FirstP50, b.FirstP50)
	case b.GapP90 > 0 && m.GapP90 > b.GapP90*(1+spread)+0.01:
		return fmt.Sprintf("%s: longest gap %.2f against %.2f s", load, m.GapP90, b.GapP90)
	case m.Plain > b.Plain+(b.Replay+b.Record+b.Plain)/50:
		return fmt.Sprintf("%s: %d steps plain against %d", load, m.Plain, b.Plain)
	}
	return ""
}

// betterThan is whether m is better than b by more than spread: more
// tok/s, an earlier first token, out of room less often.
func (m PlanCell) betterThan(b PlanCell, spread float64) bool {
	return (b.TokS > 0 && m.TokS > b.TokS*(1+spread)) || (b.FirstP50 > 0.05 && m.FirstP50 < b.FirstP50*(1-spread)-0.01) || b.NoRoom > m.NoRoom
}

// key is the load a cell measured: its name and its shape. Values are
// compared at one key.
func (c PlanCell) key() string {
	return fmt.Sprintf("%s %dx%d", c.Load, c.Streams, c.PromptTokens)
}

// planStatsPath is the file a checkpoint's statistics on devices cards of
// device bytes together are kept in, "" when there is no cache directory.
func planStatsPath(modelDir string, device int64, devices int) string {
	d := envvar.Getenv("MEMDOORLLM_JIT_CACHE")
	if d == "" {
		u, err := os.UserCacheDir()
		if err != nil {
			return ""
		}
		d = filepath.Join(u, "memdoorllm", "jit")
	}
	// The checkpoint, however it was named: a directory holding one build
	// in GGUF is that build's file (ggufOf). analyze keyed a directory's
	// statistics by the directory and a server by the file it opened, and
	// found none (DeepSeek V4.1 Flash, 2027-01-01: analyzed twice).
	if g, err := ggufOf(modelDir); err == nil {
		modelDir = g
	}
	abs, _ := filepath.Abs(modelDir)
	// A card's memory as a backend reads it moves by a few MiB with the
	// driver: the nearest 0.1 GB names the card.
	h := sha256.Sum256([]byte(fmt.Sprintf("%s\x00%d\x00%d", abs, (device+5e7)/1e8, max(devices, 1))))
	return filepath.Join(d, fmt.Sprintf("planstats-%x.json", h[:8]))
}

// LoadPlanStats reads the statistics of modelDir on the cards, empty when
// none were kept.
func LoadPlanStats(modelDir string, device int64, devices int) PlanStats {
	s := PlanStats{Model: filepath.Base(modelDir), DeviceBytes: device, Devices: max(devices, 1)}
	p := planStatsPath(modelDir, device, devices)
	if p == "" {
		return s
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return s
	}
	var kept PlanStats
	if json.Unmarshal(b, &kept) != nil {
		return s
	}
	kept.DeviceBytes, kept.Devices = device, max(devices, 1)
	return kept
}

// Save keeps the statistics, written whole beside the old file and moved
// over it.
func (s PlanStats) Save(modelDir string) error {
	p := planStatsPath(modelDir, s.DeviceBytes, s.Devices)
	if p == "" {
		return fmt.Errorf("no cache directory to keep a plan's statistics in (MEMDOORLLM_JIT_CACHE)")
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(s, "", " ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(p+".tmp", b, 0o644); err != nil {
		return err
	}
	return os.Rename(p+".tmp", p)
}

// MemModel is the device memory a model's serving takes beside what is in
// use once it is loaded: Working whatever the load, and for each stream its
// recurrent state StateCopies times and its cache a token TokenCopies times
// (the caches, their copies while rows stack, the pools they are stacked
// into, the results of the step). Margin is the most a measured peak passed
// the model. Points is how many loads it was fitted to, 0 for the
// constants.
//
//	peak = base + Working + streams x (StateCopies x state + TokenCopies x tokenBytes x tokens)
type MemModel struct {
	Base, Working            int64
	StateCopies, TokenCopies float64
	Margin                   int64
	Points                   int
}

// stream is the bytes one stream of tokens tokens takes.
func (m MemModel) stream(tokenBytes, stateBytes int64, tokens int) int64 {
	return int64(m.StateCopies*float64(stateBytes) + m.TokenCopies*float64(tokenBytes)*float64(tokens))
}

// room is the device memory left for the streams.
func (m MemModel) room(device int64) int64 { return device - m.Base - m.Working - m.Margin }

// streams is the conversations of tokens tokens the device holds together,
// at least 1 and at most maxStreams.
func (m MemModel) streams(device, tokenBytes, stateBytes int64, tokens int) int {
	per := m.stream(tokenBytes, stateBytes, tokens)
	if per <= 0 || m.room(device) <= 0 {
		return 1
	}
	return int(max(1, min(maxStreams, m.room(device)/per)))
}

// tokenBudget is the tokens streams replies decoding together may hold: the
// room past their states, over a token's bytes as the model counts them.
func (m MemModel) tokenBudget(device, tokenBytes, stateBytes int64, streams int) int {
	per := m.TokenCopies * float64(tokenBytes)
	left := float64(m.room(device)) - float64(streams)*m.StateCopies*float64(stateBytes)
	if per <= 0 || left <= 0 {
		return 0
	}
	return int(left / per)
}

// minFitPoints is the fewest loads a memory model is fitted to: one more
// than its unknowns, so that the fit has a residual to show.
func minFitPoints(stateBytes int64) int {
	if stateBytes > 0 {
		return 4
	}
	return 3
}

// MemModel fits the memory model of a model of tokenBytes of cache a token
// and stateBytes of state a conversation to the statistics' points, by
// least squares; ok is false, with why, when the points do not say it: too
// few, all of one shape, or a fit with a negative part (a peak that falls
// as the load grows is another holder's memory, not the streams').
func (s PlanStats) MemModel(tokenBytes, stateBytes int64) (MemModel, string, bool) {
	var pts []MemPoint
	for _, p := range s.Points {
		if p.NoRoom == 0 && p.Peak > p.Base && p.Streams > 0 && p.Tokens > 0 {
			pts = append(pts, p)
		}
	}
	if tokenBytes <= 0 {
		return MemModel{}, "the config gives no cache bytes a token", false
	}
	if need := minFitPoints(stateBytes); len(pts) < need {
		return MemModel{}, fmt.Sprintf("%d loads measured with room, %d needed", len(pts), need), false
	}
	// Columns: 1, streams x state, streams x tokens x tokenBytes, in GB so
	// that the normal equations are well scaled.
	cols := 3
	if stateBytes <= 0 {
		cols = 2
	}
	row := func(p MemPoint) []float64 {
		r := []float64{1, float64(p.Streams) * float64(stateBytes) / 1e9, float64(p.Streams) * float64(p.Tokens) * float64(tokenBytes) / 1e9}
		if cols == 2 {
			return []float64{r[0], r[2]}
		}
		return r
	}
	ata := make([][]float64, cols)
	for i := range ata {
		ata[i] = make([]float64, cols+1)
	}
	for _, p := range pts {
		r, y := row(p), float64(p.Peak-p.Base)/1e9
		for i := range cols {
			for j := range cols {
				ata[i][j] += r[i] * r[j]
			}
			ata[i][cols] += r[i] * y
		}
	}
	x, ok := solve(ata)
	if !ok {
		return MemModel{}, "the loads measured are all of one shape: vary the streams and the tokens", false
	}
	m := MemModel{Base: pts[0].Base, Working: int64(x[0] * 1e9), TokenCopies: x[cols-1], Points: len(pts)}
	if cols == 3 {
		m.StateCopies = x[1]
	}
	for _, p := range pts {
		m.Base = max(m.Base, p.Base)
	}
	if m.Working < 0 || m.TokenCopies <= 0 || m.StateCopies < 0 {
		return MemModel{}, fmt.Sprintf("the fit has a negative part (working %.2f GB, %.2f states, %.2f caches a token): the peaks do not grow with the load", x[0], m.StateCopies, m.TokenCopies), false
	}
	for _, p := range pts {
		over := (p.Peak - p.Base) - (m.Working + int64(p.Streams)*m.stream(tokenBytes, stateBytes, p.Tokens))
		m.Margin = max(m.Margin, over)
	}
	return m, "", true
}

// solve is Gaussian elimination with partial pivoting of the augmented
// matrix a; ok is false for a singular one.
func solve(a [][]float64) ([]float64, bool) {
	n := len(a)
	for c := range n {
		p := c
		for r := c + 1; r < n; r++ {
			if math.Abs(a[r][c]) > math.Abs(a[p][c]) {
				p = r
			}
		}
		if math.Abs(a[p][c]) < 1e-9 {
			return nil, false
		}
		a[c], a[p] = a[p], a[c]
		for r := range n {
			if r == c {
				continue
			}
			f := a[r][c] / a[c][c]
			for k := c; k <= n; k++ {
				a[r][k] -= f * a[c][k]
			}
		}
	}
	x := make([]float64, n)
	for i := range n {
		x[i] = a[i][n] / a[i][i]
	}
	return x, true
}

// constantsModel is the memory model the constants of defaults.go amount
// to for architecture a, for a plan to show beside a measured one: the
// working reserve, and a stream's state and cache as its streams are
// counted. Its token budget is another count (three caches a token), which
// is why the default streams of a plain model pass its own budget.
func constantsModel(a arch, weights int64) MemModel {
	m := MemModel{Base: weights, Working: a.reserve(), TokenCopies: 1}
	switch {
	case a.hyper:
		m.StateCopies = float64(hyperStateCopies) / 2
	case a.plain:
		m.StateCopies = 3.5
	}
	return m
}

// planParam is a setting whose best value is a card's and a model's to
// tell, with the values to measure: a planner's variable. Default is the
// value main gives it (a constant of defaults.go or a fast path's), and
// Why what that value was measured on. SameBits says the values give the
// same bits: one that does not is chosen only with its KL measured.
type planParam struct {
	Env      string
	Values   []string
	Default  func(a arch, streams int) string
	Valid    func(a arch, streams, devices int) bool
	SameBits bool
	// Sampling: it acts on the tokens drawn, not on a greedy decode's
	// time: ANALYZE, decoding greedily, does not buy runs of it.
	Sampling bool
	// Chunk: its value is the tokens a prompt is read in at a time (0 for
	// whole): ANALYZE measures its KL as the same prompt read in those
	// chunks, against a floor of two other chunkings (rule 9).
	Chunk bool
	// Requests: its value is a count of requests taken together. Values
	// at or above a load's requests do the same there, and are measured
	// as one (#553: 6, 20 and 40 on a burst of 4, 94.6 to 94.9 tok/s).
	Requests bool
	Why      string
}

// values is the values to measure at streams requests with def the
// default, def first: of the values that many requests cannot tell apart,
// the default if it is one of them, else the smallest.
func (p planParam) values(def string, streams int) []string {
	out := []string{def}
	same := ""
	if n, err := strconv.Atoi(def); p.Requests && err == nil && n >= streams {
		same = def
	}
	for _, v := range p.Values {
		if v == def {
			continue
		}
		if n, err := strconv.Atoi(v); p.Requests && err == nil && n >= streams {
			if same != "" {
				continue
			}
			same = v
		}
		out = append(out, v)
	}
	return out
}

// inStore reports whether a's conversations are kept in the store of cells
// (defaults.go, MEMDOORLLM_CELLS): fixed rows do nothing there (finding 463).
func inStore(a arch) bool {
	return (a.hyper || a.plain || a.deltaNet) && envvar.Getenv("MEMDOORLLM_CELLS") != "0"
}

func fixed(v string) func(arch, int) string { return func(arch, int) string { return v } }

func anyArch(arch, int, int) bool { return true }

// planParams are the planner's variables beside the memory model: each a
// size or a switch that docs/flags.md gives one value for every model of an
// architecture, from one model's measurement. A row is added with the
// measurement that showed the value matters.
var planParams = []planParam{
	{Env: "MEMDOORLLM_KV", Values: []string{"f16", "q8_0"}, Default: fixed("f16"), Valid: anyArch,
		Why: "the keys' cache in 8 bits: half the bytes a step reads of them and room for more streams; Inkling 2 at 8 streams 196 -> 162 tok/s, 12 fit where 8 did (rule 12)"},
	{Env: "MEMDOORLLM_PREFILL_SLICE", Values: []string{"0", "256", "512", "1024"}, Chunk: true, Valid: func(a arch, streams, _ int) bool { return streams >= 2 },
		Default: func(a arch, streams int) string {
			if streams >= 2 && (a.deltaNet || a.plain || a.relAttn) {
				return "512"
			}
			return "0"
		}, SameBits: false,
		Why: "the 27B, 20 arrivals: a stream's longest gap 0.54 -> 0.20 s at 512, 0.12 at 256 with the first token 0.06 s later; a burst of 12 -7% (finding 95)"},
	{Env: "MEMDOORLLM_PREFILL_ALL", Values: []string{"1", "6", "20", "40"}, Requests: true, Valid: func(a arch, streams, _ int) bool { return streams >= 2 },
		Default: func(a arch, streams int) string {
			if streams >= 6 {
				return "20"
			}
			return "1"
		}, SameBits: true,
		Why: "the 27B at 20 streams: 6 gave 447.5 -> 522.5 tok/s; Qwen4 at 40 slots, all at once ran out of room 17 to 51 times (findings 44, 147)"},
	{Env: "MEMDOORLLM_MMQ_FEW_ROWS", Values: []string{"24", "40"}, Default: fixed("40"), Valid: func(a arch, streams, _ int) bool { return streams > 24 },
		Why: "Inkling 2 Mini at 40 short 1,601 -> 1,644 tok/s; the 27B not measured (finding 284)"},
	{Env: "MEMDOORLLM_GGML_TOPK", Values: []string{"84", "256"}, Valid: anyArch, Sampling: true,
		Default: func(a arch, _ int) string {
			if a.relAttn {
				return "256"
			}
			return topKDefault
		}, SameBits: true,
		Why: "draws past the candidates: 68 of 20,000 with 84, 11 with 256 (Inkling 2)"},
	{Env: "MEMDOORLLM_GGML_JIT_FUSE", Values: []string{"0", "1"}, Default: fixed("0"), Valid: anyArch, SameBits: true,
		Why: "Inkling 2 Mini loses every load with it, Qwen4-35B gains 1-2% and lost a burst of 40 by 2.6% in a round (finding 394)"},
	{Env: "MEMDOORLLM_FIXED_ROWS", Values: []string{"0", "1"}, Valid: func(a arch, streams, _ int) bool { return streams >= 2 && !inStore(a) },
		Default: func(a arch, streams int) string {
			if streams >= 2 && (a.deltaNet || a.relAttn || a.plain) {
				return "1"
			}
			return "0"
		}, SameBits: true,
		Why: "the 27B: 16 agents 541-556 against 459-464 tok/s in place (finding 157); Qwen4: one stream 165.8 against 180.8 in place (finding 371)"},
	{Env: "MEMDOORLLM_HOST_MARKS_LATER", Values: []string{"0", "1"}, Default: fixed("0"), Valid: func(a arch, streams, _ int) bool { return a.deltaNet && streams >= 2 }, SameBits: true,
		Why: "first token p50 -20 to -40 ms with staggered arrivals, a burst's peak +2-3 GB (finding 94)"},
	{Env: "MEMDOORLLM_AWAIT_ARRIVALS", Values: []string{"0", "1"}, Default: fixed("0"), Valid: func(a arch, streams, _ int) bool { return streams >= 2 },
		Why: "12 short 859.0 -> 866.1 tok/s; 8 agents 574-581 -> 478-482 and the first token 0.27 -> 0.63 s (findings 318, 321)"},
	{Env: "MEMDOORLLM_ROW_GROUPS", Values: []string{"0", "2"}, Valid: func(a arch, streams, devices int) bool { return devices >= 2 && streams >= 4 },
		Default: func(a arch, streams int) string {
			if a.hyper && streams >= 4 {
				return "2"
			}
			return "0"
		}, SameBits: true,
		Why: "2x RTX 3090, Qwen4-35B: 12 short 531 -> 634-659 tok/s, 40 short 846-851 -> 1,023-1,029 (finding 432)"},
}

// cells is the cells measured for the parameter: its own, and those run at
// main's settings (Param ""), which are its default's (def), their KL 0:
// the default is what a KL is from. A cell of its own at def comes after
// and replaces main's.
func (p planParam) cells(def string, all []PlanCell) []PlanCell {
	var out []PlanCell
	// Its default measured beside its values (ANALYZE's coordinate
	// descent: the other parameters as chosen so far) is its baseline;
	// main's settings' loads only when it has none.
	own := slices.ContainsFunc(all, func(c PlanCell) bool { return c.Param == p.Env && c.Value == def })
	for _, c := range all {
		if c.Param == "" && !own {
			c.Param, c.Value, c.KL = p.Env, def, 0
			out = append(out, c)
		}
	}
	for _, c := range all {
		if c.Param == p.Env {
			if c.Value == def {
				c.KL = 0
			}
			out = append(out, c)
		}
	}
	return out
}

// planRounds is the runs of a load each value needs before a difference
// counts, alternated on one box (rule 18: a shared rented host is noisy,
// one run each proves nothing; playbook 2.17: at least four runs a build).
const planRounds = 4

// runs are one value's runs of one load.
type runs []PlanCell

// span is the lowest, highest and mean of f over r.
func (r runs) span(f func(PlanCell) float64) (lo, hi, mean float64) {
	for i, c := range r {
		v := f(c)
		if i == 0 || v < lo {
			lo = v
		}
		if i == 0 || v > hi {
			hi = v
		}
		mean += v / float64(len(r))
	}
	return lo, hi, mean
}

// against compares runs m with b, both of load, by their ranges: worse
// names what every run of m lost to every run of b (tok/s, the first
// token, the longest gap, steps plain) or that m ran out of device memory
// where b did not; better is whether every run of m beat every run of b in
// tok/s or the first token, or b ran out of memory and m did not. Ranges
// that overlap are within the spread: no constant decides it.
func (m runs) against(b runs, load string) (worse string, better bool) {
	tokS := func(c PlanCell) float64 { return c.TokS }
	first := func(c PlanCell) float64 { return c.FirstP50 }
	gap := func(c PlanCell) float64 { return c.GapP90 }
	plain := func(c PlanCell) float64 { return float64(c.Plain) }
	room := func(c PlanCell) float64 { return float64(c.NoRoom) }
	mt, Mt, mtm := m.span(tokS)
	bt, Bt, btm := b.span(tokS)
	mf, Mf, _ := m.span(first)
	bf, Bf, _ := b.span(first)
	mg, _, _ := m.span(gap)
	_, Bg, _ := b.span(gap)
	mp, _, _ := m.span(plain)
	_, Bp, _ := b.span(plain)
	_, Mr, _ := m.span(room)
	_, Br, _ := b.span(room)
	switch {
	case Mr > 0 && Br == 0:
		return load + ": out of device memory", false
	case Mt < bt:
		return fmt.Sprintf("%s: %.1f against %.1f tok/s (every run)", load, mtm, btm), false
	case mf > Bf:
		return fmt.Sprintf("%s: first token %.2f-%.2f against %.2f-%.2f s", load, mf, Mf, bf, Bf), false
	case mg > Bg:
		return fmt.Sprintf("%s: longest gap past every run of the default's", load), false
	case mp > Bp:
		return fmt.Sprintf("%s: more steps plain in every run", load), false
	}
	return "", mt > Bt || Mf < bf || (Br > 0 && Mr == 0)
}

// ParamChoice is a planner's verdict on one parameter: the value main
// gives it, the value the statistics choose (Default again when they
// choose none), and why.
type ParamChoice struct {
	Env, Default, Chosen string
	Measured             []string // the values with a cell each
	Why                  string
	// Streams is the streams of the cell an SLA's value was chosen by, 0
	// with no SLA.
	Streams int
}

// choose is AGENTS.md rule 9 made a function: a value replaces the default
// when, in every load measured for both, planRounds runs each, it is no
// worse than the default (runs.against: the first token, the longest gap,
// tok/s, steps plain, out of room), in one of them better, and it gives
// the same bits or its KL was measured. Among such values the one with the
// largest mean gain in tok/s.
func (p planParam) choose(def string, cells []PlanCell) ParamChoice {
	c := ParamChoice{Env: p.Env, Default: def, Chosen: def}
	by := map[string]map[string]runs{} // value, load
	for _, cell := range p.cells(def, cells) {
		if by[cell.Value] == nil {
			by[cell.Value] = map[string]runs{}
			c.Measured = append(c.Measured, cell.Value)
		}
		by[cell.Value][cell.key()] = append(by[cell.Value][cell.key()], cell)
	}
	sort.Strings(c.Measured)
	base := by[def]
	if len(base) == 0 {
		c.Why = "not measured here: main's value, from " + p.Why
		return c
	}
	best := 0.0
	var lost []string
	for _, v := range c.Measured {
		if v == def {
			continue
		}
		gain, loads, better, worse, few := 0.0, 0, false, "", false
		klHeld, klSaid := p.SameBits, "its KL was not measured"
		for load, b := range base {
			m, ok := by[v][load]
			if !ok {
				continue
			}
			loads++
			for _, c := range m {
				switch {
				case c.KL < 0:
				case c.KL <= c.KLFloor:
					klHeld = true
				default:
					klSaid = fmt.Sprintf("its next token's KL %.4f is past the floor of %.4f", c.KL, c.KLFloor)
				}
			}
			if len(m) < planRounds || len(b) < planRounds {
				few = true
				continue
			}
			w, bt := m.against(b, load)
			if w != "" {
				worse = w
				break
			}
			_, _, mm := m.span(func(c PlanCell) float64 { return c.TokS })
			_, _, bm := b.span(func(c PlanCell) float64 { return c.TokS })
			if bm > 0 {
				gain += mm/bm - 1
			}
			better = better || bt
		}
		switch {
		case loads == 0:
			lost = append(lost, v+" shares no load with "+def)
		case worse != "":
			lost = append(lost, v+" loses "+worse)
		case few:
			lost = append(lost, fmt.Sprintf("%s has a load of fewer than %d runs a value: one run each proves nothing (rule 18)", v, planRounds))
		case !better:
			lost = append(lost, v+" is within the spread of its runs")
		case !klHeld:
			lost = append(lost, v+" gains but changes bits and "+klSaid)
		case gain/float64(loads) > best:
			best, c.Chosen = gain/float64(loads), v
			c.Why = fmt.Sprintf("%s: no load of %d worse in %d runs each, one better in every run, tok/s %+.1f%% on average", v, loads, planRounds, 100*gain/float64(loads))
		}
	}
	if c.Chosen == def {
		c.Why = "main's value kept"
		if len(lost) > 0 {
			c.Why += ": " + strings.Join(lost, "; ")
		}
	}
	return c
}

// Choices is the planner's verdict on each parameter that applies to
// architecture a at streams over devices.
func (s PlanStats) Choices(a arch, streams, devices int) []ParamChoice {
	var out []ParamChoice
	for _, p := range planParams {
		if !p.Valid(a, streams, devices) {
			continue
		}
		out = append(out, p.choose(p.Default(a, streams), s.Cells))
	}
	// The chosen values together against every default, in each load:
	// kept only when no load is worse and one better (runs.against).
	chosen, defaults := map[string]runs{}, map[string]runs{}
	for _, c := range s.Cells {
		switch {
		case c.Param == jointParam && c.Value == "chosen":
			chosen[c.key()] = append(chosen[c.key()], c)
		case c.Param == jointParam && c.Value == "defaults":
			defaults[c.key()] = append(defaults[c.key()], c)
		}
	}
	if len(chosen) == 0 {
		return out
	}
	why, better := "", false
	for load, b := range defaults {
		m := chosen[load]
		if len(m) < planRounds || len(b) < planRounds {
			why = fmt.Sprintf("%s: fewer than %d runs together", load, planRounds)
			break
		}
		w, bt := m.against(b, load)
		if w != "" {
			why = w
			break
		}
		better = better || bt
	}
	if why == "" && !better {
		why = "within the spread of their runs in every load"
	}
	if why == "" {
		return out
	}
	for i := range out {
		if out[i].Chosen != out[i].Default {
			out[i].Why = fmt.Sprintf("main's value kept: %s=%s alone, but the values chosen together: %s", out[i].Env, out[i].Chosen, why)
			out[i].Chosen = out[i].Default
		}
	}
	return out
}

// Todo is what ANALYZE has still to measure for the plan to be the
// statistics' and not the constants': the memory loads missing for a fit,
// and each parameter's values with no cell, as NAME=value.
func (s PlanStats) Todo(a arch, streams, devices int, stateBytes int64) (points int, cells []string) {
	fitted := 0
	for _, p := range s.Points {
		if p.NoRoom == 0 && p.Peak > p.Base {
			fitted++
		}
	}
	points = max(0, minFitPoints(stateBytes)-fitted)
	for _, c := range s.Choices(a, streams, devices) {
		for _, p := range planParams {
			if p.Env != c.Env {
				continue
			}
			for _, v := range p.values(c.Default, streams) {
				if !contains(c.Measured, v) {
					cells = append(cells, p.Env+"="+v)
				}
			}
		}
	}
	return points, cells
}

func contains(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

// SLA is what a run must give its users, a query's WHERE: the planner
// takes, among the values measured, the ones whose load held it, and of
// those the fastest; with none it refuses. A zero field asks nothing.
// Promised only from cells measured on this checkpoint and these cards: a
// constant cannot promise a first token.
type SLA struct {
	// Load is the load the SLA is for, as ANALYZE names its cells: one,
	// burst, short, staggered, agents.
	Load string
	// FirstToken and Gap are the most seconds to a request's first token
	// (p90) and between two tokens of a reply (p90 of the longest).
	FirstToken, Gap float64
	// StreamTokS is the fewest tokens a second one stream decodes at.
	StreamTokS float64
	// KL is the most the next token may part from the default's, in nats.
	KL float64
}

// Asked is whether the SLA asks anything.
func (s SLA) Asked() bool { return s.FirstToken > 0 || s.Gap > 0 || s.StreamTokS > 0 || s.KL > 0 }

// broken is why cell c does not hold the SLA, "" when it does. A run out
// of device memory or with plain steps where it had recorded ones holds
// none.
func (s SLA) broken(c PlanCell) string {
	switch {
	case c.NoRoom > 0:
		return fmt.Sprintf("out of device memory %d times", c.NoRoom)
	case s.FirstToken > 0 && c.FirstP90 > s.FirstToken:
		return fmt.Sprintf("first token p90 %.2f s, past %.2f", c.FirstP90, s.FirstToken)
	case s.Gap > 0 && c.GapP90 > s.Gap:
		return fmt.Sprintf("longest gap p90 %.2f s, past %.2f", c.GapP90, s.Gap)
	case s.StreamTokS > 0 && c.OneStream < s.StreamTokS:
		return fmt.Sprintf("one stream %.1f tok/s, under %.1f", c.OneStream, s.StreamTokS)
	case s.KL > 0 && c.KL > s.KL:
		return fmt.Sprintf("the next token %.4f nats from the default's, past %.4f", c.KL, s.KL)
	case s.KL > 0 && c.KL < 0:
		return "its KL was not measured"
	}
	return ""
}

// meet is the parameter's value for the SLA: of the values whose cell of
// the SLA's load holds it, the one with the most tok/s (the default at a
// default's runs reach the fastest's). ok is false when no measured value holds it, or
// none was measured: Why says which.
func (p planParam) meet(def string, cells []PlanCell, sla SLA) (ParamChoice, bool) {
	c := ParamChoice{Env: p.Env, Default: def, Chosen: def}
	by := map[string]runs{}
	for _, cell := range p.cells(def, cells) {
		if cell.Load != sla.Load {
			continue
		}
		if by[cell.Value] == nil {
			c.Measured = append(c.Measured, cell.Value)
		}
		by[cell.Value] = append(by[cell.Value], cell)
	}
	sort.Strings(c.Measured)
	if len(c.Measured) == 0 {
		c.Why = fmt.Sprintf("no %q load measured for it: nothing to promise from", sla.Load)
		return c, false
	}
	// A value holds the SLA when every run of it did.
	tokS := func(c PlanCell) float64 { return c.TokS }
	var held, broke []string
	for _, v := range c.Measured {
		why := ""
		for _, r := range by[v] {
			if why = sla.broken(r); why != "" {
				break
			}
		}
		if why != "" {
			broke = append(broke, v+": "+why)
			continue
		}
		held = append(held, v)
	}
	if len(held) == 0 {
		c.Why = "no measured value holds the SLA: " + strings.Join(broke, "; ")
		return c, false
	}
	// The fastest by mean; the default instead when its runs reach the
	// fastest's.
	best := held[0]
	for _, v := range held[1:] {
		_, _, m := by[v].span(tokS)
		_, _, bm := by[best].span(tokS)
		if m > bm {
			best = v
		}
	}
	if slices.Contains(held, def) && best != def {
		_, dhi, _ := by[def].span(tokS)
		if blo, _, _ := by[best].span(tokS); dhi >= blo {
			best = def
		}
	}
	_, _, m := by[best].span(tokS)
	c.Chosen, c.Streams = best, by[best][0].Streams
	c.Why = fmt.Sprintf("%s holds the SLA at %.1f tok/s, the mean of %d runs (%d of %d values measured hold it)", best, m, len(by[best]), len(held), len(c.Measured))
	return c, true
}

// streamsFor is the most streams, among the loads measured at the SLA's
// load with every parameter at its default (Param ""), that held the SLA,
// and the tok/s there; 0 when none did or none was measured. With context
// set, only the loads of the shortest prompts at least that long count: a
// longer conversation decodes slower, so a shorter load promises nothing.
func (s PlanStats) streamsFor(sla SLA, context int) (streams int, tokS float64, why string) {
	at := 0
	for _, c := range s.Cells {
		if c.Param == "" && c.Load == sla.Load && c.PromptTokens >= context && (at == 0 || c.PromptTokens < at) {
			at = c.PromptTokens
		}
	}
	n := 0
	var broke []string
	for _, c := range s.Cells {
		if c.Param != "" || c.Load != sla.Load || (context > 0 && c.PromptTokens != at) {
			continue
		}
		n++
		if w := sla.broken(c); w != "" {
			broke = append(broke, fmt.Sprintf("%d streams: %s", c.Streams, w))
			continue
		}
		if c.Streams > streams {
			streams, tokS = c.Streams, c.TokS
		}
	}
	switch {
	case n == 0 && context > 0:
		return 0, 0, fmt.Sprintf("no %q load of %d tokens or more measured at main's settings", sla.Load, context)
	case n == 0:
		return 0, 0, fmt.Sprintf("no %q load measured at main's settings", sla.Load)
	case streams == 0:
		sort.Strings(broke)
		return 0, 0, strings.Join(broke, "; ")
	}
	return streams, tokS, ""
}
