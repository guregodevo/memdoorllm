package serve

import (
	"fmt"
	llm "github.com/guregodevo/memdoorllm"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// metrics is what GET /metrics answers, in the Prometheus text format: the
// server's counts since it started. A request's figures are the ones a
// client measures from outside (the first token, a stream's longest gap),
// taken where the engine commits each token. Nothing is sampled: a counter
// is a count and a histogram holds every request.
type metrics struct {
	started time.Time

	waiting  atomic.Int64 // requests accepted whose prompt the engine has not begun
	running  atomic.Int64 // requests whose prompt is being read or whose reply decodes
	decoding atomic.Int64 // replies in the batch loop's last step

	promptTokens     atomic.Int64
	cachedTokens     atomic.Int64 // of promptTokens, those the caches held already
	generationTokens atomic.Int64
	steps            atomic.Int64 // batched decode steps
	stepRows         atomic.Int64 // rows of those steps: tokens they decoded
	questions        atomic.Int64 // decision questions answered
	kvUsed, kvTotal  atomic.Int64 // the paged key/value store's blocks at the latest step
	// stepPaths reads the engine's decode steps by how they ran and those
	// not recorded by why (llm.Engine.StepPaths); nil with no such engine.
	stepPaths atomic.Pointer[func() (paths, notRecorded map[string]int64)]
	// memory reads the engine's devices' memory and its forwards' results
	// (llm.Engine.MemoryMetrics); nil with no such engine.
	memory atomic.Pointer[func() llm.MemoryMetrics]
	// deviceBytes and devices are the engine's devices' memory together and
	// their count (llm.Engine.DeviceBytes), 0 with none.
	deviceBytes, devices atomic.Int64
	// slicesBetween reads the engine's prompt slices by what followed them
	// (llm.Engine.SlicesBetween); nil with no such engine.
	slicesBetween atomic.Pointer[func() map[string]int64]

	mu       sync.Mutex
	finished map[string]int64 // chat requests by how they ended

	firstToken *histogram // from the request to its first token
	longestGap *histogram // a reply's longest wait between two tokens
	perToken   *histogram // a reply's mean time a token after the first
	request    *histogram // from the request to the end of its reply
	step       *histogram // one batched decode step
	decision   *histogram // one decision request on the engine
}

func newMetrics() *metrics {
	return &metrics{
		started:    time.Now(),
		finished:   map[string]int64{},
		firstToken: newHistogram(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 40, 80),
		longestGap: newHistogram(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2, 5, 10),
		perToken:   newHistogram(0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1),
		request:    newHistogram(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600),
		step:       newHistogram(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.25, 0.5, 1),
		decision:   newHistogram(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
	}
}

// Finish labels of a chat request that got no finish_reason.
const (
	finishCancelled = "cancelled" // the client went, or the server stopped
	finishError     = "error"
)

// histogram is a Prometheus histogram: how many observations fell at or
// under each bound, their count and their sum.
type histogram struct {
	bounds []float64
	mu     sync.Mutex
	counts []int64 // counts[i]: observations in (bounds[i-1], bounds[i]]; the last is above every bound
	sum    float64
	n      int64
}

func newHistogram(bounds ...float64) *histogram {
	return &histogram{bounds: bounds, counts: make([]int64, len(bounds)+1)}
}

func (h *histogram) observe(v float64) {
	i := sort.SearchFloat64s(h.bounds, v)
	h.mu.Lock()
	h.counts[i]++
	h.sum += v
	h.n++
	h.mu.Unlock()
}

// chatMeter measures one chat request. The handler makes it when the
// request is accepted and ends it when the request is answered; the engine
// thread tells it the prompt's start and each token.
type chatMeter struct {
	m       *metrics
	arrived time.Time

	mu     sync.Mutex
	begun  bool
	tokens int
	first  time.Time // the first token
	last   time.Time // the latest token
	gap    time.Duration
	prompt int
	cached int // of prompt, the tokens the caches held already
	finish string
}

// arrive counts a chat request accepted.
func (m *metrics) arrive() *chatMeter {
	m.waiting.Add(1)
	return &chatMeter{m: m, arrived: time.Now()}
}

// begin says the engine has started on the request's prompt. A prompt the
// device had no room for begins again later: it is counted once.
func (c *chatMeter) begin() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.begun {
		return
	}
	c.begun = true
	c.m.waiting.Add(-1)
	c.m.running.Add(1)
}

// token is the engine committing one token of the reply, thinking included.
func (c *chatMeter) token() {
	now := time.Now()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.tokens++
	c.m.generationTokens.Add(1)
	if c.first.IsZero() {
		c.first = now
		c.m.firstToken.observe(now.Sub(c.arrived).Seconds())
	} else if d := now.Sub(c.last); d > c.gap {
		c.gap = d
	}
	c.last = now
}

// answered keeps what the reply's usage said: the request ended with finish.
func (c *chatMeter) answered(promptTokens, cachedTokens int, finish string) {
	c.mu.Lock()
	c.prompt, c.cached, c.finish = promptTokens, cachedTokens, finish
	c.mu.Unlock()
}

// end counts the request as over. cancelled is whether its context was
// done: a request with no finish_reason ended cancelled, or in an error.
func (c *chatMeter) end(cancelled bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.begun {
		c.m.running.Add(-1)
	} else {
		c.m.waiting.Add(-1)
	}
	finish := c.finish
	switch {
	case finish != "":
	case cancelled:
		finish = finishCancelled
	default:
		finish = finishError
	}
	c.m.mu.Lock()
	c.m.finished[finish]++
	c.m.mu.Unlock()
	if c.finish == "" {
		return
	}
	c.m.promptTokens.Add(int64(c.prompt))
	c.m.cachedTokens.Add(int64(c.cached))
	c.m.request.observe(time.Since(c.arrived).Seconds())
	if c.tokens > 1 {
		c.m.longestGap.observe(c.gap.Seconds())
		c.m.perToken.observe(c.last.Sub(c.first).Seconds() / float64(c.tokens-1))
	}
}

// stepped counts one batched decode step of rows replies.
func (m *metrics) stepped(rows int, d time.Duration) {
	m.steps.Add(1)
	m.stepRows.Add(int64(rows))
	m.step.observe(d.Seconds())
}

// kvBlocks keeps the paged key/value store's blocks in use and in all, read
// on the engine's thread after a step.
func (m *metrics) kvBlocks(used, total int) {
	m.kvUsed.Store(int64(used))
	m.kvTotal.Store(int64(total))
}

// decided counts one decision request of n questions answered.
func (m *metrics) decided(n int, d time.Duration) {
	m.questions.Add(int64(n))
	m.decision.observe(d.Seconds())
}

// handleMetrics answers GET /metrics. It reads counters only: it answers
// while a request holds the engine.
func (s *Server) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	m := s.metrics
	var b strings.Builder
	sample := func(name, kind, help string, v float64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s %s\n%s %s\n", name, help, name, kind, name, formatValue(v))
	}
	hist := func(name, help string, h *histogram) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
		h.mu.Lock()
		defer h.mu.Unlock()
		var cum int64
		for i, le := range h.bounds {
			cum += h.counts[i]
			fmt.Fprintf(&b, "%s_bucket{le=%q} %d\n", name, formatValue(le), cum)
		}
		fmt.Fprintf(&b, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %s\n%s_count %d\n", name, h.n, name, formatValue(h.sum), name, h.n)
	}

	fmt.Fprintf(&b, "# HELP memdoorllm_info The server's release and the model it has loaded.\n# TYPE memdoorllm_info gauge\nmemdoorllm_info{version=\"%s\",model=\"%s\"} 1\n",
		escapeLabel(s.Version), escapeLabel(s.loadedName()))
	sample("memdoorllm_start_time_seconds", "gauge", "When the server started, in Unix seconds.", float64(m.started.Unix()))
	sample("memdoorllm_requests_waiting", "gauge", "Chat requests accepted whose prompt the engine has not begun.", float64(m.waiting.Load()))
	sample("memdoorllm_requests_running", "gauge", "Chat requests whose prompt is being read or whose reply decodes.", float64(m.running.Load()))
	sample("memdoorllm_replies_decoding", "gauge", "Replies in the batch loop's latest decode step.", float64(m.decoding.Load()))

	fmt.Fprintf(&b, "# HELP memdoorllm_requests_total Chat requests ended, by finish_reason; cancelled and error for one that got none.\n# TYPE memdoorllm_requests_total counter\n")
	m.mu.Lock()
	reasons := make([]string, 0, len(m.finished))
	for r := range m.finished {
		reasons = append(reasons, r)
	}
	sort.Strings(reasons)
	for _, r := range reasons {
		fmt.Fprintf(&b, "memdoorllm_requests_total{finish_reason=\"%s\"} %d\n", escapeLabel(r), m.finished[r])
	}
	m.mu.Unlock()

	sample("memdoorllm_prompt_tokens_total", "counter", "Prompt tokens of the chat requests answered.", float64(m.promptTokens.Load()))
	// The prefix cache as vLLM counts it (vllm:prefix_cache_queries and
	// vllm:prefix_cache_hits): tokens asked of it and tokens it held.
	sample("memdoorllm_prefix_cache_queries_total", "counter", "Prompt tokens looked up in the caches: every prompt token of the requests answered.", float64(m.promptTokens.Load()))
	sample("memdoorllm_prefix_cache_hits_total", "counter", "Prompt tokens the caches held already and did not read again.", float64(m.cachedTokens.Load()))
	if total := m.kvTotal.Load(); total > 0 {
		// vLLM's vllm:kv_cache_usage_perc: 1 is every block in use.
		sample("memdoorllm_kv_cache_usage", "gauge", "Share of the paged key/value store's blocks in use at the latest decode step, parked conversations included (0 to 1).", float64(m.kvUsed.Load())/float64(total))
		sample("memdoorllm_kv_cache_blocks", "gauge", "Blocks of the paged key/value store at the latest decode step.", float64(total))
	}
	sample("memdoorllm_generation_tokens_total", "counter", "Tokens generated, thinking included, counted as each is committed.", float64(m.generationTokens.Load()))
	hist("memdoorllm_time_to_first_token_seconds", "From a chat request's arrival to its first token.", m.firstToken)
	hist("memdoorllm_longest_token_gap_seconds", "The longest wait between two tokens of one reply.", m.longestGap)
	hist("memdoorllm_time_per_output_token_seconds", "A reply's mean time a token after its first.", m.perToken)
	hist("memdoorllm_request_seconds", "From a chat request's arrival to the end of its reply.", m.request)
	sample("memdoorllm_decode_steps_total", "counter", "Batched decode steps.", float64(m.steps.Load()))
	if read := m.memory.Load(); read != nil {
		mm := (*read)()
		byLabel := func(by map[string]int64, name, label, help string) {
			if len(by) == 0 {
				return
			}
			keys := make([]string, 0, len(by))
			for k := range by {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s gauge\n", name, help, name)
			for _, k := range keys {
				fmt.Fprintf(&b, "%s{%s=\"%s\"} %d\n", name, label, escapeLabel(k), by[k])
			}
		}
		byLabel(mm.Held, "memdoorllm_device_held_bytes", "held", "Device memory the engine holds, by what for (weights repacked, leaves, caches, pools, results), and the device's memory in use.")
		if h := mm.Forwards; len(h.Bounds) > 0 {
			const name = "memdoorllm_forward_bytes"
			fmt.Fprintf(&b, "# HELP %s Every forward's batch of results by its buffer's bytes, since the model opened: its p50 and p99 (histogram_quantile), against the room a plan left.\n# TYPE %s histogram\n", name, name)
			var cum int64
			for i, le := range h.Bounds {
				cum += h.Counts[i]
				fmt.Fprintf(&b, "%s_bucket{le=\"%d\"} %d\n", name, le, cum)
			}
			cum += h.Counts[len(h.Bounds)]
			fmt.Fprintf(&b, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %d\n%s_count %d\n", name, cum, name, h.Sum, name, cum)
		}
		byLabel(mm.Peak, "memdoorllm_forward_peak_bytes", "op", "The largest batch of results one forward laid out since the model opened: the results alive together at its peak, by the op that made them, and the batch's buffer (op=\"buffer\"; past their sum, fragmentation).")
	}
	if n := m.deviceBytes.Load(); n > 0 {
		sample("memdoorllm_device_bytes", "gauge", "The memory of the devices the model is on, together, as the backend reads it: what a plan's statistics are kept by.", float64(n))
		sample("memdoorllm_devices", "gauge", "The devices the model is split over.", float64(m.devices.Load()))
	}
	labelled := func(name, help, label string, by map[string]int64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s counter\n", name, help, name)
		keys := make([]string, 0, len(by))
		for k := range by {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "%s{%s=\"%s\"} %d\n", name, label, escapeLabel(k), by[k])
		}
	}
	if read := m.slicesBetween.Load(); read != nil {
		labelled("memdoorllm_prompt_slices_total", "A prompt's slices read beside decoding replies, by what followed: stepped, or why the replies did not step (a gap in each stream as long as the slice).", "after", (*read)())
	}
	if read := m.stepPaths.Load(); read != nil {
		paths, why := (*read)()
		labelled("memdoorllm_decode_steps_by_path_total", "Batched decode steps by how they ran: replayed from a recording, recorded, or plain (computed as they came, many times slower).", "path", paths)
		labelled("memdoorllm_steps_not_recorded_total", "Steps computed as they came rather than recorded, by why.", "reason", why)
	}
	sample("memdoorllm_decode_step_rows_total", "counter", "Replies decoded by those steps, one token each.", float64(m.stepRows.Load()))
	hist("memdoorllm_decode_step_seconds", "One batched decode step, every reply's token.", m.step)
	sample("memdoorllm_decision_questions_total", "counter", "Decision questions answered (POST /v1/systemone).", float64(m.questions.Load()))
	hist("memdoorllm_decision_seconds", "One decision request on the engine, all its questions.", m.decision)

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = w.Write([]byte(b.String()))
}

// formatValue writes a sample's value the shortest way that reads back the
// same.
func formatValue(v float64) string {
	if math.IsInf(v, 1) {
		return "+Inf"
	}
	return strconv.FormatFloat(v, 'f', -1, 64)
}

// escapeLabel escapes a label's value as the text format asks.
func escapeLabel(v string) string {
	return strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`).Replace(v)
}
