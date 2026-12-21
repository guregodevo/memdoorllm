package serve

import (
	"bufio"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	llm "github.com/guregodevo/memdoorllm"
)

// scrape reads GET /metrics: each sample by its name and labels, as written.
func scrape(t *testing.T, url string) map[string]float64 {
	t.Helper()
	resp, err := http.Get(url + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/plain; version=0.0.4") {
		t.Fatalf("content type %q", ct)
	}
	out := map[string]float64{}
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		i := strings.LastIndexByte(line, ' ')
		v, err := strconv.ParseFloat(line[i+1:], 64)
		if i < 0 || err != nil {
			t.Fatalf("not a sample: %q", line)
		}
		out[line[:i]] = v
	}
	return out
}

// want fails unless every sample named has its value.
func want(t *testing.T, got map[string]float64, samples map[string]float64) {
	t.Helper()
	for name, v := range samples {
		if g, ok := got[name]; !ok || g != v {
			t.Errorf("%s = %v (there: %v), want %v", name, g, ok, v)
		}
	}
}

// AN ANSWERED REQUEST IS COUNTED WITH ITS TOKENS, by the usage the client
// read.
func TestMetricsCountAnAnsweredRequestAndItsTokens(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "The capital of France is Paris."})
	_, v := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"Capital of France?"}]}`)
	u := v["usage"].(map[string]any)

	m := scrape(t, srv.URL)
	want(t, m, map[string]float64{
		`memdoorllm_requests_total{finish_reason="stop"}`:   1,
		`memdoorllm_prompt_tokens_total`:                    u["prompt_tokens"].(float64),
		`memdoorllm_prefix_cache_queries_total`:             u["prompt_tokens"].(float64),
		`memdoorllm_prefix_cache_hits_total`:                u["prompt_tokens_details"].(map[string]any)["cached_tokens"].(float64),
		`memdoorllm_generation_tokens_total`:                u["completion_tokens"].(float64),
		`memdoorllm_time_to_first_token_seconds_count`:      1,
		`memdoorllm_request_seconds_count`:                  1,
		`memdoorllm_requests_waiting`:                       0,
		`memdoorllm_requests_running`:                       0,
		`memdoorllm_info{version="",model="Qwen3-8B-4bit"}`: 1,
	})
}

// pacedEngine commits three tokens: the second 40 ms after the first, the
// third at once.
type pacedEngine struct{ fakeEngine }

func (p *pacedEngine) ChatStream(msgs []llm.Message, opts llm.Options, onDelta func(string)) string {
	opts.OnToken(0, "one")
	time.Sleep(40 * time.Millisecond)
	opts.OnToken(0, "two")
	opts.OnToken(0, "three")
	return "one two three"
}

// A REPLY'S LONGEST GAP IS THE LONGEST WAIT BETWEEN TWO OF ITS TOKENS, and
// its time a token the mean after the first.
func TestMetricsMeasureAReplysLongestGap(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	s := NewWithLoader(func(dir string) (Generator, error) { return &pacedEngine{}, nil })
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	srv := ts.URL
	post(t, srv+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hi"}]}`)

	m := scrape(t, srv)
	want(t, m, map[string]float64{
		`memdoorllm_longest_token_gap_seconds_count`:             1,
		`memdoorllm_longest_token_gap_seconds_bucket{le="0.02"}`: 0,
		`memdoorllm_longest_token_gap_seconds_bucket{le="+Inf"}`: 1,
		`memdoorllm_time_per_output_token_seconds_count`:         1,
		`memdoorllm_generation_tokens_total`:                     3,
	})
	if gap := m[`memdoorllm_longest_token_gap_seconds_sum`]; gap < 0.04 {
		t.Errorf("longest gap %v s, want the 40 ms between the first two tokens", gap)
	}
	if per := m[`memdoorllm_time_per_output_token_seconds_sum`]; per < 0.02 {
		t.Errorf("time a token %v s, want half the 40 ms", per)
	}
}

// METRICS ANSWER WHILE A REQUEST HOLDS THE ENGINE, and say it is running; a
// client that leaves is counted cancelled.
func TestMetricsAnswerWhileARequestRunsAndCountItCancelled(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{generating: make(chan struct{})}
	srv := newTestServer(t, eng)
	ctx, leave := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hi"}]}`))
	go func() {
		if resp, err := http.DefaultClient.Do(req); err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	<-eng.generating
	want(t, scrape(t, srv.URL), map[string]float64{`memdoorllm_requests_running`: 1, `memdoorllm_requests_waiting`: 0})

	leave()
	deadline := time.Now().Add(5 * time.Second)
	for {
		m := scrape(t, srv.URL)
		if m[`memdoorllm_requests_total{finish_reason="cancelled"}`] == 1 {
			want(t, m, map[string]float64{`memdoorllm_requests_running`: 0, `memdoorllm_request_seconds_count`: 0})
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("the request was not counted cancelled: %v", m)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A REQUEST THE SERVER REFUSED IS COUNTED AN ERROR, with no tokens.
func TestMetricsCountARefusedRequestAsAnError(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "x"})
	post(t, srv.URL+"/v1/chat/completions", `{"model":"Not-Installed","messages":[{"role":"user","content":"hi"}]}`)
	want(t, scrape(t, srv.URL), map[string]float64{
		`memdoorllm_requests_total{finish_reason="error"}`: 1,
		`memdoorllm_requests_waiting`:                      0,
		`memdoorllm_requests_running`:                      0,
		`memdoorllm_prompt_tokens_total`:                   0,
	})
}

// BATCHED STEPS ARE COUNTED WITH THEIR ROWS: the rows over the steps is the
// mean batch.
func TestMetricsCountBatchedStepsAndTheirRows(t *testing.T) {
	eng := &fakeBatcher{slots: 4}
	_, url := newBatchServer(t, eng)
	var wg sync.WaitGroup
	for i := range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"`+question(i)+`"}]}`)
		}()
	}
	wg.Wait()

	m := scrape(t, url)
	steps, rows := m[`memdoorllm_decode_steps_total`], m[`memdoorllm_decode_step_rows_total`]
	if steps == 0 || rows <= steps || rows > 4*steps {
		t.Errorf("%v steps of %v rows, want steps of 1 to 4 rows with some above 1", steps, rows)
	}
	want(t, m, map[string]float64{
		`memdoorllm_decode_step_seconds_count`:            steps,
		`memdoorllm_requests_total{finish_reason="stop"}`: 4,
		`memdoorllm_requests_running`:                     0,
		`memdoorllm_replies_decoding`:                     0,
	})
}

// DECISIONS ARE COUNTED BY QUESTION.
func TestMetricsCountDecisionQuestions(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{})
	resp, v := post(t, srv.URL+"/v1/systemone", `{"state":"s","questions":{
		"a":{"type":"noul","instructions":"Is it?"},
		"b":{"type":"noul","instructions":"Is it not?"}}}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, v)
	}
	want(t, scrape(t, srv.URL), map[string]float64{
		`memdoorllm_decision_questions_total`: 2,
		`memdoorllm_decision_seconds_count`:   1,
	})
}

// A histogram's buckets are cumulative, and the last is every observation.
func TestAHistogramsBucketsAreCumulative(t *testing.T) {
	h := newHistogram(1, 2, 4)
	for _, v := range []float64{0.5, 1, 1.5, 3, 9} {
		h.observe(v)
	}
	if got := h.counts; got[0] != 2 || got[1] != 1 || got[2] != 1 || got[3] != 1 {
		t.Fatalf("counts %v, want [2 1 1 1]: a bound holds the values at or under it", got)
	}
	if h.n != 5 || h.sum != 15 {
		t.Fatalf("count %d sum %v, want 5 and 15", h.n, h.sum)
	}
}

// A model's name with a quote in it stays one label.
func TestALabelsValueIsEscaped(t *testing.T) {
	if got := escapeLabel("a\"b\\c\nd"); got != `a\"b\\c\nd` {
		t.Fatalf("escaped %q", got)
	}
}

// THE PAGED STORE'S USAGE IS A GAUGE, as vLLM's kv_cache_usage_perc: the
// share of its blocks in use at the latest step. An engine with no paged
// store says nothing.
func TestMetricsSayHowFullThePagedStoreIs(t *testing.T) {
	_, url := newBatchServer(t, &fakeBatcher{slots: 2, kvUsed: 3, kvTotal: 12})
	post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hello"}]}`)
	want(t, scrape(t, url), map[string]float64{
		`memdoorllm_kv_cache_usage`:  0.25,
		`memdoorllm_kv_cache_blocks`: 12,
	})

	_, url = newBatchServer(t, &fakeBatcher{slots: 2})
	post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hello"}]}`)
	if v, ok := scrape(t, url)[`memdoorllm_kv_cache_usage`]; ok {
		t.Errorf("an engine with no paged store says its usage is %v", v)
	}
}

// THE STEPS BY THEIR PATH, AND WHY THOSE NOT RECORDED WERE NOT: a step
// computed as it comes gives the same tokens many times slower and fails
// nothing (Qwen4 past its indexers' budget, 17.9 tok/s against 310.2:
// finding 434), so the server gives the counts a benchmark prints.
func TestMetricsGiveTheStepsByPathAndWhyOnesWereNotRecorded(t *testing.T) {
	eng := &fakeBatcher{slots: 2,
		paths: map[string]int64{"replay": 90, "record": 3, "plain": 7},
		why:   map[string]int64{"a row past the indexers' budget": 6, `a "quoted" reason`: 1}}
	_, url := newBatchServer(t, eng)
	post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hello"}]}`)
	want(t, scrape(t, url), map[string]float64{
		`memdoorllm_decode_steps_by_path_total{path="replay"}`:                          90,
		`memdoorllm_decode_steps_by_path_total{path="record"}`:                          3,
		`memdoorllm_decode_steps_by_path_total{path="plain"}`:                           7,
		`memdoorllm_steps_not_recorded_total{reason="a row past the indexers' budget"}`: 6,
		`memdoorllm_steps_not_recorded_total{reason="a \"quoted\" reason"}`:             1,
	})
}
