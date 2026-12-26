package serve

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/guregodevo/memdoorllm"
)

// fakeEngine answers with a script and records the rendered prompt.
type fakeEngine struct {
	reply     string
	thinking  string // heard through opts.OnReasoning before the reply
	got       []llm.Message
	opts      llm.Options
	state     string
	questions []llm.Question
	decides   atomic.Int32
	// generating, when set, makes ChatStream a long generation: it sends a
	// first delta, closes generating and runs until opts.Cancel says stop.
	generating chan struct{}
	// budget, when set, is the reply budget the fake engine settles on
	// (opts.OnBudget), as a real one does once the prompt is read.
	budget int
	// reused, when set, is the prompt tokens the fake engine says its caches
	// held (opts.OnReused), as a real one does once the prompt is read.
	reused int
}

func (f *fakeEngine) ModelType() string { return "qwen3" }
func (f *fakeEngine) ChatStream(msgs []llm.Message, opts llm.Options, onDelta func(string)) string {
	f.got, f.opts = msgs, opts
	if f.generating != nil {
		if onDelta != nil {
			onDelta("Half")
		}
		close(f.generating)
		for !opts.Cancel() {
			time.Sleep(5 * time.Millisecond)
		}
		return "Half"
	}
	if f.reused > 0 && opts.OnReused != nil {
		opts.OnReused(f.reused)
	}
	if f.budget > 0 && opts.OnBudget != nil {
		opts.OnBudget(f.budget)
	}
	if opts.OnToken != nil {
		for _, w := range strings.Fields(f.reply) { // a word a token, as NumTokens counts
			opts.OnToken(0, w)
		}
	}
	if f.thinking != "" && opts.OnReasoning != nil {
		opts.OnReasoning(f.thinking)
	}
	if onDelta != nil {
		for i := 0; i < len(f.reply); i += 3 { // three bytes at a time, like tokens
			end := min(i+3, len(f.reply))
			onDelta(f.reply[i:end])
		}
	}
	return f.reply
}
func (f *fakeEngine) NumTokens(text string) int { return len(strings.Fields(text)) }

// DecideContext answers every question with a fixed distribution: the first option
// at 0.8, the rest sharing 0.2; the state and questions are kept.
func (f *fakeEngine) DecideContext(_ context.Context, state string, qs []llm.Question) ([]llm.Decision, error) {
	f.decides.Add(1)
	f.state, f.questions = state, qs
	out := make([]llm.Decision, len(qs))
	for i, q := range qs {
		probs := make([]float64, len(q.Options))
		probs[0] = 0.8
		for j := 1; j < len(probs); j++ {
			probs[j] = 0.2 / float64(len(probs)-1)
		}
		exp := 0.0
		for j, p := range probs {
			if q.Kind == llm.KindScore {
				exp += p * q.Values[j]
			}
		}
		out[i] = llm.Decision{Options: q.Options, Probs: probs, Index: 0, Confidence: 0.8, Expected: exp}
	}
	return out, nil
}
func (f *fakeEngine) Close() {}

// installFake puts one model in a scratch HuggingFace cache so the server
// has something to list and load.
func installFake(t *testing.T, name string, window int) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".cache/huggingface/hub/models--mlx-community--"+name, "snapshots", "abc")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := `{"model_type":"qwen3","max_position_embeddings":` + itoa(window) + `}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func itoa(n int) string { b, _ := json.Marshal(n); return string(b) }

func newTestServer(t *testing.T, eng *fakeEngine) *httptest.Server {
	t.Helper()
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = t.Logf
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv
}

func post(t *testing.T, url, body string) (*http.Response, map[string]any) {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	var v map[string]any
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		_ = json.NewDecoder(resp.Body).Decode(&v)
	}
	return resp, v
}

// memdoorllm pull and serve's --model take a model with or without its
// mlx-community/ prefix; the server's lookup took only the bare name, and
// ended a start with "is not installed" on a model it had (2026-12-26).
func TestAModelIsFoundByEitherOfItsNames(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 4096)
	s := NewWithLoader(func(dir string) (Generator, error) { return &fakeEngine{}, nil })
	s.logf = t.Logf
	for _, c := range []struct {
		name  string
		found bool
	}{{"Qwen3-8B-4bit", true}, {"mlx-community/Qwen3-8B-4bit", true}, {"other/Qwen3-8B-4bit", false}, {"mlx-community/None-1B", false}} {
		var err error
		s.onEngine(func() { err = s.ensure(c.name) })
		if (err == nil) != c.found || installed(c.name) != c.found {
			t.Errorf("%s: %v, installed %v; want found %v", c.name, err, installed(c.name), c.found)
		}
		if s.name != "Qwen3-8B-4bit" {
			t.Errorf("%s: %q is loaded", c.name, s.name)
		}
	}
}

func TestModelsListTheInstalledOnesWithTheirWindow(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	// A snapshot without weights (a download that stopped) is not served.
	home, _ := os.UserHomeDir()
	partial := filepath.Join(home, ".cache/huggingface/hub/models--mlx-community--Half-7B/snapshots/abc")
	_ = os.MkdirAll(partial, 0o755)
	_ = os.WriteFile(filepath.Join(partial, "config.json"), []byte(`{"max_position_embeddings":1}`), 0o644)
	srv := newTestServer(t, &fakeEngine{})
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var v struct {
		Data []modelCard `json:"data"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&v)
	if len(v.Data) != 1 || v.Data[0].ID != "Qwen3-8B-4bit" || v.Data[0].ContextLength != 40960 || v.Data[0].OwnedBy != "memdoorllm" {
		t.Fatalf("models: %+v", v.Data)
	}
}

func TestAPlainAnswerStreamedAndNot(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{reply: "The capital of France is Paris."}
	srv := newTestServer(t, eng)

	resp, v := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Capital of France?"}],"temperature":0}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, v)
	}
	choice := v["choices"].([]any)[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	if msg["content"] != "The capital of France is Paris." || choice["finish_reason"] != "stop" || msg["tool_calls"] != nil {
		t.Fatalf("answer: %v", choice)
	}
	if u := v["usage"].(map[string]any); u["completion_tokens"].(float64) != 6 {
		t.Fatalf("usage: %v", u)
	}
	if len(eng.got) != 2 || eng.got[0].Role != "system" || eng.got[0].Content != "Be brief." || eng.got[1].Content != "Capital of France?" || eng.opts.Temp != 0 || eng.opts.ToolCallGrammar {
		t.Fatalf("the prompt the engine saw: %+v %+v", eng.got, eng.opts)
	}

	resp, _ = post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Capital of France?"}]}`)
	text, finish, sawUsage, sawDone := readStream(t, resp)
	if text != "The capital of France is Paris." || finish != "stop" || !sawUsage || !sawDone {
		t.Fatalf("stream: %q %q usage=%v done=%v", text, finish, sawUsage, sawDone)
	}
}

// A reply the token budget cut ends "length", streamed or not: a client
// reads "stop" as a finished answer and drops it when it is empty, as a cut
// tool call is (live 2026-11-23: memdoor sent the same prompt again).
func TestAReplyTheBudgetCutEndsLength(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	tools := `"tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object"}}}]`
	cases := []struct{ name, reply, maxTokens, finish string }{
		{"prose cut", "one two three four", `"max_tokens":4`, "length"},
		{"prose ended", "one two three", `"max_tokens":4`, "stop"},
		{"tool call cut", `<tool_call> {"name": "write_file", "arguments": {"path":`, `"max_completion_tokens":5`, "length"},
		{"tool call closed", `<tool_call> {"name": "write_file", "arguments": {}} </tool_call>`, `"max_tokens":7`, "tool_calls"},
	}
	for _, c := range cases {
		srv := newTestServer(t, &fakeEngine{reply: c.reply})
		body := `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}],` + tools + `,` + c.maxTokens
		_, v := post(t, srv.URL+"/v1/chat/completions", body+`}`)
		if got := v["choices"].([]any)[0].(map[string]any)["finish_reason"]; got != c.finish {
			t.Errorf("%s: finish %v, want %s", c.name, got, c.finish)
		}
		resp, _ := post(t, srv.URL+"/v1/chat/completions", body+`,"stream":true}`)
		if _, finish, _, _ := readStream(t, resp); finish != c.finish {
			t.Errorf("%s streamed: finish %q, want %s", c.name, finish, c.finish)
		}
	}
}

// The thinking a reply carried apart counts in usage with the reply, and is
// handed back as reasoning_content, not in the content.
func TestUsageCountsTheThinking(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "The answer.", thinking: "Let me see."})
	body := `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}]`
	_, v := post(t, srv.URL+"/v1/chat/completions", body+`}`)
	msg := v["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if msg["content"] != "The answer." || msg["reasoning_content"] != "Let me see." {
		t.Fatalf("message: %v", msg)
	}
	if u := v["usage"].(map[string]any); u["completion_tokens"].(float64) != 5 {
		t.Fatalf("usage: %v", u)
	}
	resp, _ := post(t, srv.URL+"/v1/chat/completions", body+`,"stream":true,"stream_options":{"include_usage":true}}`)
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(raw), `"reasoning_content":"Let me see."`) || !strings.Contains(string(raw), `"completion_tokens":5`) {
		t.Fatalf("stream: %s", raw)
	}
}

func TestAStreamNeverSplitsACharacter(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	reply := "apple — a fruit; café, naïve, 日本 — done"
	srv := newTestServer(t, &fakeEngine{reply: reply})
	resp, _ := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","stream":true,"messages":[{"role":"user","content":"Words?"}]}`)
	if text, _, _, _ := readStream(t, resp); text != reply {
		t.Fatalf("stream: %q, want %q", text, reply)
	}
}

// A reply's text reaches the client as it comes: only an end that may be
// the beginning of <tool_call> waits. The last 10 characters used to wait
// whatever they were, so a first token came with the third or fourth.
func TestAStreamSendsTextAsItComes(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	for _, reply := range []string{"The fox ran home.", "if a < b then <tool is no call, nor <tool_cal", "x <", "1 <t"} {
		srv := newTestServer(t, &fakeEngine{reply: reply})
		resp, _ := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","stream":true,"messages":[{"role":"user","content":"go"}]}`)
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		var chunks []string
		for _, line := range strings.Split(string(raw), "\n") {
			var c struct {
				Choices []struct {
					Delta struct {
						Content string `json:"content"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &c) == nil && len(c.Choices) > 0 && c.Choices[0].Delta.Content != "" {
				chunks = append(chunks, c.Choices[0].Delta.Content)
			}
		}
		if got := strings.Join(chunks, ""); got != reply {
			t.Errorf("stream %q, want %q", got, reply)
		}
		// The engine's first three bytes at once, but a '<' at their end.
		first := strings.TrimSuffix(reply[:3], "<")
		if len(chunks) == 0 || chunks[0] != first {
			t.Errorf("%q: the chunks are %q, want %q first", reply, chunks, first)
		}
	}
}

func TestTagBegun(t *testing.T) {
	for text, want := range map[string]int{"": 0, "The": 0, "a <": 1, "a <tool": 5, "<tool_call": 10, "<tool_call>": 0, "a < b": 0, "<<t": 2, "tool_call": 0} {
		if got := tagBegun(text, openTag); got != want {
			t.Errorf("tagBegun(%q) = %d, want %d", text, got, want)
		}
	}
}

func TestAToolCallRoundTrip(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{reply: "Let me look.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"main.go\"}}\n</tool_call>"}
	srv := newTestServer(t, eng)
	body := `{"model":"Qwen3-8B-4bit","tools":[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],"messages":[{"role":"user","content":"What is in main.go?"}]}`

	resp, v := post(t, srv.URL+"/v1/chat/completions", body)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, v)
	}
	choice := v["choices"].([]any)[0].(map[string]any)
	msg := choice["message"].(map[string]any)
	calls := msg["tool_calls"].([]any)
	fn := calls[0].(map[string]any)["function"].(map[string]any)
	if choice["finish_reason"] != "tool_calls" || len(calls) != 1 || fn["name"] != "read_file" || fn["arguments"] != `{"path": "main.go"}` || msg["content"] != "Let me look." {
		t.Fatalf("tool call: %v", choice)
	}
	sys := eng.got[0].Content
	if eng.got[0].Role != "system" || !strings.Contains(sys, "<tools>") || !strings.Contains(sys, `"name":"read_file"`) || !strings.Contains(sys, "<tool_call></tool_call>") || !eng.opts.ToolCallGrammar || eng.opts.ForceToolCall {
		t.Fatalf("the tools are rendered into the system prompt and the grammar is on: %q %+v", sys, eng.opts)
	}

	// The next turn replays the call and its result in the model's own form.
	eng.reply = "main.go starts the server."
	followUp := `{"model":"Qwen3-8B-4bit","stream":true,"tool_choice":"required","tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"What is in main.go?"},{"role":"assistant","content":"Let me look.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"main.go\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"package main\nfunc main() { serve() }"}]}`
	resp, _ = post(t, srv.URL+"/v1/chat/completions", followUp)
	text, finish, _, _ := readStream(t, resp)
	if text != "main.go starts the server." || finish != "stop" {
		t.Fatalf("follow-up: %q %q", text, finish)
	}
	if len(eng.got) != 4 || eng.got[2].Role != "assistant" || !strings.Contains(eng.got[2].Content, "<tool_call>\n{\"arguments\":{\"path\":\"main.go\"},\"name\":\"read_file\"}\n</tool_call>") || eng.got[3].Role != "user" || !strings.HasPrefix(eng.got[3].Content, "<tool_response>\npackage main") || !eng.opts.ForceToolCall {
		t.Fatalf("the transcript replayed in the Hermes form: %+v %+v", eng.got, eng.opts)
	}

	// Streamed, a tool call never leaks its tag as text.
	eng.reply = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.go\"}}\n</tool_call>"
	resp, _ = post(t, srv.URL+"/v1/chat/completions", strings.Replace(body, `"model"`, `"stream":true,"model"`, 1))
	text, finish, _, _ = readStream(t, resp)
	if text != "" || finish != "tool_calls" {
		t.Fatalf("streamed tool call: text=%q finish=%q", text, finish)
	}
}

func TestAnUnknownModelIsRefusedInWords(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "x"})
	resp, v := post(t, srv.URL+"/v1/chat/completions", `{"model":"nope","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 404 || !strings.Contains(v["error"].(map[string]any)["message"].(string), "not installed") {
		t.Fatalf("%d %v", resp.StatusCode, v)
	}
}

// readStream collects the text deltas, the finish reason, and whether a
// usage chunk and [DONE] came.
func readStream(t *testing.T, resp *http.Response) (text, finish string, sawUsage, sawDone bool) {
	t.Helper()
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var c struct {
			Choices []struct {
				Delta struct {
					Content   string     `json:"content"`
					ToolCalls []toolCall `json:"tool_calls"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Usage *usage `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &c); err != nil {
			t.Fatalf("bad chunk %q: %v", payload, err)
		}
		if c.Usage != nil {
			sawUsage = true
		}
		for _, ch := range c.Choices {
			text += ch.Delta.Content
			if ch.FinishReason != nil {
				finish = *ch.FinishReason
			}
		}
	}
	return
}

// The System One wire on the engine's Decide: a noul, a choice and a score
// about one state, answered with probabilities; the client's own model
// name is accepted and the loaded model answers.
func TestDecisionsAnswerTheSystemOneWire(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{}
	srv := newTestServer(t, eng)
	body := `{"model":"jev-latest","state":"func add(a, b int) int { return a + b }","questions":{
		"relevant":{"type":"noul","instructions":"Is this hit relevant to the task?","criteria":{"true":"it is about the add function","false":"it is about something else"}},
		"kind":{"type":"choice","instructions":"What kind of code is this?","criteria":{"test":"a test","impl":"an implementation","doc":"documentation"}},
		"quality":{"type":"score","instructions":"How clear is it?","criteria":["unclear","fine","clear"]}}}`
	resp, v := post(t, srv.URL+"/v1/systemone", body)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, v)
	}
	if v["model"] != "Qwen3-8B-4bit" || eng.state != "func add(a, b int) int { return a + b }" || len(eng.questions) != 3 {
		t.Fatalf("answered by the loaded model on the state: %v %+v", v, eng.questions)
	}
	answers := v["answers"].(map[string]any)
	rel := answers["relevant"].(map[string]any)
	if rel["type"] != "noul" || rel["noul"].(float64) != 0.8 || rel["confidence"].(float64) != 0.8 {
		t.Fatalf("noul: %v", rel)
	}
	kind := answers["kind"].(map[string]any)
	if kind["choice"] != "doc" || kind["probabilities"].(map[string]any)["doc"].(float64) != 0.8 || len(kind["probabilities"].(map[string]any)) != 3 {
		t.Fatalf("choice (labels in a fixed order, the first favoured by the fake): %v", kind)
	}
	q := answers["quality"].(map[string]any)
	if sc := q["score"].(float64); sc < 0.299 || sc > 0.301 || q["probabilities"].(map[string]any)["0"].(float64) != 0.8 {
		t.Fatalf("score: a zero-based expected level and a probability per level: %v", q)
	}
	// The questions the engine saw carry the criteria in their text.
	for _, eq := range eng.questions {
		switch eq.Kind {
		case llm.KindYesNo:
			if !strings.Contains(eq.Text, "Yes means: it is about the add function") {
				t.Fatalf("noul criteria: %q", eq.Text)
			}
		case llm.KindChoice:
			if !strings.Contains(eq.Text, "impl: an implementation") || strings.Join(eq.Options, ",") != "doc,impl,test" {
				t.Fatalf("choice: %q %v", eq.Text, eq.Options)
			}
		case llm.KindScore:
			if strings.Join(eq.Options, ",") != "unclear,fine,clear" || eq.Values[2] != 2 {
				t.Fatalf("score levels: %v %v", eq.Options, eq.Values)
			}
		}
	}
	resp, v = post(t, srv.URL+"/v1/systemone", `{"state":"x","questions":{"q":{"type":"choice","instructions":"?","criteria":{"only":"one"}}}}`)
	if resp.StatusCode != 422 || !strings.Contains(v["error"].(map[string]any)["message"].(string), "options") {
		t.Fatalf("a one-option choice is refused in words: %d %v", resp.StatusCode, v)
	}
}

// The loaded model is listed first, so a client taking the first entry (a
// probe, a default) gets the one answering now instead of forcing a swap.
func TestTheLoadedModelIsListedFirst(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	home, _ := os.UserHomeDir()
	for _, n := range []string{"A-first-1B", "Z-last-1B"} {
		d := filepath.Join(home, ".cache/huggingface/hub/models--mlx-community--"+n+"/snapshots/abc")
		_ = os.MkdirAll(d, 0o755)
		_ = os.WriteFile(filepath.Join(d, "config.json"), []byte(`{}`), 0o644)
		_ = os.WriteFile(filepath.Join(d, "model.safetensors"), []byte("x"), 0o644)
	}
	srv := newTestServer(t, &fakeEngine{reply: "ok"})
	post(t, srv.URL+"/v1/chat/completions", `{"model":"Z-last-1B","messages":[{"role":"user","content":"hi"}]}`)
	resp, _ := http.Get(srv.URL + "/v1/models")
	var v struct {
		Data []modelCard `json:"data"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&v)
	if len(v.Data) != 3 || v.Data[0].ID != "Z-last-1B" {
		t.Fatalf("loaded first: %+v", v.Data)
	}
}

// busyServer is a test server whose engine thread is held until release is
// called: a long request in flight.
// answered receives once each time a handler returns.
func busyServer(t *testing.T, eng *fakeEngine) (url string, release func(), answered <-chan struct{}) {
	t.Helper()
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = t.Logf
	done := make(chan struct{}, 16)
	h := s.Handler()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() { done <- struct{}{} }()
		h.ServeHTTP(w, r)
	}))
	t.Cleanup(srv.Close)
	held, free := make(chan struct{}), make(chan struct{})
	go s.onEngine(func() { close(held); <-free })
	<-held
	var once atomic.Bool
	release = func() {
		if once.CompareAndSwap(false, true) {
			close(free)
		}
	}
	t.Cleanup(release)
	return srv.URL, release, done
}

const oneDecision = `{"state":"x","questions":{"q":{"type":"noul","instructions":"Is it?"}}}`

// memdoorllm#19: a client that leaves while its request waits for the engine
// costs no prefill. The request leaves the queue; the next one is answered.
func TestADecisionWhoseClientLeftWhileQueuedIsNeverComputed(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{}
	url, release, answered := busyServer(t, eng)

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/systemone", strings.NewReader(oneDecision))
	if resp, err := http.DefaultClient.Do(req); err == nil {
		resp.Body.Close()
		t.Fatal("the request answered while the engine was held")
	}
	select {
	case <-answered: // the server saw the connection close and left the queue
	case <-time.After(5 * time.Second):
		t.Fatal("the abandoned request stayed in the queue")
	}
	release()

	resp, v := post(t, url+"/v1/systemone", oneDecision)
	if resp.StatusCode != 200 {
		t.Fatalf("the next request: %d %v", resp.StatusCode, v)
	}
	if n := eng.decides.Load(); n != 1 {
		t.Fatalf("decisions computed: %d, want 1 (the abandoned one never runs)", n)
	}
}

// memdoorllm#19: GET /v1/models answers while a long request holds the engine.
func TestModelsAnswerWhileTheEngineIsBusy(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	url, _, _ := busyServer(t, &fakeEngine{})
	c := &http.Client{Timeout: 2 * time.Second}
	resp, err := c.Get(url + "/v1/models")
	if err != nil {
		t.Fatalf("/v1/models waited behind the engine: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
}

// A request the stopping server cancels while it waits for the engine is
// answered 503 in words, not an empty 200.
func TestARequestCancelledByShutdownIsAnswered503(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{}
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = t.Logf
	base, cancel := context.WithCancel(context.Background())
	srv := httptest.NewUnstartedServer(s.Handler())
	srv.Config.BaseContext = func(net.Listener) context.Context { return base }
	srv.Start()
	t.Cleanup(srv.Close)
	held, free := make(chan struct{}), make(chan struct{})
	go s.onEngine(func() { close(held); <-free })
	<-held
	defer close(free)

	go func() { time.Sleep(100 * time.Millisecond); cancel() }()
	resp, v := post(t, srv.URL+"/v1/systemone", oneDecision)
	if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(fmt.Sprint(v), "memdoorllm is stopping") {
		t.Fatalf("%d %v", resp.StatusCode, v)
	}
	if eng.decides.Load() != 0 {
		t.Fatal("computed after it was cancelled")
	}
}

// stoppingServer is a test server whose request contexts stop is cancels,
// as the stopping memdoorllm does.
func stoppingServer(t *testing.T, eng *fakeEngine) (url string, stop func()) {
	t.Helper()
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = t.Logf
	base, cancel := context.WithCancel(context.Background())
	srv := httptest.NewUnstartedServer(s.Handler())
	srv.Config.BaseContext = func(net.Listener) context.Context { return base }
	srv.Start()
	t.Cleanup(srv.Close)
	t.Cleanup(cancel)
	return srv.URL, cancel
}

// A generation the stopping server cuts short is answered 503, not 200 with
// the half it had and finish_reason "stop".
func TestAChatCutShortByShutdownIsAnswered503(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{generating: make(chan struct{})}
	url, stop := stoppingServer(t, eng)
	go func() { <-eng.generating; stop() }()
	resp, v := post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(fmt.Sprint(v), "memdoorllm is stopping") {
		t.Fatalf("%d %v", resp.StatusCode, v)
	}
}

// Streamed, it ends with an error event: no finish chunk and no [DONE], so a
// client cannot take the half for the whole answer.
func TestAStreamCutShortByShutdownEndsWithAnError(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	eng := &fakeEngine{generating: make(chan struct{})}
	url, stop := stoppingServer(t, eng)
	go func() { <-eng.generating; stop() }()
	resp, _ := post(t, url+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	defer resp.Body.Close()
	var events []string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
			events = append(events, d)
		}
	}
	if len(events) == 0 {
		t.Fatal("no events")
	}
	last := events[len(events)-1]
	if !strings.Contains(last, `"error"`) || !strings.Contains(last, "memdoorllm is stopping") {
		t.Fatalf("last event: %s", last)
	}
	for _, e := range events {
		if e == "[DONE]" || strings.Contains(e, `"finish_reason":"stop"`) {
			t.Fatalf("a cut-short stream said it finished: %v", events)
		}
	}
}

// GET /health names the build's version when it has one.
func TestHealthSaysTheVersion(t *testing.T) {
	for _, v := range []string{"v0.1.20", ""} {
		s := NewWithLoader(func(dir string) (Generator, error) { return &fakeEngine{}, nil })
		s.Version = v
		srv := httptest.NewServer(s.Handler())
		resp, err := http.Get(srv.URL + "/health")
		if err != nil {
			t.Fatal(err)
		}
		var h map[string]string
		_ = json.NewDecoder(resp.Body).Decode(&h)
		resp.Body.Close()
		srv.Close()
		if h["status"] != "ok" || h["version"] != v {
			t.Fatalf("version %q: %v", v, h)
		}
		if _, has := h["version"]; v == "" && has {
			t.Fatalf("no version, no field: %v", h)
		}
	}
}

// A streamed request waiting for the engine behind another one is answered
// at once with its headers, then keep-alive comments: a client's watchdog
// does not take the queue for a dead server (Memdoor waits 10 minutes for a
// keyless runtime's headers; pr-triage's second call on a CPU's 8B waited
// longer, 2026-11-12). The answer follows once the engine is free.
func TestAStreamedRequestHearsKeepAlivesWhileQueued(t *testing.T) {
	saved := keepaliveEvery
	keepaliveEvery = 50 * time.Millisecond
	t.Cleanup(func() { keepaliveEvery = saved })
	installFake(t, "Qwen3-8B-4bit", 40960)
	url, release, _ := busyServer(t, &fakeEngine{reply: "hello"})

	c := &http.Client{Timeout: 5 * time.Second}
	resp, err := c.Post(url+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("no headers while queued: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("%d %s", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	r := bufio.NewReader(resp.Body)
	line, err := r.ReadString('\n')
	if err != nil || line != ": keepalive\n" {
		t.Fatalf("while queued: %q %v", line, err)
	}
	release()
	rest, _ := io.ReadAll(r)
	if !strings.Contains(string(rest), `"content":"hel`) || !strings.HasSuffix(strings.TrimSpace(string(rest)), "data: [DONE]") {
		t.Fatalf("the answer after the queue: %q", rest)
	}
}

// A streamed request for a model not installed is told so in an error event:
// its headers left before the engine was reached.
func TestAStreamedRequestForAnUnknownModelGetsAnErrorEvent(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "x"})
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"nope","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), `data: {"error":`) || !strings.Contains(string(b), "not installed") || strings.Contains(string(b), "[DONE]") {
		t.Fatalf("%q", b)
	}
}

func TestTheContextLengthOfAMultimodalCheckpointIsItsTextConfigs(t *testing.T) {
	for _, c := range []struct {
		config string
		want   int
	}{
		{`{"max_position_embeddings": 32768}`, 32768},
		{`{"model_type": "qwen3_5", "text_config": {"max_position_embeddings": 262144}}`, 262144},
		{`{"max_position_embeddings": 40960, "text_config": {"max_position_embeddings": 262144}}`, 40960},
		{`{"model_type": "qwen3_5"}`, 0},
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(c.config), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := contextLength(dir); got != c.want {
			t.Errorf("%s: context length %d, want %d", c.config, got, c.want)
		}
	}
}

// pausedEngine pauses its reply in the middle: it calls opts.OnPaused as an
// engine does between the steps of the others.
type pausedEngine struct{ *fakeEngine }

func (p pausedEngine) ChatStream(msgs []llm.Message, opts llm.Options, onDelta func(string)) string {
	onDelta("Half")
	for range 20 {
		opts.OnPaused()
		time.Sleep(10 * time.Millisecond)
	}
	onDelta(" and half")
	return "Half and half"
}

// A streamed reply paused for room sends an empty delta every
// keepaliveEvery, an event and not a comment: Memdoor takes 5 minutes of
// comments alone for a dead stream. The text is whole and has no more in it.
func TestAPausedReplyIsHeardFrom(t *testing.T) {
	saved := keepaliveEvery
	keepaliveEvery = 50 * time.Millisecond
	t.Cleanup(func() { keepaliveEvery = saved })
	installFake(t, "Qwen3-8B-4bit", 40960)
	s := NewWithLoader(func(dir string) (Generator, error) { return pausedEngine{&fakeEngine{}}, nil })
	s.logf = t.Logf
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	empty, text := 0, ""
	for _, l := range strings.Split(string(b), "\n") {
		var d struct {
			Choices []struct {
				Delta struct {
					Role    string
					Content *string
				}
			}
		}
		if !strings.HasPrefix(l, "data: {") || json.Unmarshal([]byte(l[6:]), &d) != nil || len(d.Choices) == 0 {
			continue
		}
		if c := d.Choices[0].Delta; c.Content != nil && c.Role == "" {
			text += *c.Content
			if *c.Content == "" {
				empty++
			}
		}
	}
	if empty < 2 || empty > 6 || text != "Half and half" {
		t.Fatalf("%d empty deltas in 200 ms, one every 50; the text %q: %s", empty, text, b)
	}
}
