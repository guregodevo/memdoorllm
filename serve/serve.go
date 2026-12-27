// Package serve is memdoorllm as a server: the OpenAI-compatible endpoints a
// client such as Memdoor, or any OpenAI SDK, speaks to llama.cpp, Ollama or
// vLLM — GET /v1/models and POST /v1/chat/completions, streamed or not,
// with tools. One model is loaded at a time; a request naming another
// installed model swaps it. Generation is serialized: the engine is one GPU.
//
// Tools travel the Hermes way, the format the engine's grammar enforces:
// the schemas are rendered into the system prompt, the model answers
// <tool_call>{"name":…,"arguments":{…}}</tool_call>, and the server hands
// them back as OpenAI tool_calls. A prior tool call and its result are
// replayed in the same form, so the transcript teaches the model its own
// protocol. A model whose chat template writes calls in XML (the Qwen3.5
// family) gets them in that form instead, with no grammar (xmltools.go).
package serve

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"io"
	"log"
	"net/http"
	"os"
	"regexp"
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	llm "github.com/guregodevo/memdoorllm"
	"github.com/guregodevo/memdoorllm/hostfit"
)

// Generator is what the server needs from a loaded model: the engine, or a
// fake in tests. llm.Engine satisfies it.
type Generator interface {
	ModelType() string
	ChatStream(msgs []llm.Message, opts llm.Options, onDelta func(string)) string
	DecideContext(ctx context.Context, state string, qs []llm.Question) ([]llm.Decision, error)
	NumTokens(text string) int
	Close()
}

// Loader opens an installed model's snapshot directory. The default wraps
// llm.Open; tests inject a fake.
type Loader func(modelDir string) (Generator, error)

// traceTokens (MEMDOORLLM_TRACE_TOKENS=1) logs every generated token id and its
// text: what a reply that decodes to nothing was made of.
var traceTokens = envvar.Getenv("MEMDOORLLM_TRACE_TOKENS") == "1"

// Server serves one engine at a time behind the OpenAI endpoints.
type Server struct {
	// Version is the build's release tag, answered by GET /health ("" says
	// nothing).
	Version string
	// Edit serves the weight-edit endpoints (weights.go): GET and POST
	// /v1/weights. Off unless memdoorllm serve --edit.
	Edit bool
	// Grants, when set, has model calls answered only to a grant signed by
	// the endpoint in front of this server (grant.go). nil: no check.
	Grants *Grants
	// Usage, when set with Grants, is told the tokens of each granted call
	// that was answered, and posts them to the endpoint (usage.go).
	Usage *Reporter

	load    Loader
	work    chan func() // every call into the engine, one at a time, on one OS thread
	current Generator
	name    string // the installed model's name the engine was opened from
	// xmlTools is whether the loaded model is asked for tools in its own
	// XML form instead of the Hermes JSON one (xmltools.go).
	xmlTools bool
	// nativeTools is whether the loaded model's template writes the tools,
	// the calls and their results itself (nativetools.go); its calls come
	// back in the XML form, so xmlTools is set as well.
	nativeTools bool
	// sampling is what a request that names no temperature, top_p, top_k or
	// repetition penalty is sampled with: the loaded model's own (sampling.go).
	sampling sampling
	logf     func(string, ...any)

	// loaded is name for the handlers off the engine thread: GET /v1/models
	// answers while a long request holds the engine (memdoorllm#19).
	loadedMu sync.Mutex
	loaded   string

	// batch is the batch loop's queue (batch.go).
	batch queue

	// metrics is what GET /metrics answers (metrics.go).
	metrics *metrics
}

// New makes a server with the default loader. Name preloads that installed
// model (""), the first request's model is loaded otherwise.
func New(preload string) (*Server, error) {
	s := NewWithLoader(func(dir string) (Generator, error) { return llm.OpenPlanned(dir, os.Stderr) })
	if preload != "" {
		var err error
		s.onEngine(func() { err = s.ensure(preload) })
		if err != nil {
			return nil, err
		}
	}
	return s, nil
}

// NewWithLoader is New with the loader injected.
func NewWithLoader(load Loader) *Server {
	s := &Server{load: load, logf: log.Printf, work: make(chan func()), metrics: newMetrics()}
	go s.engineThread()
	return s
}

// engineThread runs every call into the engine, loading included, on one
// OS thread. MLX keeps its default streams and command encoders per thread
// (0.32 on): an array made on one thread and evaluated on another fails with
// "There is no Stream(gpu, N) in current thread", and Go moves goroutines
// between threads. One thread is also the one generation at a time the
// server always had.
func (s *Server) engineThread() {
	runtime.LockOSThread()
	for f := range s.work {
		f()
	}
}

// onEngine runs f on the engine thread and returns when it has.
func (s *Server) onEngine(f func()) { _ = s.onEngineCtx(context.Background(), f) }

// onEngineCtx is onEngine for a request: while f waits for the engine
// thread, a done ctx (the client gone, the server stopping) takes it out of
// the queue with ctx.Err(), and f never runs (memdoorllm#19). Once f runs, it
// runs to its end; f reads ctx to stop early.
//
// A panic in f (out of device memory) drops what the engine's sessions
// hold and is raised again on the caller's goroutine: net/http ends that
// request, and the engine thread serves the next.
func (s *Server) onEngineCtx(ctx context.Context, f func()) error {
	done := make(chan struct{})
	var failed any
	job := func() {
		defer close(done)
		defer func() {
			if r := recover(); r != nil {
				// The stack is the engine thread's, where the panic began:
				// raised again below, it shows only the request's goroutine
				// (a nil dereference in a decision call left nothing else to
				// read, 2026-11-27).
				s.logf("engine panic: %v\n%s", r, debug.Stack())
				failed = r
				s.resetEngine(s.current)
			}
		}()
		f()
	}
	select {
	case s.work <- job:
	case <-ctx.Done():
		return ctx.Err()
	}
	<-done
	if failed != nil {
		panic(failed)
	}
	return nil
}

func (s *Server) setLoaded(name string) {
	s.loadedMu.Lock()
	s.loaded = name
	s.loadedMu.Unlock()
}

func (s *Server) loadedName() string {
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	return s.loaded
}

// Handler routes the endpoints.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		health := map[string]string{"status": "ok"}
		if s.Version != "" {
			health["version"] = s.Version
		}
		writeJSON(w, http.StatusOK, health)
	})
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	mux.HandleFunc("POST /v1/systemone", s.needsGrant(s.handleDecide))
	if s.Edit && s.Grants == nil { // the weight routes are for this machine's owner, never a granted client
		s.weightRoutes(mux)
	}
	return mux
}

// Close releases the loaded engine.
func (s *Server) Close() {
	s.onEngine(func() {
		if s.current != nil {
			s.current.Close()
			s.current, s.name, s.xmlTools, s.nativeTools = nil, "", false, false
			s.setLoaded("")
		}
	})
}

// ---- models ----

type modelCard struct {
	ID            string `json:"id"`
	Object        string `json:"object"`
	Created       int64  `json:"created"`
	OwnedBy       string `json:"owned_by"`
	ContextLength int    `json:"context_length,omitempty"`
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	installed, err := installedModels()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	cards := make([]modelCard, 0, len(installed))
	for _, m := range installed {
		cards = append(cards, modelCard{ID: m.Name, Object: "model", Created: time.Now().Unix(), OwnedBy: "memdoorllm", ContextLength: contextLength(m.Path)})
	}
	// The loaded model first: a client that takes the first listed (a probe,
	// a default) gets the one that answers now, not a swap to another.
	loaded := s.loadedName()
	for i, c := range cards {
		if c.ID == loaded && i > 0 {
			cards = append([]modelCard{c}, append(cards[:i:i], cards[i+1:]...)...)
			break
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": cards})
}

// installedModels is the cache's chat models whose weights are there
// (hostfit leaves out a snapshot a download stopped short of).
func installedModels() ([]hostfit.InstalledModel, error) { return hostfit.ListInstalled() }

// contextLength is the model's own window, from its config.json; 0 when the
// file does not say. A multimodal checkpoint (Qwen3.5, Qwen3.8) keeps it in
// text_config: read only at the top, the 27B listed no window and a client
// guessed 128k for a 262,144-token model.
func contextLength(dir string) int { return llm.ContextLength(dir) }

// ensure loads name (an installed model's name, or "" for whatever is
// loaded, else the first installed), swapping the engine when it differs.
// Called with s.mu held.
func (s *Server) ensure(name string) error {
	name = modelName(name)
	if name == "" || name == s.name {
		if s.current != nil {
			return nil
		}
	}
	installed, err := installedModels()
	if err != nil {
		return err
	}
	if len(installed) == 0 {
		return fmt.Errorf("no model installed: memdoorllm serves the mlx-community models in %s", hostfit.CacheDir())
	}
	pick := installed[0]
	if name != "" {
		found := false
		for _, m := range installed {
			if m.Name == name {
				pick, found = m, true
				break
			}
		}
		if !found {
			return fmt.Errorf("model %q is not installed; GET /v1/models lists the ones that are", name)
		}
	}
	if s.current != nil && s.name == pick.Name {
		return nil
	}
	if s.batch.decoding > 0 {
		// Loading closes the engine the batch loop decodes on.
		return fmt.Errorf("model %q is decoding %d replies; ask for it, or wait", s.name, s.batch.decoding)
	}
	eng, err := s.load(pick.Path)
	if err != nil {
		return fmt.Errorf("load %s: %w", pick.Name, err)
	}
	if s.current != nil {
		s.current.Close()
	}
	s.current, s.name = eng, pick.Name
	s.nativeTools = usesNativeTools(pick.Path)
	s.xmlTools = s.nativeTools || usesXMLTools(pick.Path)
	s.sampling = modelSampling(pick.Path)
	llm.DrawCandidates(s.sampling.topK, s.sampling.repeatPenalty)
	s.setLoaded(pick.Name)
	s.logf("loaded %s (%s)", pick.Name, eng.ModelType())
	return nil
}

// ---- chat completions ----

type chatRequest struct {
	Model               string          `json:"model"`
	Messages            []chatMessage   `json:"messages"`
	Tools               []chatTool      `json:"tools"`
	ToolChoice          json.RawMessage `json:"tool_choice"`
	Stream              bool            `json:"stream"`
	StreamOptions       *streamOptions  `json:"stream_options"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	RepetitionPenalty   *float64        `json:"repetition_penalty"`
	MaxTokens           int             `json:"max_tokens"`
	MaxCompletionTokens int             `json:"max_completion_tokens"`
	// IgnoreEOS runs the reply to its max_tokens past the model's end of
	// turn, as vLLM's and llama.cpp's ignore_eos: a benchmark's replies of
	// one length on every server. Without max_tokens it does nothing.
	IgnoreEOS bool    `json:"ignore_eos"`
	Seed      *uint64 `json:"seed"`
	// ReasoningEffort is how much the model may think (none, minimal, low,
	// medium, high, xhigh, max), for a family that takes it.
	ReasoningEffort string `json:"reasoning_effort"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"` // a string, or parts [{type:text,text}]
	// ReasoningContent is an assistant turn's thinking, sent back by a client
	// that keeps it.
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	ToolCalls        []toolCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	Name             string     `json:"name,omitempty"`
}

type chatTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
	// raw is the tool as the request wrote it: the Qwen3.5 template lists
	// it that way, its keys in the caller's order (xmltools.go).
	raw json.RawMessage
}

func (t *chatTool) UnmarshalJSON(b []byte) error {
	type plain chatTool
	if err := json.Unmarshal(b, (*plain)(t)); err != nil {
		return err
	}
	t.raw = append(json.RawMessage(nil), b...)
	return nil
}

type toolCall struct {
	Index    *int   `json:"index,omitempty"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type usage struct {
	PromptTokens     int            `json:"prompt_tokens"`
	CompletionTokens int            `json:"completion_tokens"`
	TotalTokens      int            `json:"total_tokens"`
	PromptDetails    *promptDetails `json:"prompt_tokens_details,omitempty"`
}

// promptDetails is OpenAI's prompt_tokens_details: cached_tokens is the part
// of prompt_tokens the engine's caches held already, priced apart from new input.
func (u usage) cached() int {
	if u.PromptDetails == nil {
		return 0
	}
	return u.PromptDetails.CachedTokens
}

type promptDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

// replyUsage is the usage of a reply: the prompt read, the reply written,
// and how much of the prompt was cached (never more than the prompt).
func replyUsage(prompt, completion int, b *tokenBudget) usage {
	cached := min(int(b.reused.Load()), prompt)
	return usage{PromptTokens: prompt, CompletionTokens: completion, TotalTokens: prompt + completion,
		PromptDetails: &promptDetails{CachedTokens: cached}}
}

const (
	defaultTemp = 0.6
	defaultTopP = 0.95
)

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	grant, ok := s.granted(w, r)
	if !ok {
		return
	}
	var req chatRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<20)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "a JSON body: "+err.Error())
		return
	}
	if grant != nil && modelName(grant.Model) != modelName(req.Model) {
		refuseGrant(w, errGrantModel)
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages is empty")
		return
	}
	meter := s.metrics.arrive()
	defer func() { meter.end(r.Context().Err() != nil) }()
	// A streamed answer opens its stream now, before the queue for the
	// engine: the wait behind another request sends keep-alives too.
	var st *sseStream
	if req.Stream {
		st = startSSE(w)
		defer st.stopKeepalive()
	}
	// later is the answer of a request decoded in the batch loop: it waits
	// for its reply off the engine thread, which the loop needs.
	var later func()
	err := s.onEngineCtx(r.Context(), func() {
		if err := s.ensure(req.Model); err != nil {
			if st != nil {
				st.send(map[string]any{"error": errorBody(http.StatusNotFound, err.Error())})
				return
			}
			writeError(w, http.StatusNotFound, err.Error())
			return
		}
		msgs := renderChatFor(req, s.xmlTools)
		if s.nativeTools {
			msgs = renderChatNative(req)
		}
		if err := s.checkImages(req, msgs); err != nil {
			if st != nil {
				st.send(map[string]any{"error": errorBody(http.StatusBadRequest, err.Error())})
				return
			}
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		id := "chatcmpl-" + fmt.Sprint(time.Now().UnixNano())
		created := time.Now().Unix()
		sm := s.sampling
		if sm == (sampling{}) {
			sm = memdoorllmSampling
		}
		opts := llm.Options{Temp: sm.temp, TopP: sm.topP, TopK: sm.topK, RepeatPenalty: sm.repeatPenalty, ToWindow: true}
		if req.Temperature != nil {
			opts.Temp = float32(*req.Temperature)
		}
		if req.TopP != nil {
			opts.TopP = float32(*req.TopP)
		}
		if req.TopK != nil {
			opts.TopK = *req.TopK
		}
		if req.RepetitionPenalty != nil {
			opts.RepeatPenalty = float32(*req.RepetitionPenalty)
		}
		// No max_tokens: the reply runs until the model stops or the window
		// is full (ToWindow), as with OpenAI's API, not to a server default.
		if req.MaxCompletionTokens > 0 {
			opts.MaxTokens, opts.ToWindow = req.MaxCompletionTokens, false
		} else if req.MaxTokens > 0 {
			opts.MaxTokens, opts.ToWindow = req.MaxTokens, false
		}
		if grant != nil && grant.MaxTokens > 0 && (opts.ToWindow || opts.MaxTokens > grant.MaxTokens) {
			opts.MaxTokens, opts.ToWindow = grant.MaxTokens, false
		}
		opts.IgnoreStops = req.IgnoreEOS && opts.MaxTokens > 0
		if req.Seed != nil {
			opts.Seed = *req.Seed
		} else {
			opts.Seed = uint64(time.Now().UnixNano()) // each request its own draw, unless the client fixes it
		}
		ctx := r.Context()
		opts.Cancel = func() bool { return ctx.Err() != nil }
		if len(req.Tools) > 0 && !s.xmlTools {
			// The grammar is the Hermes JSON envelope: a model trained on the
			// XML form decodes free.
			opts.ToolCallGrammar = true
			opts.ForceToolCall = string(req.ToolChoice) == `"required"`
		}
		opts.ReasoningEffort = req.ReasoningEffort
		// A family that thinks in a message of its own (Inkling 2) hands the
		// thinking over apart from the reply: it goes out as
		// reasoning_content, as it comes when the answer is streamed.
		var reasoning strings.Builder
		opts.OnReasoning = func(d string) {
			reasoning.WriteString(d)
			if req.Stream && st != nil {
				st.send(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.name,
					"choices": []map[string]any{{"index": 0, "delta": map[string]any{"reasoning_content": d}, "finish_reason": nil}}})
			}
		}
		if traceTokens {
			opts.OnToken = func(id int32, text string) { s.logf("token %d %q", id, text) }
		}
		started := time.Now()
		// done is told the usage a finished reply was answered with: the
		// figures posted to the endpoint are the ones the client read.
		done := func(u usage, finish string) {
			cached := 0
			if u.PromptDetails != nil {
				cached = u.PromptDetails.CachedTokens
			}
			meter.answered(u.PromptTokens, cached, finish)
			if grant == nil || s.Usage == nil {
				return
			}
			s.Usage.Report(UsageReport{ID: id, Key: grant.Key, Run: grant.Run, Model: modelName(grant.Model), Host: grant.Host,
				PromptTokens: u.PromptTokens, CachedTokens: u.cached(), CompletionTokens: u.CompletionTokens, Finish: finish,
				Started: started.Unix(), Seconds: time.Since(started).Seconds()})
		}
		budget := countTokens(&opts)
		counted := opts.OnToken
		opts.OnToken = func(id int32, text string) {
			meter.token()
			counted(id, text)
		}
		inTokens := 0
		for _, m := range msgs {
			inTokens += s.current.NumTokens(m.Content)
		}
		gen := s.current
		// joined tells the batch loop this request is in its queue, once:
		// it counted the request as arriving when its set-up ran here.
		var joined func()
		if s.batched(req, msgs) != nil {
			s.batch.arriving.Add(1)
			joined = sync.OnceFunc(func() { s.batch.arriving.Add(-1) })
		}
		chatFn := func(msgs []llm.Message, opts llm.Options, onDelta func(string)) (string, error) {
			meter.begin()
			return gen.ChatStream(msgs, opts, onDelta), nil
		}
		if b := s.batched(req, msgs); b != nil {
			chatFn = func(msgs []llm.Message, opts llm.Options, onDelta func(string)) (string, error) {
				reply, err := s.chatBatched(ctx, b, msgs, opts, onDelta, meter.begin, joined)
				if err != nil && ctx.Err() == nil {
					s.logf("batched reply: %v", err)
					return reply, err
				}
				return reply, nil
			}
		}
		answer := func() {
			if req.Stream {
				s.streamChat(st, ctx, req, msgs, opts, budget, id, created, inTokens, chatFn, done)
				return
			}
			reply, err := chatFn(msgs, opts, nil)
			if ctx.Err() != nil {
				writeCancelled(w)
				return
			}
			if err != nil {
				code := chatErrorCode(err)
				if code == http.StatusServiceUnavailable {
					w.Header().Set("Retry-After", noRoomRetryAfter)
				}
				writeError(w, code, err.Error())
				return
			}
			text, calls := s.parseCalls(reply, req.Tools)
			finish := finishReason(len(calls), budget.spent())
			u := replyUsage(inTokens, s.current.NumTokens(reply)+s.current.NumTokens(reasoning.String()), budget)
			done(u, finish)
			msg := map[string]any{"role": "assistant", "content": text}
			if reasoning.Len() > 0 {
				msg["reasoning_content"] = reasoning.String()
			}
			if len(calls) > 0 {
				msg["tool_calls"] = calls
			}
			writeJSON(w, http.StatusOK, map[string]any{
				"id": id, "object": "chat.completion", "created": created, "model": s.name,
				"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": finish}},
				"usage":   u,
			})
		}
		if s.batched(req, msgs) != nil {
			later = func() {
				defer joined() // a request that ends before it joins the queue
				answer()
			}
			return
		}
		answer()
	})
	if err == nil && later != nil {
		later()
	}
	if err != nil {
		if st != nil {
			st.send(map[string]any{"error": cancelledError()})
			return
		}
		writeCancelled(w)
	}
}

// sseStream is a streamed answer on the wire. Its headers go out when the
// request arrives, then a comment line every keepaliveEvery until the answer
// ends: the prefill of a long prompt, a tool call held back until it is
// complete, and the wait for the engine behind another request send no
// delta. A client's idle watchdog gave up on a 27B's edit call after a minute
// (Memdoor, 2026-10-26); a request queued behind another on a CPU's 8B sent
// not even its headers for over 10 minutes, and Memdoor asked again (pr-triage
// on memdoorllm#25, 2026-11-12). A comment is bytes on the stream and no event to
// any SSE client.
type sseStream struct {
	w       http.ResponseWriter
	flusher http.Flusher
	mu      sync.Mutex
	quiet   chan struct{} // closed: no more comments
	ended   chan struct{} // closed once the comment writer has returned
	stop    sync.Once
}

func startSSE(w http.ResponseWriter) *sseStream {
	st := &sseStream{w: w, quiet: make(chan struct{}), ended: make(chan struct{})}
	st.flusher, _ = w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	st.write(nil)
	go func() {
		defer close(st.ended)
		t := time.NewTicker(keepaliveEvery)
		defer t.Stop()
		for {
			select {
			case <-st.quiet:
				return
			case <-t.C:
				st.write([]byte(": keepalive\n\n"))
			}
		}
	}()
	return st
}

// write puts b on the stream and flushes it, one writer at a time.
func (st *sseStream) write(b []byte) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if len(b) > 0 {
		_, _ = st.w.Write(b)
	}
	if st.flusher != nil {
		st.flusher.Flush()
	}
}

// send writes one event.
func (st *sseStream) send(v any) {
	b, _ := json.Marshal(v)
	st.write(append(append([]byte("data: "), b...), "\n\n"...))
}

// stopKeepalive ends the comments and returns once their writer has: the
// handler calls it before it returns, so nothing writes after.
func (st *sseStream) stopKeepalive() {
	st.stop.Do(func() { close(st.quiet) })
	<-st.ended
}

// tagBegun is how many bytes at the end of text may be the beginning of
// tag: the longest end of text, shorter than tag, that tag starts with.
func tagBegun(text, tag string) int {
	for n := min(len(text), len(tag)-1); n > 0; n-- {
		if strings.HasSuffix(text, tag[:n]) {
			return n
		}
	}
	return 0
}

// streamChat writes server-sent events: the role, text deltas as they come
// (held back by the length of "<tool_call>" so an opening tag is never
// half-sent), then the tool calls, the finish and, when asked, the usage.
func (s *Server) streamChat(st *sseStream, ctx context.Context, req chatRequest, msgs []llm.Message, opts llm.Options, budget *tokenBudget, id string, created int64, inTokens int, chatFn func([]llm.Message, llm.Options, func(string)) (string, error), done func(usage, string)) {
	send := st.send
	chunk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.name,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	send(chunk(map[string]any{"role": "assistant", "content": ""}, nil))
	// The thinking is generated tokens too: usage counts it with the reply.
	var thought strings.Builder
	if heard := opts.OnReasoning; heard != nil {
		opts.OnReasoning = func(d string) {
			thought.WriteString(d)
			heard(d)
		}
	}
	// A reply paused for room says so with an empty delta: Memdoor takes a
	// stream of comments alone for a dead one after 5 minutes, and a pause
	// lasts until a reply that began before it ends.
	var said time.Time
	opts.OnPaused = func() {
		if time.Since(said) >= keepaliveEvery {
			said = time.Now()
			send(chunk(map[string]any{"content": ""}, nil))
		}
	}
	var full strings.Builder
	emitted, inCall := 0, false
	onDelta := func(d string) {
		full.WriteString(d)
		if inCall {
			return
		}
		text := full.String()
		if i := strings.Index(text[emitted:], openTag); i >= 0 {
			if i > 0 {
				send(chunk(map[string]any{"content": text[emitted : emitted+i]}, nil))
			}
			emitted += i
			inCall = true
			return
		}
		// Only an end of the text that may be the tag's beginning waits for
		// what follows. The last 10 characters used to wait whatever they
		// were: a reply's first token, drawn when its prompt is read, reached
		// the client with the third or fourth (in a burst of 20 on the 27B,
		// after its group's first step, up to 1.9 s later; finding 149).
		safe := len(text) - tagBegun(text[emitted:], openTag)
		// The cut never splits a character: an em dash sent a byte at a time
		// reaches the client as three U+FFFD. A character whose bytes have
		// not all come waits for them.
		for n := 1; n <= utf8.UTFMax && n <= safe-emitted; n++ {
			if utf8.RuneStart(text[safe-n]) {
				if !utf8.FullRuneInString(text[safe-n : safe]) {
					safe -= n
				}
				break
			}
		}
		if safe > emitted {
			send(chunk(map[string]any{"content": text[emitted:safe]}, nil))
			emitted = safe
		}
	}
	reply, err := chatFn(msgs, opts, onDelta)
	st.stopKeepalive()
	// A generation the stopping server cut short is not finished: no finish
	// chunk and no [DONE], an error event a client raises instead.
	if ctx.Err() != nil {
		send(map[string]any{"error": cancelledError()})
		return
	}
	if err != nil {
		send(map[string]any{"error": errorBody(chatErrorCode(err), err.Error())})
		return
	}
	_, calls := s.parseCalls(reply, req.Tools)
	finish := finishReason(len(calls), budget.spent())
	switch {
	case len(calls) > 0:
		for i := range calls {
			idx := i
			calls[i].Index = &idx
		}
		send(chunk(map[string]any{"tool_calls": calls}, nil))
	case !inCall && emitted < len(full.String()):
		// The tail a plain answer held back against an opening tag.
		send(chunk(map[string]any{"content": full.String()[emitted:]}, nil))
	}
	send(chunk(map[string]any{}, finish))
	u := replyUsage(inTokens, s.current.NumTokens(reply)+s.current.NumTokens(thought.String()), budget)
	done(u, finish)
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		send(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.name, "choices": []any{}, "usage": u})
	}
	st.write([]byte("data: [DONE]\n\n"))
}

// tokenBudget counts the tokens a reply commits against its max_tokens. A
// stop token is never committed, so a reply that reached the budget was cut.
type tokenBudget struct {
	max    atomic.Int64
	n      atomic.Int64
	reused atomic.Int64 // prompt tokens the caches held already
}

// countTokens wraps opts.OnToken with the count, keeping what it did.
func countTokens(opts *llm.Options) *tokenBudget {
	b := &tokenBudget{}
	b.max.Store(int64(opts.MaxTokens))
	// The engine settles the budget once the prompt is read (ToWindow: what
	// the prompt leaves of the window); a reply that reached it was cut.
	prevBudget := opts.OnBudget
	opts.OnBudget = func(n int) {
		b.max.Store(int64(n))
		if prevBudget != nil {
			prevBudget(n)
		}
	}
	prevReused := opts.OnReused
	opts.OnReused = func(n int) {
		b.reused.Store(int64(n))
		if prevReused != nil {
			prevReused(n)
		}
	}
	prev := opts.OnToken
	opts.OnToken = func(id int32, text string) {
		b.n.Add(1)
		if prev != nil {
			prev(id, text)
		}
	}
	return b
}

func (b *tokenBudget) spent() bool { m := b.max.Load(); return m > 0 && b.n.Load() >= m }

// finishReason is the OpenAI finish_reason: tool_calls for a reply that
// called, length for one the token budget cut, else stop. A client reads
// stop as a finished answer; length says the reply was cut and may go on.
func finishReason(calls int, cut bool) string {
	switch {
	case calls > 0:
		return "tool_calls"
	case cut:
		return "length"
	}
	return "stop"
}

// ---- the Hermes protocol ----

// keepaliveEvery is how often a streamed answer carries a comment line while
// the model sends no delta.
var keepaliveEvery = 5 * time.Second // a var: a test shortens it

const (
	openTag  = "<tool_call>"
	closeTag = "</tool_call>"
)

var callBlock = regexp.MustCompile(`(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>`)
var thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>\s*`)

// renderChat turns the OpenAI messages into the engine's role/content turns:
// the tool schemas go into the system prompt, a prior assistant tool call is
// replayed as its <tool_call> block, a tool result as a <tool_response>
// under the user role (the Qwen template's own form).
func renderChat(req chatRequest) []llm.Message { return renderChatFor(req, false) }

// renderChatFor is renderChat with the tools, and the past calls, in the XML
// form when xml is set (xmltools.go).
func renderChatFor(req chatRequest, xml bool) []llm.Message {
	var out []llm.Message
	system := ""
	for _, m := range req.Messages {
		if m.Role == "system" || m.Role == "developer" {
			system += contentText(m.Content) + "\n"
		}
	}
	if len(req.Tools) > 0 && xml {
		// The template's order: the tools, then the system text.
		if system = strings.TrimSpace(system); system != "" {
			system = renderToolsXML(req.Tools) + "\n\n" + system
		} else {
			system = renderToolsXML(req.Tools)
		}
	} else if len(req.Tools) > 0 {
		system = strings.TrimSpace(system)
		if system == "" {
			system = "You are a helpful assistant."
		}
		system += "\n\n" + renderTools(req.Tools)
	}
	if strings.TrimSpace(system) != "" {
		out = append(out, llm.Message{Role: "system", Content: strings.TrimSpace(system)})
	}
	for _, m := range req.Messages {
		switch m.Role {
		case "system", "developer":
			continue
		case "assistant":
			text := contentText(m.Content)
			if xml {
				text = strings.TrimSpace(text)
			}
			for i, c := range m.ToolCalls {
				if xml {
					// The template's spacing: a blank line between the text and
					// its first call, a newline between calls.
					if i > 0 {
						text += "\n"
					} else if text != "" {
						text += "\n\n"
					}
					text += renderCallXML(c.Function.Name, c.Function.Arguments)
					continue
				}
				args := json.RawMessage(c.Function.Arguments)
				if !json.Valid(args) {
					b, _ := json.Marshal(c.Function.Arguments)
					args = b
				}
				b, _ := json.Marshal(map[string]any{"name": c.Function.Name, "arguments": args})
				text += "\n" + openTag + "\n" + string(b) + "\n" + closeTag
			}
			out = append(out, llm.Message{Role: "assistant", Content: strings.TrimSpace(text), Reasoning: m.ReasoningContent})
		case "tool":
			result := contentText(m.Content)
			if xml {
				result = strings.TrimSpace(result)
			}
			body := "<tool_response>\n" + result + "\n</tool_response>"
			if n := len(out); n > 0 && out[n-1].Role == "user" && strings.HasPrefix(out[n-1].Content, "<tool_response>") {
				out[n-1].Content += "\n" + body // several results answer one turn
				continue
			}
			out = append(out, llm.Message{Role: "user", Content: body})
		default:
			images, _ := contentImages(m.Content)
			text := contentText(m.Content)
			if xml {
				text = strings.TrimSpace(text)
			}
			out = append(out, llm.Message{Role: "user", Content: text, Images: images})
		}
	}
	return out
}

// renderTools is the Hermes/Qwen tools block of the system prompt.
func renderTools(tools []chatTool) string {
	var b strings.Builder
	b.WriteString("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, t := range tools {
		b.Write(toolSchema(t))
		b.WriteByte('\n')
	}
	b.WriteString("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
	return b.String()
}

// toolSchema is one tool as the tools block lists it.
func toolSchema(t chatTool) []byte {
	params := t.Function.Parameters
	if len(params) == 0 {
		params = json.RawMessage(`{"type":"object","properties":{}}`)
	}
	j, _ := json.Marshal(map[string]any{"type": "function", "function": map[string]any{"name": t.Function.Name, "description": t.Function.Description, "parameters": params}})
	return j
}

// contentText is the text of an OpenAI content field: a string, or the text
// parts of an array.
func contentText(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			if p.Type == "text" || p.Type == "input_text" {
				b.WriteString(p.Text)
			}
		}
		return b.String()
	}
	return string(raw)
}

// contentImages is the pictures of an OpenAI content field: the image_url
// parts that carry their bytes (a data: URL, base64). memdoorllm fetches
// nothing: a part with an address to fetch is an error.
func contentImages(raw json.RawMessage) ([][]byte, error) {
	var parts []struct {
		Type     string          `json:"type"`
		ImageURL json.RawMessage `json:"image_url"`
	}
	if json.Unmarshal(raw, &parts) != nil {
		return nil, nil // a plain string
	}
	var out [][]byte
	for _, p := range parts {
		if p.Type != "image_url" && p.Type != "input_image" {
			continue
		}
		var url string
		var obj struct {
			URL string `json:"url"`
		}
		if json.Unmarshal(p.ImageURL, &url) != nil {
			_ = json.Unmarshal(p.ImageURL, &obj)
			url = obj.URL
		}
		comma := strings.IndexByte(url, ',')
		if !strings.HasPrefix(url, "data:") || comma < 0 || !strings.Contains(url[:comma], ";base64") {
			return nil, fmt.Errorf("an image must be a base64 data: URL; memdoorllm fetches no address")
		}
		data, err := base64.StdEncoding.DecodeString(url[comma+1:])
		if err != nil {
			return nil, fmt.Errorf("an image's base64 does not decode: %v", err)
		}
		out = append(out, data)
	}
	return out, nil
}

// imageChecker is a model that can say whether it reads a request's
// pictures; llm.Engine is one.
type imageChecker interface {
	CheckImages(msgs []llm.Message) error
}

// checkImages refuses a request whose pictures the loaded model cannot
// read, before any token is generated.
func (s *Server) checkImages(req chatRequest, msgs []llm.Message) error {
	any := false
	for _, m := range req.Messages {
		images, err := contentImages(m.Content)
		if err != nil {
			return err
		}
		any = any || len(images) > 0
	}
	if !any {
		return nil
	}
	c, ok := s.current.(imageChecker)
	if !ok {
		return fmt.Errorf("%s takes no images", s.name)
	}
	return c.CheckImages(msgs)
}

// parseCalls splits a reply into its text and its tool calls; a think block
// is dropped from the text.
// parseCalls reads the calls in the loaded model's form: the XML one, and
// the Hermes one a model may still write; else the Hermes one alone.
func (s *Server) parseCalls(reply string, tools []chatTool) (string, []toolCall) {
	if !s.xmlTools {
		return parseCalls(reply)
	}
	text, calls := parseCallsXML(reply, tools)
	text, more := parseCalls(text)
	for i := range more {
		more[i].ID = fmt.Sprintf("call_%d", len(calls)+i+1)
	}
	return text, append(calls, more...)
}

func parseCalls(reply string) (string, []toolCall) {
	var calls []toolCall
	for i, m := range callBlock.FindAllStringSubmatch(reply, -1) {
		var c struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if json.Unmarshal([]byte(m[1]), &c) != nil || c.Name == "" {
			continue
		}
		args := string(c.Arguments)
		if args == "" || args == "null" {
			args = "{}"
		}
		var s string
		if json.Unmarshal(c.Arguments, &s) == nil { // arguments given as a JSON string
			args = s
		}
		tc := toolCall{ID: fmt.Sprintf("call_%d", i+1), Type: "function"}
		tc.Function.Name, tc.Function.Arguments = c.Name, args
		calls = append(calls, tc)
	}
	text := callBlock.ReplaceAllString(reply, "")
	text = thinkBlock.ReplaceAllString(text, "")
	return strings.TrimSpace(text), calls
}

// ---- decisions: the System One wire, on the engine's Decide ----
//
// POST /v1/systemone takes the request a Jev / TypeSafe client sends — one
// state and typed questions about it (noul: P(yes); choice: one of
// labelled options; score: a level on an ordered rubric) — and answers each
// from one prefill of the loaded model, the probability read off the
// next-token distribution over the option letters. Memdoor's decision
// model runs here, on this machine, with no key.

type wireQuestion struct {
	Type         string          `json:"type"`
	Instructions string          `json:"instructions"`
	Criteria     json.RawMessage `json:"criteria,omitempty"`
}

type wireRequest struct {
	Model     string                  `json:"model"`
	State     string                  `json:"state"`
	Questions map[string]wireQuestion `json:"questions"`
}

type wireAnswer struct {
	Type          string             `json:"type"`
	Noul          *float64           `json:"noul,omitempty"`
	Choice        string             `json:"choice,omitempty"`
	Score         *float64           `json:"score,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Confidence    float64            `json:"confidence"`
}

func (s *Server) handleDecide(w http.ResponseWriter, r *http.Request) {
	var req wireRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "a JSON body: "+err.Error())
		return
	}
	if len(req.Questions) == 0 {
		writeError(w, http.StatusBadRequest, "questions is empty")
		return
	}
	ids := make([]string, 0, len(req.Questions))
	for id := range req.Questions {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	qs := make([]llm.Question, 0, len(ids))
	for _, id := range ids {
		q, err := toQuestion(req.Questions[id])
		if err != nil {
			writeError(w, http.StatusUnprocessableEntity, id+": "+err.Error())
			return
		}
		qs = append(qs, q)
	}
	// A request cancelled while it waits for the engine or between questions
	// (the client gone, the server stopping) computes nothing more (memdoorllm#19).
	ctx := r.Context()
	err := s.onEngineCtx(ctx, func() {
		// A decision client names its own model (jev-latest): the loaded model
		// answers unless the name is one installed here.
		model := req.Model
		if !installed(model) {
			model = ""
		}
		if err := s.ensure(model); err != nil {
			writeError(w, http.StatusNotFound, err.Error())
			return
		}
		began := time.Now()
		ds, err := s.current.DecideContext(ctx, req.State, qs)
		if ctx.Err() != nil {
			writeCancelled(w)
			return
		}
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.metrics.decided(len(qs), time.Since(began))
		answers := make(map[string]wireAnswer, len(ids))
		for i, id := range ids {
			answers[id] = toAnswer(req.Questions[id].Type, qs[i], ds[i])
		}
		writeJSON(w, http.StatusOK, map[string]any{"model": s.name, "answers": answers})
	})
	if err != nil {
		writeCancelled(w)
	}
}

func installed(name string) bool {
	name = modelName(name)
	if name == "" {
		return false
	}
	list, _ := installedModels()
	for _, m := range list {
		if m.Name == name {
			return true
		}
	}
	return false
}

// toQuestion maps a wire question onto the engine's: a noul becomes a
// yes/no with the criteria spelled out, a score a rubric whose levels are
// numbered from zero (the client's "zero-based position"), a choice its
// labels in a fixed order with each description in the text.
func toQuestion(wq wireQuestion) (llm.Question, error) {
	text := strings.TrimSpace(wq.Instructions)
	switch wq.Type {
	case "noul", "boolean", "yesno":
		var crit map[string]string
		if len(wq.Criteria) > 0 && json.Unmarshal(wq.Criteria, &crit) == nil {
			if t := strings.TrimSpace(crit["true"]); t != "" {
				text += "\nYes means: " + t
			}
			if f := strings.TrimSpace(crit["false"]); f != "" {
				text += "\nNo means: " + f
			}
		}
		return llm.NewYesNo(text)
	case "score":
		var levels []string
		if err := json.Unmarshal(wq.Criteria, &levels); err != nil {
			return llm.Question{}, fmt.Errorf("a score question needs its levels, low to high")
		}
		values := make([]float64, len(levels))
		for i := range values {
			values[i] = float64(i)
		}
		return llm.NewScore(text, levels, values)
	case "choice", "":
		var crit map[string]string
		if err := json.Unmarshal(wq.Criteria, &crit); err != nil || len(crit) == 0 {
			var labels []string
			if json.Unmarshal(wq.Criteria, &labels) != nil || len(labels) == 0 {
				return llm.Question{}, fmt.Errorf("a choice question needs its options")
			}
			return llm.NewChoice(text, labels)
		}
		labels := make([]string, 0, len(crit))
		for l := range crit {
			labels = append(labels, l)
		}
		sort.Strings(labels)
		for _, l := range labels {
			if d := strings.TrimSpace(crit[l]); d != "" && d != l {
				text += "\n" + l + ": " + d
			}
		}
		return llm.NewChoice(text, labels)
	}
	return llm.Question{}, fmt.Errorf("unknown question type %q (noul, choice, score)", wq.Type)
}

func toAnswer(wireType string, q llm.Question, d llm.Decision) wireAnswer {
	a := wireAnswer{Type: wireType, Confidence: d.Confidence, Probabilities: map[string]float64{}}
	switch q.Kind {
	case llm.KindYesNo:
		p := d.Probs[0]
		a.Noul = &p
		a.Probabilities = nil
	case llm.KindScore:
		e := d.Expected
		a.Score = &e
		for i, p := range d.Probs {
			a.Probabilities[fmt.Sprint(i)] = p
		}
	default:
		a.Choice = d.Answer()
		for i, p := range d.Probs {
			a.Probabilities[d.Options[i]] = p
		}
	}
	return a
}

// ---- plumbing ----

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

// writeCancelled answers a request cancelled before it was answered. A
// client that has gone never reads it; one the stopping server cancelled
// does, instead of an empty 200.
func writeCancelled(w http.ResponseWriter) {
	writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": cancelledError()})
}

func cancelledError() map[string]any {
	return errorBody(http.StatusServiceUnavailable, "cancelled: memdoorllm is stopping or the client left")
}

// chatErrorCode is the status a failed chat is answered with: 400 for a
// prompt longer than the device holds of one conversation (llm.ErrTooLong);
// 503 for a prompt the device has no room for even alone (llm.ErrNoRoom),
// which a client may send again later; 500 otherwise.
func chatErrorCode(err error) int {
	if errors.Is(err, llm.ErrTooLong) {
		return http.StatusBadRequest // sent again, it finds no more room
	}
	if errors.Is(err, llm.ErrNoRoom) {
		return http.StatusServiceUnavailable
	}
	return http.StatusInternalServerError
}

// noRoomRetryAfter is the Retry-After of a 503 for a prompt with no room, in
// seconds.
const noRoomRetryAfter = "10"

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{"error": errorBody(code, msg)})
}

func errorBody(code int, msg string) map[string]any {
	return map[string]any{"message": msg, "type": "invalid_request_error", "code": code}
}
