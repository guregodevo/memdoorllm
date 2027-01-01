// Package llm is the embeddable high-level API: load a model once and chat with
// it in-process. This is what an app (e.g. memdoor's gateway) imports instead of
// spawning a separate inference server — no subprocess, no HTTP, no llama-server.
package llm

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/hfconfig"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/grammar"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/inkling2"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// Repetition-penalty defaults for local decoding, tunable via env. 1.1 over the
// last 64 tokens is the llama.cpp default — mild enough not to distort code, strong
// enough to break a runaway repeat loop. MEMDOORLLM_REPEAT_PENALTY=1 disables it.
var (
	repeatPenalty = envFloat32("MEMDOORLLM_REPEAT_PENALTY", 1.1)
	repeatLastN   = envInt("MEMDOORLLM_REPEAT_LAST_N", 64)
	// repeatPenaltySet is whether MEMDOORLLM_REPEAT_PENALTY was given: it then
	// holds for every reply, over a request's or a model's own value.
	repeatPenaltySet = envvar.Getenv("MEMDOORLLM_REPEAT_PENALTY") != ""
)

func envFloat32(key string, def float32) float32 {
	if v := envvar.Getenv(key); v != "" {
		if f, err := strconv.ParseFloat(v, 32); err == nil {
			return float32(f)
		}
	}
	return def
}

func envInt(key string, def int) int {
	if v := envvar.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

// Message is re-exported so callers don't import the chat package directly.
type Message = chat.Message

// Options controls a chat request.
type Options struct {
	Temp float32
	TopP float32
	// TopK (>0) keeps the K most likely tokens before the top-p cut.
	TopK int
	// RepeatPenalty (>0) is this reply's repetition penalty, 1 for none. 0
	// leaves the engine's own (MEMDOORLLM_REPEAT_PENALTY, 1.1 by default).
	RepeatPenalty float32
	MaxTokens     int
	// ToWindow, with no MaxTokens, lets the reply run until the model stops
	// or the window is full: the budget is what the prompt leaves of the
	// model's window (ContextLength). A model whose config names no window
	// keeps the server's old default, 4096.
	ToWindow bool
	// IgnoreStops lets the reply run to MaxTokens past the model's end of
	// turn, as vLLM's ignore_eos: a measurement's replies all of one
	// length, so that arms compare the same work (ANALYZE).
	IgnoreStops bool
	// OnBudget, if set, is told the reply's token budget once the prompt is
	// read: the client's max_tokens, or what ToWindow left.
	OnBudget func(n int)
	// OnPaused, if set, is called between steps while the reply is paused for
	// room (pauseFor): it is alive, with nothing to say.
	OnPaused func()
	// OnReused, if set, is told how many of the prompt's tokens were
	// already in the caches, once the prompt is read: the cached part of
	// the input. A model family that keeps no such caches never calls it.
	OnReused func(n int)
	Seed     uint64
	// Cancel, if set, is polled during generation; returning true stops early and
	// returns the partial reply. Used to interrupt an in-flight chat.
	Cancel func() bool
	// ToolCallGrammar constrains decoding to the <tool_call>{json}</tool_call>
	// envelope (grammar-constrained decoding): plain text stays free, but once the
	// model opens a tool call the JSON is forced well-formed and correctly closed.
	// Set it for tool-using turns so the provider parser never sees malformed calls.
	ToolCallGrammar bool
	// ForceToolCall additionally REQUIRES the turn to open a <tool_call> — the model
	// cannot answer in prose or a ```json fence. Only meaningful with ToolCallGrammar
	// and tools present; set it for a turn where a tool call is expected.
	ForceToolCall bool
	// OnReasoning, if set, hears the model's thinking as it comes, for a
	// family that writes it apart from the reply (Inkling 2). The reply
	// never carries it.
	OnReasoning func(delta string)
	// ReasoningEffort names how much to think, for a family that takes it
	// (Inkling 2: none, minimal, low, medium, high, xhigh, max). "" is the
	// family's default.
	ReasoningEffort string
	// OnToken, if set, observes every committed token (id and its decoded text,
	// which is empty for special tokens). Diagnostic hook: callers use it to
	// reconstruct WHAT a model emitted when the decoded reply is empty or
	// mangled — token-level ground truth the text reply cannot show.
	OnToken func(id int32, text string)
}

type sessionMaker interface {
	NewSession() *qwen.Session
}

// Engine is a loaded model + tokenizer with a persistent prefix-reusing session.
// It is safe for concurrent callers (generation is serialized internally).
type Engine struct {
	// arch is what the planner reads of the model (defaults.go).
	arch arch
	// sm makes a session of the model's own, apart from the slots: what
	// ANALYZE reads a prompt in chunks on (Engine.chunkLogits).
	sm sessionMaker
	bk engine.Backend
	// window is the model's context length from its config (0: not named).
	window int
	// session is the main conversational session (prefix-reused across an
	// agent's turns). utilSession serves one-off utility generations — query
	// reformulation, wiki summarize/synthesize — so they don't overwrite the
	// agent session's KV prefix and destroy its reuse (each utility call would
	// otherwise drop the next real prefill's longest-common-prefix to ~1 token).
	session     *qwen.Session
	utilSession *qwen.Session
	tok         *tokenizer.Tokenizer
	replyMarks  replyMarkIDs // the think and tool-call tags' tokens, put back by decodeReply
	mtype       string
	stops       map[int32]bool
	vocab       int
	modelDir    string // snapshot dir the model loaded from — KV-snapshot identity
	// tokTable is a lazily-built id→text table for grammar-constrained decoding:
	// the sampler tests the grammar against many candidate tokens each step, so it
	// needs O(1) token text, not a per-candidate cgo tokenizer call. Built once,
	// only when a grammar is first used (non-tool chats never pay for it).
	tokTable     []string
	tokTableOnce sync.Once
	// q35 is the loaded Qwen3.5 text stack (nil for other families).
	q35 *qwen35.Model

	// slots are the sessions BeginChat decodes on together (engine_batch.go),
	// made on the first BeginChat: slotBusy marks a slot holding a reply,
	// slotUsed when its reply began (slotClock's count), for least recently used.
	slots    []*qwen.Session
	slotBusy []bool
	slotUsed []int
	// rowsApart: the conversations are too long to stay rows in place, and
	// decode on moving rows (placeRows).
	rowsApart bool
	// rowsHeld is how many rows the stacks in place hold (rowsInUse), 0
	// when nothing is stacked.
	rowsHeld int
	// permShort is the tokens of a lone prompt that found no room beside
	// the pools kept for every slot (beginSlotOrNoRoom), 0 for none: while a
	// conversation that long is held the rows are pooled by need.
	permShort int

	// poolBudget is the device memory Inkling 2's pools may take, 0 for no
	// bound (resolvePoolBudget, poolRoom).
	poolBudget int64
	// beginNeed is the tokens the prompt being begun holds by its reply's
	// end, 0 between prompts (inklingLongest).
	beginNeed int
	// spareInPlace: the engine set the pools' spare for rows in place
	// (MEMDOORLLM_POOL_SPARE unset by the user).
	spareInPlace bool
	// slotTokens is what each busy slot holds against tokenBudget: its
	// prompt and the most its reply may add.
	slotTokens []int
	// slotFirst is the length of the prompt that began the conversation each
	// slot holds, 0 for none: a prompt that shares less with the slot is
	// another conversation (pickSlot).
	slotFirst []int
	slotClock int
	// beginning is the slot BeginChat reads a prompt on, -1 for none: it is
	// not busy yet, and not given up for room (giveUpWaiting).
	beginning int
	// startsFrom is the conversation the prompt being read started from
	// (startFromShared), nil for none: what that prompt has recorded reads
	// its keys and values until it is computed, so it is not given up for
	// room meanwhile (giveUpWaiting).
	startsFrom *qwen.Session
	// paused is the replies whose cells were given to those that began before
	// them (pauseFor), and resuming the one being read again, nil for none.
	paused []*chatGen
	// pausedBeside is what the first of them last found no room beside
	// (besidePaused).
	pausedBeside []int
	// elastic is how the store of cells grows and shrinks, nil for one of a
	// size set by hand; between is set in a step between a prompt's slices,
	// which leaves the store as it is.
	elastic  *elasticCells
	between  bool
	resuming *qwen.Gen
	// inCells is whether the conversations are kept in a store of cells
	// (setCells): no row of a batch is a place in it, so none is fixed.
	inCells bool
	// arrivals counts the replies begun (chatGen.order).
	arrivals int
	// forked counts the conversations started from another's shared prefix
	// (startFromShared).
	forked int
	// readTogether counts the prompts BeginChats read in one forward with
	// others (qwen.BeginLateRows).
	readTogether int
	// promptHalvings is how many times the budget of prompts read together
	// was halved for room (promptBudget).
	promptHalvings int
	// slotPrompt is the prompt each busy slot's reply answers: until the
	// reply ends its session's IDs are still the turn before.
	slotPrompt [][]int32
	// promptsWaiting is how many prompts wait behind the one being begun
	// (PromptsWaiting): with any, a prompt is read in one piece.
	promptsWaiting int
	slotPacks      int // replies moved to a free slot before them (packSlots)
	poolGrows      int // times the pools were given more room (growPools)
	// restacks counts the times every row was taken back and stacked
	// again (restackSlots).
	restacks    int
	slotDecoder slotDecoder
	// others are the row groups after the first of a model decoding its
	// replies in several (MEMDOORLLM_ROW_GROUPS=N, engine_groups.go), on
	// the first, the engine opened; lead is that one, on the others;
	// groupSlots the slots of this group, 0 with one group.
	others     []*Engine
	lead       *Engine
	groupSlots int
	slotStep   []int // the slots of the last StepChats, in its order
	rowOrder   []int // the slots in the order of their rows in the batch's stacks (engine.RoomyRows); nil when no row is lent
	// stepReplies are the replies of the last StepChats; stepsBetween the
	// time a prefill in slices gave to their steps (prefillSlice).
	stepReplies []Reply
	// allReleased: every row of the last step's batch was taken back at
	// once (finishSlot), so the replies finished after the first have no
	// row to take back.
	allReleased  bool
	stepsBetween time.Duration
	slotStats    *batchStats // MEMDOORLLM_BATCH_STATS=1, else nil
	// stepPaths counts the batched decode steps by how they ran, in
	// stepPathNames' order (StepPaths).
	stepPaths [3]atomic.Int64
	// ink2 is the loaded Inkling 2 text stack (nil for other families).
	ink2 *inkling2.Model
	// vision is set for a model with a vision tower (nil otherwise).
	vision *visionState
	// ink holds Inkling 2's marker ids: its reply is a run of messages read
	// by chat.InklingReply, not one text. Nil for the other families.
	ink *chat.InklingMarks

	decideState
	editState
}

// Open loads the model from a local snapshot directory (config.json,
// model.safetensors, tokenizer.json).
func Open(modelDir string) (*Engine, error) { return open(modelDir, false) }

// ErrNoPlanStats is OpenPlanned's opening finding no statistics of the
// checkpoint on this card: ANALYZE has not measured it here.
var ErrNoPlanStats = errors.New("llm: no statistics of this checkpoint on this card")

// stopsFor is the tokens that end opts' reply: none with IgnoreStops.
func (e *Engine) stopsFor(opts Options) map[int32]bool {
	if opts.IgnoreStops {
		return nil
	}
	return e.stops
}

// OpenPlanned is Open as a server opens a model: its streams and token
// budget come from the checkpoint's statistics on this card, as a
// database's executor runs the plan its ANALYZE's statistics gave. With
// none, it runs ANALYZE first (Analyze, its lines to log), then opens;
// where ANALYZE fails, on the defaults, as what a planner cannot resolve
// takes its default. A
// model whose memory no statistics model (Inkling 2's relative attention,
// a backend with no device memory to read, or whose memory is the host's:
// Metal), or one whose streams and
// budget are both set (MEMDOORLLM_PARALLEL, MEMDOORLLM_TOKEN_BUDGET), or
// MEMDOORLLM_PLAN_STATS=0, opens as Open does.
func OpenPlanned(modelDir string, log io.Writer) (*Engine, error) {
	return openPlanned(log,
		func(planned bool) (*Engine, error) { return open(modelDir, planned) },
		func() error { _, err := Analyze(modelDir, nil, log); return err })
}

// openPlanned is OpenPlanned over its two steps. ANALYZE can end well and
// leave statistics that give no memory model: a small model's peaks need
// not grow with its loads (Marlin-4B on an RTX 3090 analyzed for 11
// minutes, and the server then ended on "no statistics", 2026-12-31).
// That is one more thing the planner cannot resolve: the defaults serve.
func openPlanned(log io.Writer, open func(planned bool) (*Engine, error), analyze func() error) (*Engine, error) {
	e, err := open(true)
	if !errors.Is(err, ErrNoPlanStats) {
		return e, err
	}
	fmt.Fprintf(log, "memdoorllm: %v: analyzing it before serving (memdoorllm analyze run)\n", err)
	if err := analyze(); err != nil {
		// What the planner cannot resolve takes its default.
		fmt.Fprintf(log, "memdoorllm: analyze: %v: serving on the defaults (defaults.go)\n", err)
		return open(false)
	}
	e, err = open(true)
	if errors.Is(err, ErrNoPlanStats) {
		fmt.Fprintf(log, "memdoorllm: analyzed, and %v: serving on the defaults (defaults.go)\n", err)
		return open(false)
	}
	return e, err
}

// openText is what turns a conversation into the model's tokens: the
// tokenizer, and the chat template (nil where the family's own format is
// used). It is opened before the device is: a checkpoint that lacks one is
// refused in a second, not after its weights are loaded and measured.
//
// Every model is prompted by its checkpoint's own chat template, rendered in
// Go, and stops where it ends a turn (Inkling 2 by its family's chat, which
// reads pictures). A template the renderer cannot run would prompt a model
// with no family (described) in ChatML, another model's format: refused, as a
// block is; a family's falls back to the format written for it.
func openText(modelDir, modelType string, described bool) (*tokenizer.Tokenizer, *chat.ModelTemplate, error) {
	tok, err := tokenizer.New(modelDir)
	if err != nil {
		return nil, nil, err
	}
	if inkling2.Handles(modelType) {
		return tok, nil, nil
	}
	mt, err := chat.LoadModelTemplate(modelDir)
	if err == nil {
		_, err = mt.Render([]chat.Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "Hello."}}, "")
	}
	switch {
	case err == nil:
		return tok, mt, nil
	case described:
		tok.Close()
		return nil, nil, fmt.Errorf("%s: its chat template does not render: %w", modelType, err)
	}
	log.Printf("memdoorllm: %s chat template: %v; prompting in the format written for %s", modelDir, err, modelType)
	return tok, nil, nil
}

// ggufOf is the GGUF a model's path names, else the path as given: a .gguf
// file is itself; a directory with no safetensors checkpoint and one build
// in GGUF is that build's file, the first of a split one. A vision tower's
// file (mmproj-*) is not a build. Several builds in a directory are an
// error that names them: the file is then given.
func ggufOf(path string) (string, error) {
	if strings.HasSuffix(path, ".gguf") {
		return path, nil
	}
	for _, f := range []string{"model.safetensors", "model.safetensors.index.json"} {
		if _, err := os.Stat(filepath.Join(path, f)); err == nil {
			return path, nil
		}
	}
	all, _ := filepath.Glob(filepath.Join(path, "*.gguf"))
	var builds []string
	for _, f := range all {
		name := filepath.Base(f)
		if strings.HasPrefix(name, "mmproj") {
			continue
		}
		if i := strings.LastIndex(name, "-of-"); i >= 6 && !strings.HasSuffix(name[:i], "-00001") {
			continue // a later file of a split build
		}
		builds = append(builds, f)
	}
	switch len(builds) {
	case 0:
		return path, nil
	case 1:
		return builds[0], nil
	}
	return "", fmt.Errorf("%s holds %d builds in GGUF (%s): give the file of one", path, len(builds), strings.Join(builds, ", "))
}

func open(modelDir string, planned bool) (*Engine, error) {
	// Inkling 2's config nests under text_config in a layout of its own; the
	// shared loader refuses it, so it is read first.
	var cfg qwen.Config
	var ink inkling2.Config
	var err error
	// A GGUF's file: the config, the description and the weights are the
	// file's (qwen35.DescribeGGUF); the tokenizer and the chat template are
	// the publisher's files beside it.
	textDir := modelDir
	if modelDir, err = ggufOf(modelDir); err != nil {
		return nil, err
	}
	isGGUF := strings.HasSuffix(modelDir, ".gguf")
	var desc blocks.Model
	var st *safetensors.File
	if isGGUF {
		textDir = filepath.Dir(modelDir)
		if desc, cfg, st, err = qwen35.DescribeGGUF(modelDir); err != nil {
			return nil, err
		}
	} else if inkling2.Handles(inkling2.ModelType(modelDir)) {
		if ink, err = inkling2.LoadConfig(modelDir); err != nil {
			return nil, err
		}
		cfg = qwen.Config{ModelType: ink.ModelType, Vocab: ink.UnpaddedVocab, EosTokens: ink.EosTokens}
	} else if cfg, err = qwen.LoadConfig(modelDir); err != nil {
		return nil, err
	}
	described := !hasFamily(cfg.ModelType)
	tok, mt, err := openText(textDir, cfg.ModelType, described)
	if err != nil {
		if isGGUF {
			st.Close()
			return nil, fmt.Errorf("%w (beside a GGUF go its publisher's tokenizer.json and tokenizer_config.json: the file's own tokenizer is not read)", err)
		}
		return nil, err
	}
	defer func() {
		if tok != nil { // no engine took it
			tok.Close()
		}
	}()
	bk := newBackend()
	setVecdotF32(described)
	onDescription := onDescription(cfg.ModelType)
	if onDescription && !isGGUF {
		c := &cfg
		if desc, err = describe(modelDir, c); err != nil {
			return nil, err
		}
	}
	e := &Engine{bk: bk, mtype: cfg.ModelType, stops: map[int32]bool{}, vocab: cfg.Vocab, modelDir: modelDir, window: ContextLength(textDir)}
	b := e.bk
	a := archFor(cfg, desc, onDescription)
	e.arch = a
	if !isGGUF {
		if st, err = safetensors.OpenModel(modelDir); err != nil {
			return nil, err
		}
	}
	if desc.FP8Block > 0 { // fp8 weights with block scales, from the description
		st.SetFP8Block(desc.FP8Block)
	}
	var hostBytes int64 // the weights the device never holds
	var host []string
	if onDescription {
		hostBytes, _, host = notOnDevice(st, desc)
	}
	if w, ok := b.(interface{ WholeWords() bool }); ok && w.WholeWords() && !isGGUF { // a GGUF's weights are ggml's types already
		if cfg, err = qwen.WidenBits(st, cfg, host); err != nil {
			return nil, err
		}
	}
	weights := deviceWeightBytes(modelDir, st, cfg, host, hostBytes)
	if isGGUF {
		weights = tensorBytes(st) - hostBytes // held as the file stores them
	}
	resolveStreams(b, a, weights)
	resolveTokenBudget(b, a, cfg, weights)
	measured, fitted, unfit := resolveMeasured(b, a, modelDir, max(desc.StateBytes(), a.stateBytes))
	if cs, ok := b.(interface{ SetCacheTokenBytes(int64) }); ok && a.tokenBytes > 0 {
		cs.SetCacheTokenBytes(a.tokenBytes) // a cache's reservation and growth, by the config's bytes a token
	}
	// A conversation's caches are sized for no more than the token budget
	// leaves beside the replies decoding and their states (beginEncoded's
	// own count): a reply's max_tokens is not reserved whole.
	qwen.ReserveLimit = func() int {
		if tokenBudget <= 0 {
			return 0
		}
		held, replies := e.held()
		return max(tokenBudget-held-(replies+1)*stateTokens, 1)
	}
	if planned && !fitted && statsModelled(b, a) && !bothSet() {
		// Where the device's memory is the host's (a Mac's unified
		// memory), ANALYZE's loads would take it from the machine's other
		// programs: the defaults serve, and the user runs it when the
		// machine is free.
		if strings.HasPrefix(unfit, unfitKept) {
			// Analyzed already, and its loads give no memory model (a small
			// model's peaks need not grow with them): analyzing again would
			// take its minutes at every start and end the same.
			log.Printf("memdoorllm: this checkpoint's statistics on this card give no memory model (%s): serving on the defaults (defaults.go)", strings.TrimPrefix(unfit, unfitKept))
		} else if hostShared() {
			log.Printf("memdoorllm: no statistics of this checkpoint on this machine: serving on the defaults (memdoorllm analyze run measures it, holding up to %.1f GB while it runs)", float64(b.(interface{ DeviceTotal() int64 }).DeviceTotal())/1e9)
		} else {
			b.Close()
			return nil, fmt.Errorf("%w (%s: %s)", ErrNoPlanStats, modelDir, unfit)
		}
	}
	resolveFastPaths(b, a, cfg.ModelType)
	if fitted {
		resolveChoices(b, a, modelDir)
	}
	resolveAffine8(b, st, cfg, weights)
	if qwen35.HostMarks() || (a.relAttn && inkling2.HostMarks()) {
		if p, ok := b.(interface{ PrepareHostCopies() }); ok {
			p.PrepareHostCopies() // pinned memory for the marks' copies, before any request (finding 117)
		}
	}

	var sm sessionMaker
	var describedModel fittable
	family := cfg.ModelType
	if onDescription {
		// Its blocks on Qwen3.5's stack, which batches conversations
		// (pooled rows, recorded steps).
		family = "described"
	}
	// Attention's q·k in f32 for a forward from its description whose q and
	// k are not normed: such keys can pass f16's range and read NaN (ggml
	// scores): Qwen2.5-VL, and Qwen2.5-1.5B with its family's f16 (RTX
	// 5090). Normed ones (Qwen3, Qwen3.5, Qwen4) keep f16, as their families
	// did: what the tensors say, not the model's name.
	if s, ok := b.(interface{ SetScoresF32(bool) }); ok {
		s.SetScoresF32(scoresF32(onDescription, desc))
	}
	// Each 8-bit weight's form is chosen by the input it first multiplies
	// (ggml affine8Reads).
	// No cap on the scores but a described model's own (LoadDescribed).
	if s, ok := b.(interface{ SetAttnSoftcap(float32) }); ok {
		s.SetAttnSoftcap(0)
	}
	switch family {
	case "described":
		if a.hyper {
			resolveHyperBudget(b, weights, desc.TokenBytes())
		}
		qwen35.SplitFirst = 0
		if p, ok := b.(engine.DevicePlacer); ok && p.Devices() == 2 && len(desc.Layers) > 1 {
			if _, set := envvar.Lookup("MEMDOORLLM_GGML_SPLIT"); !set {
				// The layers that leave the two cards holding the same
				// (the plan's own count, Explain's).
				k, held := weightsByLayer(desc, st, cfg).bestSplit(desc, 1, 2048)
				qwen35.SplitFirst = k
				if k > 0 {
					fmt.Fprintf(os.Stderr, "memdoorllm: the first %d of %d layers on the first device: the two then hold %.1f and %.1f GB (MEMDOORLLM_GGML_SPLIT=N sets it)\n", k, len(desc.Layers), float64(held[0])/1e9, float64(held[1])/1e9)
				}
			}
		}
		m, err := qwen35.LoadDescribed(b, st, cfg, desc)
		if err != nil {
			return nil, err
		}
		// The multi-token prediction layer, when asked for and written
		// beside the model (memdoorllm draft): one conversation alone
		// speculates with it (Speculate, below).
		if envvar.Getenv("MEMDOORLLM_DRAFT") == "1" {
			ok, err := m.LoadDraft(b, modelDir, envInt("MEMDOORLLM_DRAFT_TOKENS", 1))
			if err != nil {
				return nil, fmt.Errorf("the draft layer: %w", err)
			}
			if !ok {
				return nil, fmt.Errorf("MEMDOORLLM_DRAFT=1: %s has no %s (memdoorllm draft MODEL FROM writes it)", modelDir, qwen35.DraftFile)
			}
		}
		sm, e.q35 = m, m
		if described { // a family's layout and chat are its own
			describedModel = m
		}
	case inkling2.TypeLoop:
		ink.StreamExperts = streamExperts(inkling2.ExpertBytes(st))
		ink.ExpertCacheBytes = expertCacheBytes()
		m, err := inkling2.LoadModel(b, st, ink)
		if err != nil {
			return nil, err
		}
		// The draft head is used when asked for: its checkpoint is 0.64 GB
		// more in memory.
		if envvar.Getenv("MEMDOORLLM_DRAFT") == "1" {
			dcfg, ok, err := inkling2.LoadDraftConfig(modelDir, ink)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("MEMDOORLLM_DRAFT=1: %s has no %s or no mtp_config", modelDir, inkling2.DraftFile)
			}
			if err := m.LoadDraft(modelDir, dcfg); err != nil {
				return nil, fmt.Errorf("the draft head: %w", err)
			}
			m.SetDraftCount(envInt("MEMDOORLLM_DRAFT_TOKENS", 3))
		}
		sm = m
		e.ink2 = m
		e.poolBudget = resolvePoolBudget(b)
		if vcfg, ok, err := inkling2.LoadVisionConfig(modelDir); err != nil {
			return nil, err
		} else if ok {
			e.vision = &visionState{cfg: vcfg, st: st, seen: map[*qwen.Session]string{}}
		}
	default:
		return nil, fmt.Errorf("unsupported model_type %q", cfg.ModelType)
	}
	e.st = st
	if pl, ok := sm.(paramLister); ok {
		e.indexParams(pl.Params())
	}
	pinAll(e.bk) // protect the weights across requests (no-op on GC backends)
	e.tok, tok = tok, nil
	// Before any step is recorded: a recorded step keeps the kernels it was
	// launched with.
	measureScales(b, sm, e.tok)
	if s, ok := b.(interface{ Affine8Summary() string }); ok {
		if m := s.Affine8Summary(); m != "" {
			log.Printf("memdoorllm: %s (MEMDOORLLM_GGML_AFFINE8=0 or 1 sets every one)", m)
		}
	}
	if w, ok := sm.(interface{ Warm() }); ok {
		w.Warm()
	}
	if e.q35 != nil && e.Slots() > 1 && qwen35.PooledKeysWanted() {
		// Before any conversation is read: a cache's slots mean one thing
		// for its life. Only where every step is batched (a step of one
		// conversation being recorded cannot key a block at its position).
		if !e.q35.SetPooledKeys(b, true) {
			log.Printf("memdoorllm: MEMDOORLLM_POOLED_KEYS=1: this backend cannot keep the indexers' blocks keyed")
		}
	}
	var peak int64 // the largest graph of the self-check
	// A GGUF's conventions are its converter's, which the description
	// reads: nothing for the self-check to search.
	if describedModel != nil && !isGGUF {
		bc, err := blocks.ReadConfig(modelDir)
		if err != nil {
			return nil, err
		}
		if bp, ok := b.(engine.BatchPeaker); ok {
			bp.ResetBatchPeak()
		}
		if err := fitDescribed(b, describedModel, cfg.ModelType, e.tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, desc), e.window, selfCheckKept(modelDir, cfg.ModelType, desc)); err != nil {
			return nil, err
		}
		pinAll(e.bk) // the norms' weights the self-check made (SetNormOffset)
		if bp, ok := b.(engine.BatchPeaker); ok {
			peak = bp.BatchPeak()
		}
	}
	// After the self-check: its search takes memory the store would hold.
	// Qwen4-35B-A3B on an RTX 3090 with the store made first had no room for
	// it and ended at start (2026-12-25).
	if e.q35 != nil && e.Slots() > 1 {
		e.setCells(b, a)
	}
	if w, ok := sm.(interface{ WarmRows(tokens int) }); ok {
		w.WarmRows(promptRowsTokens)
	}
	e.sm = sm
	e.session = sm.NewSession()
	if e.q35 != nil && e.Slots() == 1 {
		e.q35.Speculate(e.session) // a batched step feeds no draft layer
	}
	e.utilSession = sm.NewSession()
	e.decideSession = sm.NewSession()
	// Streams and a budget fitted to this checkpoint's own loads are not
	// counted again from the constants.
	if describedModel != nil && (a.plain || a.hyper) && !measured { // another's are its architecture's (resolveTokenBudget)
		recountStreams(b, a, cfg, peak)
	}
	markers := append([]string{chat.StopMarker(cfg.ModelType)}, chat.ControlMarkers(cfg.ModelType)...)
	if mt != nil {
		// Its own template and its own end of turn, and the token that
		// opens a user's turn: the families' markers are ChatML's, ordinary
		// text in another vocabulary.
		chat.UseModelTemplate(cfg.ModelType, mt)
		markers = nil
		for _, end := range []string{mt.EOS, mt.EndOfTurn(), mt.TurnOpener()} {
			if ids := e.tok.Encode(end); end != "" && len(ids) == 1 {
				e.stops[ids[0]] = true
			}
		}
	}
	for _, marker := range markers {
		for _, id := range e.tok.Encode(marker) {
			e.stops[id] = true
		}
	}
	for _, id := range cfg.EosTokens {
		e.stops[id] = true
	}
	if inkling2.Handles(cfg.ModelType) {
		var m chat.InklingMarks
		for marker, id := range map[string]*int32{
			chat.InklingModel: &m.Model, chat.InklingThinking: &m.Thinking, chat.InklingText: &m.Text,
			chat.InklingCall: &m.Call, chat.InklingEndMessage: &m.End,
		} {
			ids := e.tok.Encode(marker)
			if len(ids) != 1 {
				return nil, fmt.Errorf("%s: the tokenizer has no single token for %s", modelDir, marker)
			}
			*id = ids[0]
		}
		e.ink = &m
	}
	e.padForSlots()
	return e, nil
}

// reply is the generated tokens as text, and the thinking apart: a
// message of its own for Inkling 2, the <think> block for Qwen3.
func (e *Engine) reply(ids []int32, opened bool) (text, reasoning string) {
	if e.ink == nil {
		return e.splitThinking(e.decodeReply(ids), opened)
	}
	return chat.InklingReply(ids, *e.ink, e.tok.Decode)
}

// replyMarkIDs is the tokens of the tags a reply is read by (<think>,
// <tool_call> and their ends, a message's marks: chat.ReplyMarks), each one
// token of the vocabulary, found once.
type replyMarkIDs struct {
	once sync.Once
	text map[int32]string
}

// decodeReply is the text of a reply's tokens with its tags kept:
// Decode skips special tokens, and a tokenizer may mark them special
// (Qwen4's </think> is 248069, special): the reply's thinking then never
// closed (splitThinking), and every answer went out as reasoning_content
// with no content (Qwen4-35B-A3B, 100 problems: 0 scored). Its <tool_call>
// is special too: a call without its tags is text to the server, and an
// agent's turn ended at its first call (2026-12-27, 14 calls of 14).
func (e *Engine) decodeReply(ids []int32) string {
	e.replyMarks.once.Do(func() {
		e.replyMarks.text = map[int32]string{}
		for _, m := range chat.ReplyMarks(e.mtype) {
			if t := e.tok.Encode(m); len(t) == 1 {
				e.replyMarks.text[t[0]] = m
			}
		}
	})
	var b strings.Builder
	from := 0
	for i, id := range ids {
		if m, ok := e.replyMarks.text[id]; ok {
			b.WriteString(e.tok.Decode(ids[from:i]))
			b.WriteString(m)
			from = i + 1
		}
	}
	if from == 0 {
		return e.tok.Decode(ids)
	}
	b.WriteString(e.tok.Decode(ids[from:]))
	return b.String()
}

// splitThinking parts a reply's text into the answer and the thinking;
// opened says the prompt ended inside the think block.
func (e *Engine) splitThinking(reply string, opened bool) (text, reasoning string) {
	if opened {
		return chat.SplitOpenedThinking(e.mtype, reply)
	}
	return chat.SplitThinking(e.mtype, reply)
}

// opensThinking reports whether opts' prompt ends with the think block
// opened. A forced tool call does not: its first token opens the call.
func (e *Engine) opensThinking(opts Options) bool {
	return !opts.ForceToolCall && chat.OpensThinking(e.mtype, opts.ReasoningEffort)
}

// prompt is msgs in the model's template, the assistant turn opened.
func (e *Engine) prompt(msgs []Message, opts Options) string {
	s := chat.ApplyTemplateEffort(e.mtype, msgs, opts.ReasoningEffort)
	if e.opensThinking(opts) {
		s += chat.ThinkOpenFor(e.mtype)
	} else {
		s += chat.ThinkSkipped(e.mtype, opts.ReasoningEffort)
	}
	return s
}

// tailDecoder is a reply's text as its tokens come, decoding the last few
// tokens each time and not the whole reply: decoding all of it at every
// token was 0.3 ms a token by the 1,000th. A token's text depends on the one
// before it (a leading space, a character's bytes over two tokens), so the
// new tokens are decoded after the ones last read, and what those give alone
// is cut off the front. Text that ends inside a character waits for the rest.
type tailDecoder struct {
	decode       func([]int32) string
	ids          []int32
	prefix, read int // ids[prefix:read] is the context, ids[read:] not yet in text
	text         string
}

func (d *tailDecoder) add(tok int32) string {
	d.ids = append(d.ids, tok)
	was, now := d.decode(d.ids[d.prefix:d.read]), d.decode(d.ids[d.prefix:])
	switch {
	case !strings.HasPrefix(now, was):
		// The context reads differently with what follows it: all of it again.
		d.text = d.decode(d.ids)
		d.prefix, d.read = len(d.ids)-1, len(d.ids)
	case len(now) > len(was) && !strings.HasSuffix(now, "\uFFFD"):
		d.text += now[len(was):]
		d.prefix, d.read = d.read, len(d.ids)
	}
	return d.text
}

// inkTail streams Inkling 2's replies by inklingTail. MEMDOORLLM_INKLING_TAIL=0
// reads the whole reply at every token, as before.
var inkTail = envvar.Getenv("MEMDOORLLM_INKLING_TAIL") != "0"

// inklingTail is chat.InklingReply of a reply's tokens as they come. The
// messages up to the last token that opens or ends one are read when it
// comes; the message still open is its body's tailDecoder. Read whole at
// every token, a reply's streaming grew with its length: at 32 streams on
// an RTX 5090 host, a step's sampling and commits went from 4.5 to 7.4 ms
// over the first 1,024 tokens (2026-11-29).
type inklingTail struct {
	m           chat.InklingMarks
	decode      func([]int32) string
	ids         []int32
	text, think string // the messages up to the last mark that opens or ends one
	kind        int32  // the open message's content mark, -1 for none
	inHeader    bool
	body        tailDecoder
}

func newInklingTail(m chat.InklingMarks, decode func([]int32) string) inklingTail {
	return inklingTail{m: m, decode: decode, kind: -1, body: tailDecoder{decode: decode}}
}

// add reads tok and gives the reply and the thinking so far.
func (t *inklingTail) add(tok int32) (text, reasoning string) {
	t.ids = append(t.ids, tok)
	switch {
	case tok == t.m.Model || tok == t.m.End:
		t.text, t.think = chat.InklingReply(t.ids, t.m, t.decode)
		t.kind, t.inHeader = -1, tok == t.m.Model
		t.body = tailDecoder{decode: t.decode}
	case tok == t.m.Thinking || tok == t.m.Text || tok == t.m.Call:
		t.kind, t.inHeader = tok, false
	case t.inHeader:
	default:
		t.body.add(tok)
	}
	switch t.kind {
	case t.m.Thinking:
		return t.text, t.think + t.body.text
	case t.m.Call: // a call is read when it ends
		return t.text, t.think
	}
	return t.text + t.body.text, t.think
}

// ModelType reports the loaded architecture (qwen2/qwen3/qwen3_5/llama/gemma2/inkling2_loop).
func (e *Engine) ModelType() string { return e.mtype }

// ModelDir is the snapshot directory this engine's model loaded from — the
// identity the KV-snapshot files are keyed by.
func (e *Engine) ModelDir() string { return e.modelDir }

// ExpertIOStats reports cumulative streamed-expert reads for MoE models:
// total bytes fetched and wall time blocked awaiting them. ok is false for
// dense models, which have no streamed experts.
func (e *Engine) ExpertIOStats() (bytes int64, dur time.Duration, ok bool) {
	if e.ink2 != nil && e.ink2.Cfg.StreamExperts {
		bytes, dur = e.ink2.ExpertIO()
		return bytes, dur, true
	}
	return 0, 0, false
}

// tokenText returns the decoded text of a single token via a table built once on
// first use. Grammar-constrained decoding vets many candidate tokens per step, so
// this must be an O(1) lookup rather than a per-candidate tokenizer (cgo) call.
func (e *Engine) tokenText(id int32) string {
	e.tokTableOnce.Do(func() {
		e.tokTable = make([]string, e.vocab)
		for i := 0; i < e.vocab; i++ {
			e.tokTable[i] = e.tok.Decode([]int32{int32(i)})
		}
	})
	if id < 0 || int(id) >= len(e.tokTable) {
		return ""
	}
	return e.tokTable[id]
}

// Chat generates a full reply for the conversation, on the main prefix-reusing
// session.
func (e *Engine) Chat(msgs []Message, opts Options) string {
	return e.chat(msgs, opts, nil, e.session)
}

// ChatStream generates a reply, calling onDelta for each incremental text chunk;
// it also returns the full reply.
func (e *Engine) ChatStream(msgs []Message, opts Options, onDelta func(string)) string {
	return e.chat(msgs, opts, onDelta, e.session)
}

// ChatUtil generates a reply on the throwaway utility session — for one-off
// calls (query reformulation, wiki ops) that must NOT pollute the agent
// session's KV prefix and break its cross-turn reuse.
func (e *Engine) ChatUtil(msgs []Message, opts Options) string {
	return e.chat(msgs, opts, nil, e.utilSession)
}

// sampleParams is a reply's sampling and its token budget, from opts: the
// repetition penalty, the tool-call grammar, onDelta and opts.OnToken on
// each committed token, the whitespace-runaway guard.
func (e *Engine) sampleParams(opts Options, onDelta func(string)) (qwen.SampleParams, int) {
	maxTok := opts.MaxTokens
	if maxTok <= 0 {
		maxTok = 512
	}
	topP := opts.TopP
	if topP <= 0 {
		topP = 1.0
	}
	penalty := repeatPenalty
	if opts.RepeatPenalty > 0 && !repeatPenaltySet {
		penalty = opts.RepeatPenalty
	}
	p := qwen.SampleParams{
		Temp: opts.Temp, TopP: topP, TopK: opts.TopK, Seed: opts.Seed, Stop: e.stopsFor(opts), Cancel: opts.Cancel, OnReused: opts.OnReused,
		// Repetition penalty is on by default so a local model can't lock into a
		// decode loop on free text (the classic "of of of" / echo-forever failure).
		// Tunable via env; 1.0 disables. Skipped automatically during grammar-
		// constrained tool calls (see sampleToken).
		// A request, or the model's own generation config, may name another.
		RepeatPenalty: penalty,
		RepeatLastN:   repeatLastN,
	}
	if e.ink != nil {
		// Inkling 2 writes a call as a message of its own, which the reply
		// reader turns into the <tool_call> block: the grammar of that block
		// would forbid what the model was trained to write.
		opts.ToolCallGrammar = false
	}
	if opts.ToolCallGrammar {
		// A fresh grammar per generation (it carries per-turn state). It decodes
		// candidate tokens via the O(1) token table (built once) and constrains the
		// tool-call JSON to be well-formed. ForceToolCall additionally requires the
		// turn to OPEN a call (the model can't drift into malformed free-text JSON).
		if opts.ForceToolCall {
			p.Grammar = grammar.NewToolCallForced(e.tokenText)
		} else {
			p.Grammar = grammar.NewToolCall(e.tokenText)
		}
	}

	e.withThinkBudget(&p, opts)

	if onDelta != nil || opts.OnReasoning != nil {
		var gen []int32
		var emitted, thought string
		tail := tailDecoder{decode: e.decodeReply}
		opened := e.opensThinking(opts)
		var ink inklingTail
		if e.ink != nil {
			ink = newInklingTail(*e.ink, e.tok.Decode)
		}
		p.OnToken = func(tok int32) {
			var full, thinking string
			if e.ink == nil {
				full, thinking = e.splitThinking(tail.add(tok), opened)
			} else if inkTail {
				full, thinking = ink.add(tok)
			} else {
				gen = append(gen, tok)
				full, thinking = e.reply(gen, opened)
			}
			if onDelta != nil && len(full) > len(emitted) {
				onDelta(full[len(emitted):])
				emitted = full
			}
			if opts.OnReasoning != nil && len(thinking) > len(thought) {
				opts.OnReasoning(thinking[len(thought):])
				thought = thinking
			}
		}
	}

	if opts.OnToken != nil {
		obs, prev := opts.OnToken, p.OnToken
		p.OnToken = func(tok int32) {
			obs(tok, e.tokenText(tok))
			if prev != nil {
				prev(tok)
			}
		}
	}

	if opts.ToolCallGrammar {
		// Whitespace-runaway guard: grammar-forced decoding on some models
		// (live: Qwen3-Coder-30B) emits a complete tool call and then endless
		// whitespace instead of the closing tag, burning the whole token budget
		// in silence. 16 consecutive whitespace-only tokens is pathological in
		// any real output — stop there. Free-text turns are unaffected (the
		// repetition penalty covers those).
		var wsRun int
		prevOnToken := p.OnToken
		p.OnToken = func(tok int32) {
			if strings.TrimSpace(e.tokenText(tok)) == "" {
				wsRun++
			} else {
				wsRun = 0
			}
			if prevOnToken != nil {
				prevOnToken(tok)
			}
		}
		prevCancel := p.Cancel
		p.Cancel = func() bool {
			return wsRun >= 16 || (prevCancel != nil && prevCancel())
		}
	}
	return p, maxTok
}

// windowlessBudget is a ToWindow reply's budget on a model whose config
// names no window: the server's default before ToWindow.
const windowlessBudget = 4096

// replyBudget is the reply's budget once the prompt is read: ToWindow (with no
// MaxTokens) takes what the prompt leaves of the window; a budget a client
// named is kept as it is. Either is held to what the device holds of one
// conversation, where a token budget is set. OnBudget is told the figure.
func (e *Engine) replyBudget(opts Options, maxTok, promptLen int) int {
	if opts.ToWindow && opts.MaxTokens <= 0 {
		maxTok = windowlessBudget
		if e.window > 0 {
			maxTok = max(e.window-promptLen, 1)
		}
		// A reply with no max_tokens is seated with the share of the plan
		// a slot has, not with the whole window: 8 streams on
		// Qwen4-35B-A3B hold 14,957 tokens between them less a reply's
		// states, where the window is 1,048,576 — one request took the
		// lot and the other seven waited (memdoorllm#516). The plan's
		// share is the token budget less every stream's states, the
		// prompt taking its part of it. A store that grows (elastic)
		// seats a reply by its cells instead, and is left alone.
		if tokenBudget > 0 && e.elastic == nil && parallel > 0 {
			if share := tokenBudget - parallel*stateTokens - promptLen; share >= 1 && maxTok > share {
				maxTok = share
			}
		}
	}
	// No reply is given more than the device holds of one conversation
	// alone (beginEncoded's count): past it the next step finds no room
	// and the engine fails. A Qwen4-35B-A3B reply with no max_tokens on an
	// RTX 3090 ran 93,696 tokens under a budget of 82,901 and ended in
	// "no room on the device for a batch of 2 results" (#515); it now
	// ends with finish_reason length.
	// A store that grows ends the reply itself, where the device is full
	// (pauseFor).
	if room := tokenBudget - stateTokens - promptLen; tokenBudget > 0 && e.elastic == nil && room >= 1 && maxTok > room {
		maxTok = room
	}
	if opts.OnBudget != nil {
		opts.OnBudget(maxTok)
	}
	return maxTok
}

// ContextLength is a model's window from its config.json: max_position_
// embeddings at the top, else in text_config (a multimodal checkpoint, Qwen3.5
// and Qwen3.8, keeps it there: read only at the top, the 27B listed no window
// and a client guessed 128k for a 262,144-token model). 0 when the file does
// not say.
func ContextLength(dir string) int {
	b, err := hfconfig.Read(dir)
	if err != nil {
		return 0
	}
	type window struct {
		MaxPositionEmbeddings int `json:"max_position_embeddings"`
		// Llama 4's query scale (Ministral 3's) past the original window,
		// which no attention here applies: the window served is that one.
		RopeScaling struct {
			Beta     float64 `json:"llama_4_scaling_beta"`
			Original int     `json:"original_max_position_embeddings"`
		} `json:"rope_scaling"`
	}
	var cfg struct {
		window
		TextConfig window `json:"text_config"`
	}
	_ = json.Unmarshal(b, &cfg)
	w := cfg.window
	if w.MaxPositionEmbeddings == 0 {
		w = cfg.TextConfig
	}
	if r := w.RopeScaling; r.Beta != 0 && r.Original > 0 && r.Original < w.MaxPositionEmbeddings {
		return r.Original
	}
	return w.MaxPositionEmbeddings
}

func (e *Engine) chat(msgs []Message, opts Options, onDelta func(string), sess *qwen.Session) string {
	ids := e.tok.Encode(e.prompt(msgs, opts))
	var images [][]byte
	for _, m := range msgs {
		images = append(images, m.Images...)
	}

	p, maxTok := e.sampleParams(opts, onDelta)
	maxTok = e.replyBudget(opts, maxTok, len(ids))

	out := e.generate(sess, ids, e.systemMark(msgs, opts, ids), images, maxTok, p)
	text, _ := e.reply(out, e.opensThinking(opts))
	return text
}

// systemMark is the token count of the prompt's leading system messages: the
// part every conversation with the same system prompt shares. The session
// marks there when it is first read, so the next conversation that starts
// with that system prompt reads only its own messages instead of the whole
// system prompt again (a cold 14.7K-token system prompt was 44 s to its first
// token on Qwen3.5-4B, MLX on an M4; a second conversation's first token was
// 0.19 s once it had a mark). The boundary is where the template's rendering
// of two different first user messages parts; it counts only if the prompt's
// own tokens start with the same ids, else 0 (no mark). It is the same
// rule as startFromShared on the slot path, and MEMDOORLLM_FORK_PREFIX=0
// turns both off.
func (e *Engine) systemMark(msgs []Message, opts Options, ids []int32) int {
	if !forkPrefix {
		return 0
	}
	n := 0
	for n < len(msgs) && msgs[n].Role == "system" {
		n++
	}
	if n == 0 || n == len(msgs) {
		return 0
	}
	render := func(user string) string {
		m := append(append([]Message{}, msgs[:n]...), Message{Role: "user", Content: user})
		return chat.ApplyTemplateEffort(e.mtype, m, opts.ReasoningEffort)
	}
	a, b := render("\x00a"), render("\x00b")
	k := 0
	for k < len(a) && k < len(b) && a[k] == b[k] {
		k++
	}
	head := e.tok.Encode(a[:k])
	if len(head) == 0 || len(head) >= len(ids)-1 {
		return 0
	}
	for i, t := range head {
		if ids[i] != t {
			return 0
		}
	}
	return len(head)
}

// generate prefills ids on sess and decodes the reply, under the compute
// lock; a panic (out of device memory) releases the lock with it.
func (e *Engine) generate(sess *qwen.Session, ids []int32, mark int, images [][]byte, maxTok int, p qwen.SampleParams) []int32 {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	if sess == e.session {
		sess.MarkAt = mark
	}
	if e.fixedRowsOn() && e.slots != nil && sess == e.session {
		e.settleSlots() // slot 0 decodes alone: every row back from the batch
	}
	if e.vision != nil {
		ids = e.see(sess, ids, images)
	}
	// Generate-nothing calls (KV warmup, MaxTokens<=1) always prefill chunked:
	// chunk=128 fetches each MoE layer's expert union once per chunk (~30%
	// faster prefill, measured 2.5 vs 1.9 tok/s cold on Qwen3-30B-A3B), and
	// the reason chunking is NOT the general default — it leaves the decode
	// slot cache unwarmed (0.10 tok/s decode measured after a from-scratch
	// chunked prefill) — cannot bite when nothing meaningful is decoded.
	// Dense models ignore PrefillChunk overrides above the global chunk size.
	var out []int32
	if maxTok <= 1 {
		withGenerateNothingChunking(sess, func() { out = sess.Generate(e.bk, ids, maxTok, p) })
	} else {
		out = sess.Generate(e.bk, ids, maxTok, p)
	}
	if e.vision != nil {
		// The next prompt read may be another session's, with no pictures.
		e.ink2.SetImages(nil, nil)
	}
	return out
}

// NumTokens returns the token count of text (for usage stats).
func (e *Engine) NumTokens(text string) int { return len(e.tok.Encode(text)) }

// SaveMainSession snapshots the main session's materialized KV prefix to path
// (a warmed prefix is deterministic in (model,
// prompt bytes) — recomputing it on a streamed-MoE model costs 20-60 min per
// restart; loading it costs seconds). Takes the compute lock: downloading
// cache tensors while a generation mutates them would serialize garbage.
// Returns the number of persisted prefix tokens.
func (e *Engine) SaveMainSession(path string) (int, error) {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	n := len(e.session.IDs)
	if err := e.session.Save(e.bk, path, e.modelID()); err != nil {
		return 0, err
	}
	if c := e.session.Caches[0].Len(); c < n {
		n = c
	}
	return n, nil
}

// LoadMainSession restores a SaveMainSession snapshot into the (fresh) main
// session. Safe to call only between Open and the first Chat. A stale or
// mismatched snapshot returns an error and leaves the session untouched —
// the caller just proceeds cold. Returns the number of restored prefix tokens.
func (e *Engine) LoadMainSession(path string) (int, error) {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	return e.session.Restore(e.bk, path, e.modelID())
}

// Close releases the tokenizer and backend.
// Close releases the tokenizer and backend. It first acquires the shared MLX
// compute lock so it never frees the backend out from under an in-flight
// mlx_eval (which segfaults). If a generation is still running — e.g. the HTTP
// drain timed out before the request finished — it skips the explicit free and
// lets process exit reclaim the GPU buffers: bounded and safe, rather than
// either blocking shutdown or crashing.
func (e *Engine) Close() {
	if !mlxComputeMu.TryLock() {
		return
	}
	defer mlxComputeMu.Unlock()
	if e.tok != nil {
		e.tok.Close()
	}
	if e.bk != nil {
		e.bk.Close()
	}
}

// streamExperts decides whether a model's experts stay on disk: when they
// would take more than 60% of the host's memory, which leaves too little
// for the rest of the model, its caches and the system (the 15.8 GB of
// Inkling 2 Mini on a 16 GB Mac swapped 10 GB and answered nothing in nine
// minutes). MEMDOORLLM_MOE_RESIDENT=1 keeps them on the device, MEMDOORLLM_MOE_STREAM=1
// on disk, whatever the host.
func streamExperts(expertBytes int64) bool {
	switch {
	case envvar.Getenv("MEMDOORLLM_MOE_RESIDENT") == "1":
		return false
	case envvar.Getenv("MEMDOORLLM_MOE_STREAM") == "1":
		return true
	}
	host, err := hostfit.Detect()
	if err != nil {
		return false
	}
	return expertBytes > int64(host.RAMGiB)<<30*6/10
}

// expertCacheBytes bounds the streamed experts kept on the device
// (MEMDOORLLM_MOE_CACHE_MB, as for the Qwen3 MoE store): three eighths of the
// host's memory by default. The cache and the file cache share that
// memory, and a miss is cheap only from the file cache. Measured on
// Inkling-2-Mini-4bit, a 16 GB Mac, one 71-step request: 30 s with no
// cache, 20 s at 1.5 GB, 26 s at 4 GB, 19 s at 6 GB, 17 s at 8 GB with
// 1 GB more swap.
func expertCacheBytes() int64 {
	if mb, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MOE_CACHE_MB")); mb > 0 {
		return int64(mb) << 20
	}
	host, err := hostfit.Detect()
	if err != nil {
		return 2500 << 20
	}
	return int64(host.RAMGiB) << 30 * 3 / 8
}

// visionState is a model's vision tower, loaded when the first image
// comes, and what each session's prompt last held.
type visionState struct {
	cfg   inkling2.VisionConfig
	st    *safetensors.File
	tower *inkling2.Vision
	// seen is, by session, the digests of the images of its last prompt.
	// Two prompts with the same tokens and other pictures share no prefix.
	seen map[*qwen.Session]string
}

// CheckImages says why the messages' images cannot be read by this model,
// nil when they can (or there are none).
func (e *Engine) CheckImages(msgs []Message) error {
	for _, m := range msgs {
		for i, img := range m.Images {
			if e.vision == nil {
				return fmt.Errorf("%s takes no images", e.mtype)
			}
			// A tower that does not load is said here, not found out as a
			// reply that has seen no picture.
			mlxComputeMu.Lock()
			e.drainSteps()
			err := e.loadTower()
			mlxComputeMu.Unlock()
			if err != nil {
				return fmt.Errorf("the vision tower does not load: %w", err)
			}
			if _, _, _, err := inkling2.PrepareImage(img, e.vision.cfg.Block()); err != nil {
				return fmt.Errorf("image %d of a %s message: %w", i+1, m.Role, err)
			}
		}
	}
	return nil
}

// see encodes the prompt's images and tells the model where they go: each
// image token of ids becomes one token for every block of its picture, and
// the model reads the picture's rows at those places. An image that cannot
// be read loses its token. The session forgets its prefix when the
// pictures before it changed. Called with the compute lock held.
func (e *Engine) see(sess *qwen.Session, ids []int32, images [][]byte) []int32 {
	v := e.vision
	key := ""
	for _, img := range images {
		key += fmt.Sprintf("%x.", sha256.Sum256(img))
	}
	if prev := v.seen[sess]; !strings.HasPrefix(key, prev) {
		sess.IDs = nil
	}
	v.seen[sess] = key
	if len(images) == 0 {
		e.ink2.SetImages(nil, nil)
		return ids
	}
	if err := e.loadTower(); err != nil {
		e.ink2.SetImages(nil, nil)
		return ids
	}
	out := make([]int32, 0, len(ids))
	var rows engine.Tensor
	var at []int
	next := 0
	for _, id := range ids {
		if id != v.cfg.ImageToken {
			out = append(out, id)
			continue
		}
		if next >= len(images) {
			continue
		}
		img := images[next]
		next++
		pixels, h, w, err := inkling2.PrepareImage(img, v.cfg.Block())
		if err != nil {
			continue
		}
		r, err := v.tower.Encode(pixels, h, w)
		if err != nil {
			continue
		}
		for i := 0; i < r.Shape()[0]; i++ {
			at = append(at, len(out))
			out = append(out, id)
		}
		if rows == nil {
			rows = r
		} else {
			rows = e.bk.Concat(rows, r, 0)
		}
	}
	if rows != nil {
		e.bk.Eval(rows)
	}
	e.ink2.SetImages(rows, at)
	return out
}

// loadTower loads the vision tower once. Called with the compute lock held.
func (e *Engine) loadTower() error {
	v := e.vision
	if v.tower != nil {
		return nil
	}
	tower, err := e.ink2.LoadVision(v.st, v.cfg)
	if err != nil {
		return err
	}
	if sw, ok := e.bk.(engine.Sweeper); ok {
		sw.PinAll() // the tower's weights, like the model's at the load
	}
	v.tower = tower
	return nil
}

// DraftStats is how the main session's draft head has done: the tokens it
// proposed and the ones the model kept. Zero without a draft head.
func (e *Engine) DraftStats() (drafted, accepted int) {
	return e.session.Drafted, e.session.Accepted
}
