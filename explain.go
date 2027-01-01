package llm

import (
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/inkling2"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Target is the machine a plan is made for: Devices NVIDIA GPUs of
// DeviceBytes each (0 devices: one), Streams replies decoded together (0:
// the default), conversations of Context tokens (0: plainStreamTokens), and
// over two GPUs the first Split layers on the first (0: as many on each,
// MEMDOORLLM_GGML_SPLIT).
type Target struct {
	DeviceBytes      int64
	Devices, Streams int
	Context, Split   int
	// Bandwidth is the bytes a second a device reads its memory at (an RTX
	// 5090: 1,792e9), 0 for no estimate: a plan's cost is counted from it.
	Bandwidth int64
	// Off is the fast paths turned off, as NAME=0 in the environment does:
	// a planner's hint, to see the plan without one.
	Off []string
	Limits
	// SLA is what the run must give its users: the plan is then chosen
	// from what was measured (PlanStats), or refused.
	SLA SLA
}

// Limits are what a run must give, a query's WHERE (#500): a plan that
// cannot hold one is refused before anything loads, with why.
type Limits struct {
	// Recorded: every decode step of a conversation of Context tokens is
	// recorded and replayed. A step computed as it comes gives the same
	// tokens many times slower and fails nothing (finding 434).
	Recorded bool
	// Fits: the streams' conversations of Context tokens fit, by the
	// plan's own counts: the token budget, the room beside the weights,
	// each device of several.
	Fits bool
}

// Plan is what memdoorllm decides for a model on a machine before it loads
// it, and what each decision was counted from: a database's EXPLAIN for a
// model on a card. It is made by the functions a model's opening calls
// (archFor, defaultStreams, tokenBudgetAt, fastPathsOver, affine8AsF16,
// qwen35.LayerSplit, qwen35.RecordsUnder), from the checkpoint's config and
// headers alone: no device, no weights read. What an opening learns only on
// the device (a described model's self-check, the memory in use after it)
// is named in Notes, not guessed.
type Plan struct {
	ModelType string
	// Arch names the architecture the defaults are keyed by; Described is
	// whether the forward comes from the checkpoint's description; Batched
	// whether conversations decode in one step.
	Arch               string
	Described, Batched bool

	// Devices is the GPUs the model is split over and DeviceEach one's
	// memory; Device is their sum, which the streams are counted from.
	// Checkpoint is the safetensors files' bytes; HostBytes the part of
	// them the device never holds; Reserve the working memory left beside
	// the weights and the caches.
	Devices                        int
	DeviceEach, Device             int64
	Checkpoint, HostBytes, Reserve int64
	// Repack is what the weights take on a GPU past the checkpoint's
	// bytes, once repacked (heldSize: an affine 4-bit weight as Q4_1).
	Repack int64

	// TokenBytes and StateBytes are the description's cache a token and
	// state a conversation (a delta net's, a convolution's tail), 0 where
	// the model has none or has no description.
	TokenBytes, StateBytes int64

	// Streams is the replies decoded together and StreamsSet whether the
	// caller gave them; Share is the device memory a stream was counted
	// at, and ByConfig whether that came from the model's config (true) or
	// from a share measured on another model of the architecture.
	Streams    int
	StreamsSet bool
	Share      int64
	ByConfig   bool

	// Context is the tokens a conversation is taken to hold; Cache is its
	// cache at that length with its state, by the config (0: not known).
	Context int
	Cache   int64

	// TokenBudget is the tokens the replies decoding together may hold, 0
	// for none; PoolBytes Inkling 2's budget in bytes, as the weights alone
	// leave it.
	TokenBudget int
	PoolBytes   int64

	// RecordBudget is the tokens of a conversation up to which its decode
	// step is recorded and replayed, 0 for any length (the indexers'
	// budget, qwen35.RecordsUnder).
	RecordBudget int
	// Rows is whether the model has compressed rows, RowKeys the keys a
	// row of a step then attends over whatever the conversation's length
	// (qwen35.RowKeys: the step is one forward, recorded). PromptChunk
	// is the tokens of a prompt a forward reads at Context in the
	// room the streams leave (qwen35.RowsChunk; 0: not one), PromptBytes
	// its scores' working memory and PromptMost that of the engine's own
	// chunk (promptRowsTokens), which a model without rows reads.
	Rows                    bool
	RowKeys                 int
	PromptChunk             int
	PromptBytes, PromptMost int64
	// PicksOnDevice is whether rows past that budget pick their keys on the
	// device and so stay in the recorded step (MEMDOORLLM_GGML_INDEX_MASK,
	// qwen35.RowsPastBudget; #499).
	PicksOnDevice bool

	// Experts is the experts a layer routes among, Routed those a token
	// takes, ExpertBytes their weights; 0 for a model with none (or
	// ExpertBytes for one with no description).
	Experts, Routed int
	ExpertBytes     int64

	// OtherBytes is the weights outside the text stack (a vision tower),
	// which no device holds: a part of HostBytes.
	OtherBytes int64

	// Layout is what each device holds, over several; BestSplit the layers
	// on the first of two that even out what the two hold (BestHeld), 0
	// when the plan's split is it or the devices are not two.
	Layout    []DevicePlan
	BestSplit int
	BestHeld  [2]int64

	// FastPaths are the fast paths on by default, name=value, sorted.
	FastPaths []string

	// Affine8More is what the 8-bit weights take more as f16, 0 with none;
	// Affine8F16 whether they are kept so.
	Affine8More int64
	Affine8F16  bool

	// Notes are what the plan cannot say before the device, and where two
	// of its own counts disagree.
	Notes []string

	// StepBytes is the bytes a decode step of the plan's streams reads at
	// the least: the weights, of the experts only those the rows can route
	// to, and each conversation's cache. Ceiling is the tokens a second a
	// device of Target.Bandwidth then gives at the most, 0 with none given:
	// the plan's cost as a planner estimates one, to set a run against
	// (AGENTS.md rule 5).
	StepBytes int64
	Ceiling   float64

	// Refused is each limit asked for that the plan cannot hold, with why;
	// none: the plan passes. Passing is the most streams that pass every
	// limit when these do not, 0 when none do.
	Refused []string
	Passing int

	// Mem is the memory model the streams and the budget are counted from:
	// fitted to this checkpoint's loads on these cards (Mem.Points of
	// them), else the constants of defaults.go, with MemWhy saying why no
	// fit. Choices is each parameter's value, by the statistics or main's;
	// TodoPoints and TodoCells what ANALYZE has still to measure.
	Mem    MemModel
	MemWhy string
	// StreamsBy is what the streams were counted from: "asked", "the
	// constants", "the measured memory model" or "the SLA's cells".
	StreamsBy  string
	Choices    []ParamChoice
	TodoPoints int
	TodoCells  []string
}

// Env is what the plan sets that main does not: the streams and the budget
// of a measured memory model, and each parameter the statistics chose
// another value for, as NAME=value, sorted.
func (p Plan) Env() []string {
	var env []string
	if p.StreamsBy == byMemory || p.StreamsBy == bySLA {
		env = append(env, fmt.Sprintf("MEMDOORLLM_PARALLEL=%d", p.Streams))
		if p.Mem.Points > 0 && p.TokenBudget > 0 {
			env = append(env, fmt.Sprintf("MEMDOORLLM_TOKEN_BUDGET=%d", p.TokenBudget))
		}
	}
	for _, c := range p.Choices {
		if c.Chosen != c.Default {
			env = append(env, c.Env+"="+c.Chosen)
		}
	}
	sort.Strings(env)
	return env
}

// DevicePlan is what one device of several holds: the layers First to Last,
// their weights (the embedding with the first layer; the final norm, the
// head and what no layer owns with the last), and their part of a
// conversation's cache a token and of its state.
type DevicePlan struct {
	First, Last            int
	Weights                int64
	TokenBytes, StateBytes int64
}

// conversation is the bytes of a conversation of context tokens the device
// holds; held its weights and streams such conversations.
func (d DevicePlan) conversation(context int) int64 {
	return d.TokenBytes*int64(context) + d.StateBytes
}

func (d DevicePlan) held(streams, context int) int64 {
	return d.Weights + int64(streams)*d.conversation(context)
}

// Weights is the bytes of the checkpoint the devices hold.
func (p Plan) Weights() int64 { return p.Checkpoint + p.Repack - p.HostBytes }

// Room is the device memory left beside the weights and the reserve.
func (p Plan) Room() int64 { return p.Device - p.Weights() - p.Reserve }

// layerWeights is a described model's weights by where a split puts them:
// the embedding's, each layer's, and the tail's (the final norm, the head,
// what no layer owns), with the experts' among them; the tables read on the
// host left out. A tensor is its layer's when it lies under one of the
// layer's blocks, or under the layer's own prefix.
type layerWeights struct {
	embed, tail, experts int64
	layers               []int64
	// other is the weights outside the text stack (a vision tower), which no
	// device holds.
	other int64
}

func weightsByLayer(d blocks.Model, st *safetensors.File, cfg qwen.Config) layerWeights {
	type owner struct {
		prefix string
		layer  int // -1: the embedding
		expert bool
	}
	owners := []owner{{d.Prefix + d.Embed.Path, -1, false}}
	for i := range d.Layers {
		bs := d.LayerBlocks(i)
		for _, b := range bs {
			owners = append(owners, owner{d.Prefix + b.Path, i, b.Kind == blocks.RoutedExperts})
		}
		if root := layerRoot(bs); root != "" {
			owners = append(owners, owner{d.Prefix + root, i, false})
		}
	}
	// The longest prefix first: a block's before its layer's.
	sort.SliceStable(owners, func(i, j int) bool { return len(owners[i].prefix) > len(owners[j].prefix) })
	_, _, host := notOnDevice(st, d)
	w := layerWeights{layers: make([]int64, len(d.Layers))}
names:
	for _, name := range st.Names() {
		for _, h := range host {
			if strings.HasPrefix(name, h) {
				continue names
			}
		}
		n := heldSize(st, cfg, name)
		for _, o := range owners {
			if name != o.prefix && !strings.HasPrefix(name, o.prefix+".") {
				continue
			}
			if o.expert {
				w.experts += n
			}
			if o.layer < 0 {
				w.embed += n
			} else {
				w.layers[o.layer] += n
			}
			continue names
		}
		w.tail += n
	}
	return w
}

// layerRoot is the prefix a layer's blocks share when it ends in the
// layer's number ("model.layers.7"), "" otherwise: a layer whose blocks
// come from two of the checkpoint's (Nemotron-H's) has none.
func layerRoot(bs []blocks.Block) string {
	if len(bs) == 0 {
		return ""
	}
	root := bs[0].Path
	for _, b := range bs[1:] {
		for !strings.HasPrefix(b.Path+".", root+".") {
			i := strings.LastIndex(root, ".")
			if i < 0 {
				return ""
			}
			root = root[:i]
		}
	}
	last := root[strings.LastIndex(root, ".")+1:]
	if last == "" || strings.Trim(last, "0123456789") != "" {
		return ""
	}
	return root
}

// over is the layers' weights and caches as place puts them on devs devices.
func (w layerWeights) over(d blocks.Model, place []int, devs int) []DevicePlan {
	out := make([]DevicePlan, devs)
	for i := range out {
		out[i].First, out[i].Last = -1, -1
	}
	for i, dev := range place {
		o := &out[dev]
		if o.First < 0 {
			o.First = i
		}
		o.Last = i
		o.Weights += w.layers[i]
		o.TokenBytes += d.LayerTokenBytes(i)
		o.StateBytes += d.LayerStateBytes(i)
	}
	out[0].Weights += w.embed
	out[devs-1].Weights += w.tail
	return out
}

// bestSplit is the layers on the first of two devices that leave the less
// on the fuller one, of their weights and streams conversations of context
// tokens, and what the two then hold. A layer stays with the layer whose
// compressed rows or picks it reads (splitKeeps): 0 when no cut does.
func (w layerWeights) bestSplit(d blocks.Model, streams, context int) (int, [2]int64) {
	best, held := 0, [2]int64{}
	for k := 1; k < len(w.layers); k++ {
		if !splitKeeps(d, k) {
			continue
		}
		lay := w.over(d, qwen35.LayerSplit(len(w.layers), 2, k), 2)
		h := [2]int64{lay[0].held(streams, context), lay[1].held(streams, context)}
		if best == 0 || max(h[0], h[1]) < max(held[0], held[1]) {
			best, held = k, h
		}
	}
	return best, held
}

// splitKeeps reports whether the first k layers on one device leave every
// layer on the device of the layer whose compressed rows and picks it
// reads: those are views of that layer's caches, read where they lie.
// DeepSeek V4.1 Flash's layers 20 to 39 read layer 20's rows: cut at 22
// the load ended at "a view read from device 0 on device 1" (2027-01-01).
func splitKeeps(d blocks.Model, k int) bool {
	for i := k; i < len(d.Layers); i++ {
		l := d.Layers[i]
		if l.Ratio == 0 {
			continue
		}
		if (l.RowsFrom >= 0 && l.RowsFrom < k) || (l.PickFrom >= 0 && l.PickFrom < k) {
			return false
		}
	}
	return true
}

// analyzeSaid is Analyze of every load, said first: Explain's, with no
// statistics of the checkpoint on the card.
func analyzeSaid(modelDir, why string) (PlanStats, error) {
	fmt.Fprintf(os.Stderr, "memdoorllm explain: no statistics of this checkpoint on this card (%s): analyzing it\n", why)
	return Analyze(modelDir, nil, os.Stderr)
}

// Explain is the plan for the model in modelDir on t, with nothing set in
// the environment.
func Explain(modelDir string, t Target) (Plan, error) {
	modelDir, err := ggufOf(modelDir)
	if err != nil {
		return Plan{}, err
	}
	if strings.HasSuffix(modelDir, ".gguf") {
		return explainGGUF(modelDir, t)
	}
	var cfg qwen.Config
	if inkling2.Handles(inkling2.ModelType(modelDir)) {
		ink, err := inkling2.LoadConfig(modelDir)
		if err != nil {
			return Plan{}, err
		}
		cfg = qwen.Config{ModelType: ink.ModelType, Vocab: ink.UnpaddedVocab, EosTokens: ink.EosTokens, NumExperts: ink.Experts, TopK: ink.TopK}
	} else if cfg, err = qwen.LoadConfig(modelDir); err != nil {
		return Plan{}, err
	}
	onDescription := onDescription(cfg.ModelType)
	var desc blocks.Model
	if onDescription {
		if desc, err = describe(modelDir, &cfg); err != nil {
			return Plan{}, err
		}
	}
	st, err := safetensors.OpenModel(modelDir)
	if err != nil {
		return Plan{}, err
	}
	defer st.Close()
	if cfg, err = qwen.WidenBits(st, cfg, qwen35.HostTables(desc)); err != nil { // as the opening on a GPU does
		return Plan{}, err
	}
	in := planIn{Target: t, checkpoint: weightBytes(modelDir), described: onDescription}
	var host []string
	if onDescription {
		in.desc = &desc
		in.state = desc.StateBytes()
		w := weightsByLayer(desc, st, cfg)
		in.weights = &w
		in.hostBytes, w.other, host = notOnDevice(st, desc)
		if desc.Indexer != nil {
			in.recordBudget = desc.Indexer.Budget
		}
	}
	// What the device holds past the checkpoint's bytes, as the opening
	// counts it (deviceWeightBytes).
	in.repack = repackBytes(st, cfg, host)
	a := archFor(cfg, desc, onDescription)
	stats := LoadPlanStats(modelDir, int64(max(t.Devices, 1))*t.DeviceBytes, t.Devices)
	// Each variable from statistics, as a database plans from what its
	// ANALYZE measured: with none of this checkpoint on the card, the
	// planner measures them (Analyze, on this machine's GPUs) and plans for
	// the devices it measured. Where it cannot (not on that card), or
	// where none model the memory (Inkling 2's pool), a variable takes its
	// default (defaults.go), and the plan says which (StreamsBy, MemWhy).
	if _, why, fitted := stats.MemModel(a.tokenBytes, max(in.state, a.stateBytes)); !fitted && !a.relAttn && a.tokenBytes > 0 && !analyzing.Load() {
		if hostShared() {
			// Its loads would take a Mac's memory from its other programs.
			in.unmeasured = fmt.Sprintf("not measured on %d device(s) of %.1f GB (%s): the defaults; memdoorllm analyze run measures it, holding up to the device's memory while it runs", max(t.Devices, 1), float64(t.DeviceBytes)/1e9, why)
		} else if measured, err := analyzeSaid(modelDir, why); err != nil {
			in.unmeasured = fmt.Sprintf("not measured on %d device(s) of %.1f GB, and not measurable here (%v): the defaults; memdoorllm analyze run on that card", max(t.Devices, 1), float64(t.DeviceBytes)/1e9, err)
		} else {
			stats = measured
			in.Devices = max(stats.Devices, 1)
			in.DeviceBytes = stats.DeviceBytes / int64(in.Devices)
		}
	}
	in.stats = &stats
	if in.Bandwidth == 0 {
		in.Bandwidth = stats.Bandwidth // as ANALYZE measured it on the card
	}
	p := planWithin(a, cfg, in)
	p.Affine8More, p.Affine8F16 = affine8AsF16(affine8Values(st, cfg), p.Device, p.Weights())
	return p, nil
}

// mixersOf is the kinds of d's mixers and feed-forward blocks, each named
// once in the order the layers have them.
func mixersOf(d blocks.Model) string {
	var kinds []string
	for _, l := range d.Layers {
		for _, k := range []string{string(l.Mixer.Kind), string(l.FFN.Kind)} {
			if k != "" && !contains(kinds, k) {
				kinds = append(kinds, k)
			}
		}
	}
	return strings.Join(kinds, ", ")
}

// explainGGUF is Explain for the model a GGUF holds, from its description
// (qwen35.DescribeGGUF) and the statistics kept of it (Analyze, which opens
// it as a server does). It measures none itself.
func explainGGUF(path string, t Target) (Plan, error) {
	desc, cfg, st, err := qwen35.DescribeGGUF(path)
	if err != nil {
		return Plan{}, err
	}
	defer st.Close()
	in := planIn{Target: t, described: true, desc: &desc, state: desc.StateBytes()}
	in.checkpoint = tensorBytes(st)
	w := weightsByLayer(desc, st, cfg)
	in.weights = &w
	in.hostBytes, w.other, _ = notOnDevice(st, desc)
	if desc.Indexer != nil {
		in.recordBudget = desc.Indexer.Budget
	}
	// The statistics kept of this file on this card, when there are any;
	// none is measured here (memdoorllm analyze run does, on the card).
	a := archFor(cfg, desc, true)
	stats := LoadPlanStats(path, int64(max(t.Devices, 1))*t.DeviceBytes, t.Devices)
	if _, why, fitted := stats.MemModel(a.tokenBytes, max(in.state, a.stateBytes)); !fitted {
		in.unmeasured = fmt.Sprintf("not measured on %d device(s) of %.1f GB (%s): the defaults; memdoorllm analyze run measures it on that card", max(t.Devices, 1), float64(t.DeviceBytes)/1e9, why)
	}
	in.stats = &stats
	if in.Bandwidth == 0 {
		in.Bandwidth = stats.Bandwidth
	}
	return planWithin(a, cfg, in), nil
}

// tensorBytes is the bytes of every tensor of st as it stores them.
func tensorBytes(st *safetensors.File) int64 {
	var n int64
	for _, name := range st.Names() {
		n += st.Size(name)
	}
	return n
}

// planIn is what planFor reads beside the architecture and the config: the
// target, the checkpoint's bytes and those of it the device never holds,
// the bytes a conversation holds whatever its length, the indexers' budget,
// and for a described model its description and its weights by layer.
type planIn struct {
	Target
	checkpoint, hostBytes, state int64
	repack                       int64 // repackBytes
	recordBudget                 int
	// unmeasured says why the statistics are missing and could not be
	// measured here: the plan is the defaults'.
	unmeasured string
	described  bool
	desc       *blocks.Model
	weights    *layerWeights
	stats      *PlanStats
}

// planFor is the plan of a model of architecture a and config cfg: Explain
// without its files.
func planFor(a arch, cfg qwen.Config, in planIn) Plan {
	context := in.Context
	if context <= 0 {
		context = plainStreamTokens
	}
	p := Plan{
		ModelType: cfg.ModelType, Arch: a.name(), Described: in.described,
		Batched:    a.hyper || a.deltaNet || a.relAttn || a.plain,
		DeviceEach: in.DeviceBytes, Devices: max(in.Devices, 1),
		Checkpoint: in.checkpoint, HostBytes: in.hostBytes, Repack: in.repack,
		Reserve: a.reserve(), TokenBytes: a.tokenBytes, StateBytes: max(in.state, a.stateBytes), Context: context,
		RecordBudget: in.recordBudget, Experts: cfg.NumExperts, Routed: cfg.TopK,
	}
	var notes []string
	// Only a model on its description is split by layers (qwen35.LoadDescribed).
	if p.Devices > 1 && (in.desc == nil || in.weights == nil || a.relAttn) {
		notes = append(notes, fmt.Sprintf("%d devices asked: this model's forward is not split over devices (a described model's is, by layers): the plan is for one", p.Devices))
		p.Devices = 1
	}
	p.Device = int64(p.Devices) * p.DeviceEach
	weights := p.Weights()

	// The streams, as resolveStreams counts them.
	p.Streams, p.StreamsSet = in.Streams, in.Streams > 0
	if !p.StreamsSet {
		p.Streams = max(1, defaultStreams(a, p.Device, weights))
	}
	switch {
	case a.plain:
		p.Share, p.ByConfig = a.tokenBytes*plainStreamTokens+heldState(a.stateBytes), true
	default:
		p.Share = streamBytes[a.kind()]
	}

	// A conversation's cache by the config, where the config says it.
	if a.tokenBytes > 0 {
		p.Cache = a.tokenBytes*int64(context) + p.StateBytes
	}

	// A prompt's chunk over compressed rows: its scores grow with the
	// chunk times the context, so the chunk is the one the room allows.
	if in.desc != nil && in.desc.Rows != nil {
		p.Rows, p.RowKeys = true, qwen35.RowKeys(*in.desc)
		p.Arch = mixersOf(*in.desc) + " on streams, compressed rows picked by an indexer"
		notes = append(notes, "the streams' share and the fast paths are those measured for models on streams, on Qwen4 (defaults.go): none was measured on a model with compressed rows")
		room := max(0, p.Device-weights-p.Reserve-int64(p.Streams)*p.Cache)
		p.PromptChunk = qwen35.RowsChunk(*in.desc, cfg.NHeads, promptRowsTokens, context, room)
		p.PromptBytes = qwen35.RowsPromptBytes(*in.desc, cfg.NHeads, p.PromptChunk, context)
		p.PromptMost = qwen35.RowsPromptBytes(*in.desc, cfg.NHeads, promptRowsTokens, context)
	}

	// The budget, as resolveTokenBudget, resolveHyperBudget and
	// resolvePoolBudget count it.
	switch {
	case a.hyper:
		p.TokenBudget = tokenBudgetFor(a.tokenBytes, p.Device, weights, int64(workingBytes))
	case a.relAttn:
		p.PoolBytes = max(0, p.Device-weights-int64(workingBytes))
	default:
		p.TokenBudget = tokenBudgetAt(a, cfg, p.Device, in.checkpoint, p.Streams)
	}

	// The statistics, where this checkpoint was measured on these cards:
	// one memory model gives the streams and the budget, where the
	// constants count them two ways.
	p.Mem = constantsModel(a, weights)
	p.StreamsBy = "the constants"
	if p.StreamsSet {
		p.StreamsBy = "asked"
	}
	p.MemWhy = "not measured on these cards"
	if in.unmeasured != "" {
		p.MemWhy = in.unmeasured
	}
	if in.stats != nil && !a.relAttn {
		if m, why, ok := in.stats.MemModel(a.tokenBytes, p.StateBytes); ok {
			p.Mem, p.MemWhy = m, ""
			// The reserve as measured: what the device held loaded past
			// the weights, the working memory and the fit's margin, in
			// place of the constant (Room is then the model's room).
			p.Reserve = m.Base - weights + m.Working + m.Margin
			if !p.StreamsSet {
				p.Streams, p.StreamsBy = m.streams(p.Device, a.tokenBytes, p.StateBytes, context), byMemory
			}
			p.TokenBudget = m.tokenBudget(p.Device, a.tokenBytes, p.StateBytes, p.Streams)
		} else if len(in.stats.Points) > 0 {
			p.MemWhy = why
		}
	}
	if in.weights != nil {
		p.ExpertBytes, p.OtherBytes = in.weights.experts, in.weights.other
	}
	if p.Devices > 1 {
		n := len(in.weights.layers)
		if in.Split == 0 && p.Devices == 2 && n > 1 {
			// As a load splits them with no flag (qwen35.SplitFirst).
			in.Split, _ = in.weights.bestSplit(*in.desc, 1, 2048)
		}
		p.Layout = in.weights.over(*in.desc, qwen35.LayerSplit(n, p.Devices, in.Split), p.Devices)
		if p.Devices == 2 && n > 1 {
			k, held := in.weights.bestSplit(*in.desc, p.Streams, context)
			now := max(p.Layout[0].held(p.Streams, context), p.Layout[1].held(p.Streams, context))
			// A layer or two's worth is not a reason to set a flag.
			if k != p.Layout[0].Last+1 && float64(max(held[0], held[1])) < 0.95*float64(now) {
				p.BestSplit, p.BestHeld = k, held
			}
		}
	}

	on := fastPathsOver(true, a, p.Streams, p.Devices)
	for _, k := range in.Off {
		delete(on, k)
	}
	for k, v := range on {
		p.FastPaths = append(p.FastPaths, k+"="+v)
	}
	sort.Strings(p.FastPaths)
	p.PicksOnDevice = on[indexMaskEnv] == "1"

	p.StepBytes = p.Weights() + int64(p.Streams)*p.Cache
	if p.Experts > 0 && p.Routed > 0 {
		p.StepBytes -= p.ExpertBytes - p.ExpertBytes*int64(p.expertsRead())/int64(p.Experts)
	}
	if in.Bandwidth > 0 && p.StepBytes > 0 {
		// Over several devices the layers run one device after another.
		p.Ceiling = float64(p.Streams) * float64(in.Bandwidth) / float64(p.StepBytes)
	}

	if in.stats != nil {
		p.plan(a, *in.stats, in.SLA)
	}
	p.Notes = append(notes, p.notes(a)...)
	return p
}

// plan takes each parameter's value from the statistics: with an SLA the
// fastest measured value that holds it, and the most streams that do
// (refusing where none does); with none, a value that replaces main's by
// rule 9 (planParam.choose).
func (p *Plan) plan(a arch, stats PlanStats, sla SLA) {
	defer func() { p.TodoPoints, p.TodoCells = stats.Todo(a, p.Streams, p.Devices, p.StateBytes) }()
	if !sla.Asked() {
		p.Choices = stats.Choices(a, p.Streams, p.Devices)
		return
	}
	if sla.Load == "" {
		sla.Load = "burst"
	}
	// Main's settings first: the most streams that held the SLA.
	n, _, why := stats.streamsFor(sla, p.Context)
	switch {
	case n > 0 && !p.StreamsSet:
		p.Streams, p.StreamsBy = n, bySLA
	case n > 0 && p.Streams > n:
		p.Refused = append(p.Refused, fmt.Sprintf("SLA: %d streams asked, %d is the most measured holding it", p.Streams, n))
		p.Passing = n
	}
	// Then each parameter: a value that held it where main's did not is
	// the plan's. Each value was measured with the others at main's, so
	// two of them together are not a measurement.
	fixed := 0
	for _, par := range planParams {
		if !par.Valid(a, p.Streams, p.Devices) {
			continue
		}
		c, ok := par.meet(par.Default(a, p.Streams), stats.Cells, sla)
		if ok && c.Chosen != c.Default && (fixed == 0 || c.Streams < fixed) {
			fixed = c.Streams
		}
		p.Choices = append(p.Choices, c)
	}
	switch {
	case n > 0:
	case fixed == 0:
		p.Refused = append(p.Refused, "SLA: "+why+"; no parameter's value measured holds it either")
	case !p.StreamsSet:
		// Promised at the streams it was measured at, no more.
		p.Streams, p.StreamsBy = fixed, bySLA
	case p.Streams > fixed:
		p.Refused = append(p.Refused, fmt.Sprintf("SLA: %d streams asked, %d is the most measured holding it", p.Streams, fixed))
		p.Passing = fixed
	}
}

const (
	byMemory = "the measured memory model"
	bySLA    = "the SLA's cells"
)

// name is the architecture in words.
func (a arch) name() string {
	switch {
	case a.hyper:
		return "delta net and indexed attention on streams, routed experts"
	case a.relAttn:
		return "relative attention over sliding windows, routed experts"
	case a.deltaNet:
		return "gated delta net and full attention"
	case a.plain && a.stateBytes > 0:
		return "plain (attention and recurrent layers, from its description)"
	case a.plain:
		return "plain (attention and MLP, from its description)"
	}
	return "a family's own forward, one conversation at a time"
}

// Recorded is whether the decode step of conversations of Context tokens is
// recorded and replayed, by the model's own rule.
func (p Plan) Recorded() bool {
	return p.Batched && (p.PicksOnDevice || qwen35.RecordsUnder(p.RecordBudget, []int{p.Context - 1}))
}

// indexMaskEnv is the fast path that keeps rows past the indexers' budget
// in the recorded step.
const indexMaskEnv = "MEMDOORLLM_GGML_INDEX_MASK"

// expertsRead is the experts of a layer a step of the plan's streams reads
// at most: one for each route, and no more than there are.
func (p Plan) expertsRead() int { return min(p.Experts, p.Streams*p.Routed) }

// pastShare is a note when the model's conversation holds more than the
// share its default streams were counted at: the share is a stream's part of
// a peak measured at short prompts (caches, their copies while rows stack,
// results), so the default's streams of that length do not fit. Not a
// refusal of --fits: it holds at every stream count, and the counts of
// unfit say how many do fit.
func (p Plan) pastShare() []string {
	if p.ByConfig || p.Share <= 0 || p.Cache <= p.Share {
		return nil
	}
	return []string{fmt.Sprintf("a stream is counted at %s, a share measured on another model of this architecture; this model's conversation of %d tokens holds %s by its config, more than the share: %d streams of that length do not fit", gb(p.Share), p.Context, gb(p.Cache), p.Streams)}
}

// streamBytes is a conversation of the plan's context: as the measured
// memory model counts it (its copies of the state and the cache), else
// once by the config.
func (p Plan) streamBytes() int64 {
	if p.MemWhy == "" && p.Mem.Points > 0 {
		return p.Mem.stream(p.TokenBytes, p.StateBytes, p.Context)
	}
	return p.Cache
}

// unfit is each of the plan's counts its streams' conversations pass.
func (p Plan) unfit() []string {
	var n []string
	if p.TokenBudget > 0 {
		if want := p.Streams * p.Context; want > p.TokenBudget {
			n = append(n, fmt.Sprintf("%d streams of %d tokens are %d tokens, past the budget of %d: %d conversations of that length decode together, the others wait for a reply to end", p.Streams, p.Context, want, p.TokenBudget, p.TokenBudget/p.Context))
		}
	}
	if per := p.streamBytes(); per > 0 {
		if all := int64(p.Streams) * per; all > p.Room() {
			n = append(n, fmt.Sprintf("%d conversations of %d tokens hold %s of caches, past the %s left beside the weights and the reserve", p.Streams, p.Context, gb(all), gb(p.Room())))
		}
	}
	for i, d := range p.Layout {
		// The streams are counted from the devices' sum; a layer's caches
		// lie with the layer.
		if h := d.held(p.Streams, p.Context); h > p.DeviceEach {
			n = append(n, fmt.Sprintf("device %d holds %s of weights and %s of %d conversations' caches, past its %s: the streams are counted from the devices' sum, not from each", i, gb(d.Weights), gb(h-d.Weights), p.Streams, gb(p.DeviceEach)))
		}
	}
	return n
}

// refusals is each of the limits the plan cannot hold, with why.
func (p Plan) refusals(l Limits) []string {
	var r []string
	if p.Device <= p.Weights() {
		return []string{fmt.Sprintf("the weights (%s) do not fit the device (%s)", gb(p.Weights()), gb(p.Device))}
	}
	if l.Recorded && !p.Recorded() {
		if p.Batched {
			r = append(r, fmt.Sprintf("recorded: a conversation of %d tokens is past the indexers' budget of %d, its decode step is computed as it comes (%s is off)", p.Context, p.RecordBudget, indexMaskEnv))
		} else {
			r = append(r, "recorded: this model decodes one conversation at a time, with no batched step to record")
		}
	}
	if l.Fits {
		for _, u := range p.unfit() {
			r = append(r, "fits: "+u)
		}
	}
	return r
}

// planWithin is planFor held to the target's limits: the plan, what it
// refuses, and the most streams that pass. With no streams asked for, the
// plan is the one of the most streams that pass, when the default's do not.
func planWithin(a arch, cfg qwen.Config, in planIn) Plan {
	p := planFor(a, cfg, in)
	sla := p.Refused // what the statistics refuse, whatever the streams
	if p.Refused = append(p.refusals(in.Limits), sla...); len(p.Refused) == len(sla) {
		return p
	}
	try := in
	for try.Streams = p.Streams - 1; try.Streams >= 1; try.Streams-- {
		q := planFor(a, cfg, try)
		if len(q.refusals(in.Limits)) > 0 {
			continue
		}
		if p.StreamsSet {
			p.Passing = q.Streams
			return p
		}
		q.StreamsSet, q.Passing = false, q.Streams
		q.Notes = append([]string{fmt.Sprintf("the default of %d streams does not hold the limits (%s): %d streams is the most that do", p.Streams, p.Refused[0], q.Streams)}, q.Notes...)
		return q
	}
	return p
}

// notes is where the plan's own counts disagree, and what only the device
// tells.
func (p Plan) notes(a arch) []string {
	var n []string
	if p.Device <= p.Weights() {
		return []string{fmt.Sprintf("the weights (%s) do not fit the device (%s)", gb(p.Weights()), gb(p.Device))}
	}
	if p.Rows {
		switch {
		case p.PromptChunk == 0:
			n = append(n, fmt.Sprintf("no room for a prompt: one token read at %d tokens of context takes more than the streams leave", p.Context))
		case p.PromptChunk < promptRowsTokens:
			n = append(n, fmt.Sprintf("a prompt is read %d tokens a forward, not %d: at %d tokens of context %d would take %s of scores over the compressed rows (a query's scores of every slot are held: qwen35.RowScores)", p.PromptChunk, promptRowsTokens, p.Context, promptRowsTokens, gb(p.PromptMost)))
		}
	} else if p.Batched && !p.Recorded() {
		n = append(n, fmt.Sprintf("a conversation of %d tokens is past the indexers' budget of %d: its decode step is not recorded, and each row of the batch is computed on its own (qwen35.RecordsAt; %s=1 keeps it recorded)", p.Context, p.RecordBudget, indexMaskEnv))
	}
	n = append(n, p.pastShare()...)
	n = append(n, p.unfit()...)
	if p.BestSplit > 0 {
		n = append(n, fmt.Sprintf("the first %d layers on the first device would leave the two holding %s and %s (MEMDOORLLM_GGML_SPLIT=%d)", p.BestSplit, gb(p.BestHeld[0]), gb(p.BestHeld[1]), p.BestSplit))
	}
	if p.Devices > 1 {
		n = append(n, "over several devices no generated kernel runs (a compiled kernel is loaded for one device, ggml jitOn): ggml's own run every site")
	}
	switch {
	case a.hyper:
		n = append(n, "the streams and the budget are counted again after the self-check, from the memory in use then (recountStreams): fewer if it holds more than the weights")
	case a.plain:
		n = append(n, "the reserve is measured by the self-check when the model opens (measuredWorking), and the streams and the budget are counted again with it: this plan takes the default reserve")
	case a.relAttn:
		n = append(n, "the pools' budget is read once the weights are on the device (resolvePoolBudget): this plan takes the weights alone in use")
	}
	if p.Streams == 1 && !p.StreamsSet {
		n = append(n, "one stream: this architecture has no measured batching on a GPU, or the device has no room for a second")
	}
	return n
}

// gb is n bytes in GB, as an opening prints them.
func gb(n int64) string {
	if n < 1e9 {
		return fmt.Sprintf("%.1f MB", float64(n)/1e6)
	}
	return fmt.Sprintf("%.2f GB", float64(n)/1e9)
}

// String is the plan as memdoorllm explain prints it.
func (p Plan) String() string {
	var b strings.Builder
	row := func(k, v string) { fmt.Fprintf(&b, "%-22s %s\n", k, v) }
	row("model type", p.ModelType)
	row("architecture", p.Arch)
	if p.Devices > 1 {
		row("devices", fmt.Sprintf("%d of %s, %s together", p.Devices, gb(p.DeviceEach), gb(p.Device)))
	} else {
		row("device", gb(p.Device))
	}
	if p.HostBytes > 0 {
		row("weights", fmt.Sprintf("%s on the device (%s of the checkpoint stay on the host)", gb(p.Weights()), gb(p.HostBytes)))
		if p.Repack != 0 {
			row("", fmt.Sprintf("%s of them past the checkpoint's bytes: its affine weights repacked (4-bit as Q4_1)", gb(p.Repack)))
		}
	} else {
		row("weights", gb(p.Weights()))
	}
	if p.OtherBytes > 0 {
		row("", fmt.Sprintf("%s of the checkpoint outside the text stack (a vision tower), not loaded", gb(p.OtherBytes)))
	}
	if p.MemWhy == "" && p.Mem.Points > 0 {
		row("working reserve", gb(p.Reserve)+" (measured: the device loaded past the weights, the working memory, the fit's margin)")
	} else {
		row("working reserve", gb(p.Reserve))
	}
	row("room for caches", gb(max(0, p.Room())))
	if p.TokenBytes > 0 {
		row("cache a token", fmt.Sprintf("%d bytes (the description's)", p.TokenBytes))
	} else {
		row("cache a token", "not in the config")
	}
	if p.StateBytes > 0 {
		row("state a conversation", gb(p.StateBytes))
	}
	if p.Cache > 0 {
		row("a conversation", fmt.Sprintf("%s at %d tokens", gb(p.Cache), p.Context))
	}
	how := "the default"
	switch {
	case p.StreamsSet:
		how = "as asked"
	case p.Passing == p.Streams:
		how = "the most that hold the limits"
	}
	switch {
	case p.StreamsBy == byMemory || p.StreamsBy == bySLA:
		row("streams", fmt.Sprintf("%d (from %s)", p.Streams, p.StreamsBy))
	case p.Share > 0 && p.ByConfig:
		row("streams", fmt.Sprintf("%d (%s; a stream counted at %s, %d tokens of its config's cache and its state)", p.Streams, how, gb(p.Share), plainStreamTokens))
	case p.Share > 0:
		row("streams", fmt.Sprintf("%d (%s; a stream counted at %s, the share measured for this architecture)", p.Streams, how, gb(p.Share)))
	default:
		row("streams", fmt.Sprintf("%d (%s)", p.Streams, how))
	}
	if !p.ByConfig && p.Share > 0 && p.Cache > 0 {
		// The share holds a peak's copies and results beside the cache: on
		// the model it was measured on (Qwen3.8-27B, 20 streams of ~2,400
		// tokens) it is 2.7 times the conversation's own bytes.
		row("", fmt.Sprintf("that share is %.1f times this model's conversation of %d tokens", float64(p.Share)/float64(p.Cache), p.Context))
	}
	switch {
	case p.TokenBudget > 0:
		row("token budget", fmt.Sprintf("%d tokens decoding together, %d a stream", p.TokenBudget, p.TokenBudget/max(p.Streams, 1)))
	case p.PoolBytes > 0:
		row("pool budget", gb(p.PoolBytes))
	default:
		row("token budget", "none")
	}
	if p.Rows {
		row("prompt", fmt.Sprintf("%d tokens a forward at %d tokens of context: %s of scores over the compressed rows", p.PromptChunk, p.Context, gb(p.PromptBytes)))
	}
	switch {
	case p.Rows && p.Recorded():
		row("decode step", fmt.Sprintf("%d rows in one step, recorded once and replayed; a row attends over %d keys at any length (its window's and its picked rows', gathered)", p.Streams, p.RowKeys))
	case !p.Batched:
		row("decode step", "one conversation at a time")
	case p.RecordBudget == 0:
		row("decode step", fmt.Sprintf("%d rows in one step, recorded once and replayed", p.Streams))
	case p.PicksOnDevice:
		row("decode step", fmt.Sprintf("%d rows in one step, recorded and replayed at any length (past the indexers' budget of %d a row picks its keys on the device, %s)", p.Streams, p.RecordBudget, indexMaskEnv))
	case p.Recorded():
		row("decode step", fmt.Sprintf("%d rows in one step, recorded and replayed up to %d tokens a conversation (the indexers' budget)", p.Streams, p.RecordBudget))
	default:
		row("decode step", fmt.Sprintf("not recorded at %d tokens: past the indexers' budget of %d", p.Context, p.RecordBudget))
	}
	if p.Experts > 0 && p.Routed > 0 {
		row("experts", fmt.Sprintf("%d a layer, %d routed a token", p.Experts, p.Routed))
		read := p.expertsRead()
		if p.ExpertBytes > 0 {
			row("", fmt.Sprintf("%s of the weights (%.0f%%)", gb(p.ExpertBytes), 100*float64(p.ExpertBytes)/float64(max(p.Weights(), 1))))
			row("", fmt.Sprintf("a step of %d rows routes %d a layer: at most %d of %d are read, %s", p.Streams, p.Streams*p.Routed, read, p.Experts, gb(p.ExpertBytes*int64(read)/int64(p.Experts))))
		} else {
			row("", fmt.Sprintf("a step of %d rows routes %d a layer: at most %d of %d are read", p.Streams, p.Streams*p.Routed, read, p.Experts))
		}
	}
	if p.Ceiling > 0 {
		row("cost", fmt.Sprintf("a step reads %s at the least: at most %.0f tok/s, %.1f a stream", gb(p.StepBytes), p.Ceiling, p.Ceiling/float64(p.Streams)))
	} else {
		row("cost", fmt.Sprintf("a step reads %s at the least (--gb-per-s for the tok/s that allows)", gb(p.StepBytes)))
	}
	for i, d := range p.Layout {
		row(fmt.Sprintf("device %d", i), fmt.Sprintf("layers %d to %d: %s of weights, %s a conversation of %d tokens, %s held at %d streams",
			d.First, d.Last, gb(d.Weights), gb(d.conversation(p.Context)), p.Context, gb(d.held(p.Streams, p.Context)), p.Streams))
	}
	if p.Affine8More > 0 {
		if p.Affine8F16 {
			row("8-bit weights", fmt.Sprintf("kept as f16, %s more", gb(p.Affine8More)))
		} else {
			row("8-bit weights", fmt.Sprintf("kept at 8.5 bits (f16 would take %s more)", gb(p.Affine8More)))
		}
	}
	if len(p.FastPaths) == 0 {
		row("fast paths", "none on by default")
	} else {
		row("fast paths", fmt.Sprintf("%d on by default (docs/flags.md)", len(p.FastPaths)))
		for _, f := range p.FastPaths {
			fmt.Fprintf(&b, "%-22s   %s\n", "", f)
		}
	}
	if p.Mem.Points > 0 {
		row("memory model", fmt.Sprintf("measured, %d loads: %s working, %.1f states and %.1f caches a token a stream, %s of margin", p.Mem.Points, gb(p.Mem.Working), p.Mem.StateCopies, p.Mem.TokenCopies, gb(p.Mem.Margin)))
	} else {
		row("memory model", fmt.Sprintf("the constants of defaults.go (%s): %s working", p.MemWhy, gb(p.Mem.Working)))
	}
	for _, c := range p.Choices {
		switch {
		case c.Chosen != c.Default:
			row("parameter", fmt.Sprintf("%s=%s, main's %s: %s", c.Env, c.Chosen, c.Default, c.Why))
		case len(c.Measured) > 0:
			row("parameter", fmt.Sprintf("%s=%s: %s", c.Env, c.Default, c.Why))
		}
	}
	if env := p.Env(); len(env) > 0 {
		row("plan", strings.Join(env, " "))
	}
	if p.TodoPoints > 0 || len(p.TodoCells) > 0 {
		row("to measure", fmt.Sprintf("%d memory loads (memdoorllm analyze run, or explain on the card), %d parameter values (scripts/bench/analyze.sh params)", p.TodoPoints, len(p.TodoCells)))
	}
	for _, n := range p.Notes {
		fmt.Fprintf(&b, "note: %s\n", n)
	}
	for _, r := range p.Refused {
		fmt.Fprintf(&b, "refused: %s\n", r)
	}
	if len(p.Refused) > 0 && p.Passing > 0 {
		fmt.Fprintf(&b, "refused: %d streams is the most that hold the limits\n", p.Passing)
	}
	return b.String()
}
