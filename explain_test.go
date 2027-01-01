package llm

import (
	"slices"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/qwen"
)

// on5090 is a plan's input for one RTX 5090 and a checkpoint of weights
// bytes, nothing else given.
func on5090(weights int64) planIn {
	return planIn{Target: Target{DeviceBytes: 33.7e9}, checkpoint: weights}
}

// A PLAN IS THE OPENING'S OWN COUNTS: Qwen3.8-27B on an RTX 5090 gets the 20
// streams and the ~69k tokens its opening gives (defaults_test.go), with no
// device asked.
func TestAPlanGivesTheStreamsAndTheBudgetAnOpeningGives(t *testing.T) {
	q27 := qwen.Config{ModelType: "qwen3_5", Layers: 64, NKVHeads: 4, HeadDim: 256, FullAttnInterval: 4, LinearVHeads: 48}
	a := arch{deltaNet: true, tokenBytes: q27Token}
	const device, weights = 33.7e9, 16054541349
	p := planFor(a, q27, on5090(weights))
	if want := defaultStreams(a, device, weights); p.Streams != want || p.Streams != 20 || p.StreamsSet {
		t.Errorf("streams %d (set %v), want %d", p.Streams, p.StreamsSet, want)
	}
	if want := tokenBudgetAt(a, q27, device, weights, p.Streams); p.TokenBudget != want || want < 67000 || want > 72000 {
		t.Errorf("token budget %d, want %d in 67000..72000", p.TokenBudget, want)
	}
	if p.ByConfig || p.Share != streamBytes[a.kind()] {
		t.Errorf("a stream counted at %d by config %v, want the architecture's share %d", p.Share, p.ByConfig, streamBytes[a.kind()])
	}
	if len(p.FastPaths) != len(defaultFastPaths(true, a, p.Streams)) || len(p.FastPaths) == 0 {
		t.Errorf("fast paths %v", p.FastPaths)
	}
	if p.Context != plainStreamTokens || p.Devices != 1 || p.Device != device || !p.Batched || !p.Recorded() {
		t.Errorf("context %d, %d devices of %d, batched %v, recorded %v", p.Context, p.Devices, p.Device, p.Batched, p.Recorded())
	}
}

// A STREAM COUNTED AT A SHARE MEASURED ON ANOTHER MODEL IS SHOWN AGAINST
// THE MODEL'S OWN BYTES: a small model of the delta net architecture is
// given streams by the 27B's 861 MB a stream, 7.2 times its conversation of
// 2,048 tokens (Qwen3.5-4B: 32,768 bytes a token, 52.7 MB of state), where
// the 27B's own is 2.7 times; a conversation that holds more than the share
// is said not to fit.
func TestAPlanShowsAStreamsShareAgainstTheModelsOwnBytes(t *testing.T) {
	q4 := qwen.Config{ModelType: "qwen3_5", Layers: 32, NKVHeads: 4, HeadDim: 256, FullAttnInterval: 4, LinearVHeads: 16}
	a := arch{deltaNet: true, tokenBytes: 32768}
	in := on5090(3.03e9)
	in.state = 52.7e6
	p := planFor(a, q4, in)
	if !strings.Contains(p.String(), "that share is 7.2 times this model's conversation of 2048 tokens") {
		t.Errorf("the share is not shown against the model's bytes:\n%s", p)
	}
	if hasNote(p, "more than the share") {
		t.Errorf("a conversation under the share: %q", p.Notes)
	}
	in.Context = 60000
	if p := planFor(a, q4, in); !hasNote(p, "more than the share") {
		t.Errorf("a conversation of 60,000 tokens (2.0 GB) against a share of %d: %q", p.Share, p.Notes)
	}
	q27 := qwen.Config{ModelType: "qwen3_5", Layers: 64, NKVHeads: 4, HeadDim: 256, FullAttnInterval: 4, LinearVHeads: 48}
	in = on5090(16054541349)
	in.state, in.Context = 150<<20, 2400
	if p := planFor(arch{deltaNet: true, tokenBytes: q27Token}, q27, in); !strings.Contains(p.String(), "that share is 2.7 times") {
		t.Errorf("the 27B at 2,400 tokens:\n%s", p)
	}
}

// THE STREAMS AND THE TOKEN BUDGET ARE TWO COUNTS, AND A PLAN SAYS WHEN THEY
// PART: a plain model's streams take a cache once, its budget three times
// (Mistral-7B on an RTX 5090: 40 streams of 2,048 tokens, a budget of 65k).
func TestAPlanSaysWhenTheStreamsPassTheTokenBudget(t *testing.T) {
	a := arch{plain: true, tokenBytes: 131072}
	mistral := qwen.Config{ModelType: "mistral"}
	p := planFor(a, mistral, on5090(4.08e9))
	if p.Streams != 40 || !p.ByConfig {
		t.Fatalf("streams %d by config %v, want 40 by config", p.Streams, p.ByConfig)
	}
	if p.TokenBudget <= 0 || p.Streams*p.Context <= p.TokenBudget {
		t.Fatalf("budget %d for %d tokens: the case this test is for is gone", p.TokenBudget, p.Streams*p.Context)
	}
	if !hasNote(p, "past the budget") {
		t.Errorf("no note on the budget: %q", p.Notes)
	}
	// Streams asked for are kept, and the budget counted for them.
	in := on5090(4.08e9)
	in.Streams = 8
	if p := planFor(a, mistral, in); p.Streams != 8 || !p.StreamsSet || hasNote(p, "past the budget") {
		t.Errorf("8 streams asked: %d (set %v), %q", p.Streams, p.StreamsSet, p.Notes)
	}
}

// WEIGHTS THAT DO NOT FIT ARE THE ONE THING A PLAN SAYS.
func TestAPlanSaysWhenTheWeightsDoNotFit(t *testing.T) {
	in := planIn{Target: Target{DeviceBytes: 8e9}, checkpoint: 16e9}
	p := planFor(arch{plain: true, tokenBytes: 131072}, qwen.Config{ModelType: "mistral"}, in)
	if len(p.Notes) != 1 || !strings.Contains(p.Notes[0], "do not fit") {
		t.Errorf("notes %q", p.Notes)
	}
}

// A DECODE STEP THAT IS NOT RECORDED IS SAID BEFORE THE RUN: a model with
// indexers records its step while every row is under their budget
// (qwen35.RecordsUnder), and past it computes each row on its own. Qwen4 at
// 20 rows of 1,900 tokens ran 17.9 tok/s with no failure (finding 434).
func TestAPlanSaysWhenAConversationIsPastTheRecordedStep(t *testing.T) {
	a := arch{hyper: true, tokenBytes: 23040, stateBytes: 66.2e6}
	qwen4 := qwen.Config{ModelType: "qwen4_moe"}
	in := on5090(19.76e9)
	in.recordBudget = 4096
	// With a row's pick made on the device (#499, on by default for this
	// architecture on CUDA) the step is recorded at any length.
	in.Context = 16000
	if p := planFor(a, qwen4, in); !p.PicksOnDevice || !p.Recorded() || hasNote(p, "not recorded") || !strings.Contains(p.String(), "recorded and replayed at any length") {
		t.Errorf("16,000 tokens with the picks on the device:\n%s", p)
	}
	// With it off the picks are the host's, and the budget holds.
	in.Context, in.Off = 0, []string{indexMaskEnv}
	if p := planFor(a, qwen4, in); !p.Recorded() || hasNote(p, "not recorded") || !strings.Contains(p.String(), "recorded and replayed up to 4096 tokens") {
		t.Errorf("2,048 tokens under a budget of 4,096:\n%s", p)
	}
	in.Context = 4096
	if p := planFor(a, qwen4, in); !p.Recorded() {
		t.Errorf("4,096 tokens, the budget itself: not recorded")
	}
	in.Context = 16000
	p := planFor(a, qwen4, in)
	if p.Recorded() || !hasNote(p, "past the indexers' budget of 4096") || !strings.Contains(p.String(), "not recorded at 16000 tokens") {
		t.Errorf("16,000 tokens past a budget of 4,096:\n%s", p)
	}
	// No indexer: any length is recorded. A family's own forward: no batch.
	if p := planFor(arch{deltaNet: true}, qwen.Config{}, on5090(16e9)); !p.Recorded() {
		t.Errorf("a model with no indexer: not recorded")
	}
	if p := planFor(arch{}, qwen.Config{}, on5090(5e9)); p.Batched || p.Recorded() || !strings.Contains(p.String(), "one conversation at a time") {
		t.Errorf("a family's own forward:\n%s", p)
	}
}

// A STEP READS AN EXPERT FOR EACH ROUTE, AND NO MORE THAN THERE ARE: one
// row of 8 routes reads 8 of 256 experts a layer, 40 rows all of them, so
// the experts' bytes a step reads grow with the rows until they are all.
func TestAPlanSaysWhatAStepReadsOfTheExperts(t *testing.T) {
	a := arch{hyper: true, tokenBytes: 23040}
	moe := qwen.Config{ModelType: "qwen4_moe", NumExperts: 256, TopK: 8}
	in := on5090(19.76e9)
	in.weights = &layerWeights{experts: 12.8e9}
	for _, c := range []struct {
		streams, read int
		bytes         string
	}{{1, 8, "400.0 MB"}, {4, 32, "1.60 GB"}, {40, 256, "12.80 GB"}} {
		in.Streams = c.streams
		p := planFor(a, moe, in)
		if p.expertsRead() != c.read || !strings.Contains(p.String(), "of 256 are read, "+c.bytes) {
			t.Errorf("%d rows: %d experts read, want %d and %s:\n%s", c.streams, p.expertsRead(), c.read, c.bytes, p)
		}
	}
	// A dense model has no such rows.
	if p := planFor(arch{deltaNet: true}, qwen.Config{}, on5090(16e9)); strings.Contains(p.String(), "experts") {
		t.Errorf("a dense model:\n%s", p)
	}
}

// OVER TWO GPUS A PLAN SAYS WHAT EACH HOLDS, SPLIT AS A LOAD SPLITS THEM:
// the layers that leave the two holding the most alike (bestSplit,
// qwen35.SplitFirst), the embedding with the first, so a model with a
// large embedding keeps fewer layers there; and the fast path measured
// over two GPUs is on there only.
func TestAPlanOverTwoGPUsSaysWhatEachHolds(t *testing.T) {
	desc := blocks.Model{Layers: make([]blocks.Layer, 4)}
	w := layerWeights{embed: 6e9, layers: []int64{1e9, 1e9, 1e9, 1e9}}
	a := arch{hyper: true, tokenBytes: 23040}
	in := planIn{Target: Target{DeviceBytes: 25.3e9, Devices: 2, Streams: 8}, checkpoint: 10e9, described: true, desc: &desc, weights: &w}
	p := planFor(a, qwen.Config{ModelType: "qwen4_moe"}, in)
	if p.Devices != 2 || p.Device != 2*25.3e9 || len(p.Layout) != 2 {
		t.Fatalf("%d devices of %d together, layout %+v", p.Devices, p.Device, p.Layout)
	}
	if l := p.Layout; l[0].First != 0 || l[0].Last != 0 || l[1].First != 1 || l[1].Last != 3 || l[0].Weights != 7e9 || l[1].Weights != 3e9 {
		t.Errorf("layout %+v, want layer 0 with 7 GB and 1-3 with 3 GB", l)
	}
	if p.BestSplit != 0 || hasNote(p, "MEMDOORLLM_GGML_SPLIT=") {
		t.Errorf("the split that evens them is the plan's: best split %d, notes %q", p.BestSplit, p.Notes)
	}
	if !slices.Contains(p.FastPaths, "MEMDOORLLM_ROW_GROUPS=2") || !hasNote(p, "no generated kernel runs") {
		t.Errorf("two GPUs: fast paths %v, notes %q", p.FastPaths, p.Notes)
	}
	// A split asked for is the plan's, and the better one is said.
	in.Split = 2
	if p := planFor(a, qwen.Config{ModelType: "qwen4_moe"}, in); p.Layout[0].Last != 1 || p.Layout[0].Weights != 8e9 || p.BestSplit != 1 || p.BestHeld != [2]int64{7e9, 3e9} || !hasNote(p, "MEMDOORLLM_GGML_SPLIT=1") {
		t.Errorf("split 2: layout %+v, best %d holding %v, notes %q", p.Layout, p.BestSplit, p.BestHeld, p.Notes)
	}
	// A layer stays with the layer whose rows it reads: the cut that
	// evens the weights is not taken when it parts them.
	rows := blocks.Model{Layers: []blocks.Layer{{}, {Ratio: 2, RowsFrom: 1, PickFrom: 1}, {Ratio: 2, RowsFrom: 1, PickFrom: 1}, {Ratio: 2, RowsFrom: 1, PickFrom: 1}}}
	even := layerWeights{layers: []int64{1e9, 1e9, 1e9, 1e9}}
	if k, _ := even.bestSplit(rows, 1, 0); k != 1 {
		t.Errorf("layers 1 to 3 read layer 1's rows: the first %d layers on the first device, want 1", k)
	}
	// One GPU: no layout, and the two-GPU fast path is off.
	in.Split, in.Devices = 0, 1
	if p := planFor(a, qwen.Config{ModelType: "qwen4_moe"}, in); len(p.Layout) != 0 || slices.Contains(p.FastPaths, "MEMDOORLLM_ROW_GROUPS=2") {
		t.Errorf("one GPU: layout %+v, fast paths %v", p.Layout, p.FastPaths)
	}
	// A device past its memory is said, though the sum fits.
	big := layerWeights{embed: 20e9, layers: []int64{4e9, 4e9, 1e9, 1e9}}
	in = planIn{Target: Target{DeviceBytes: 25.3e9, Devices: 2, Streams: 8, Split: 2}, checkpoint: 30e9, described: true, desc: &desc, weights: &big}
	if p := planFor(a, qwen.Config{ModelType: "qwen4_moe"}, in); !hasNote(p, "device 0 holds 28.00 GB of weights") {
		t.Errorf("28 GB on a device of 25.3: %q", p.Notes)
	}
	// A forward with no description is not split: the plan is for one.
	in = planIn{Target: Target{DeviceBytes: 25.3e9, Devices: 2}, checkpoint: 17.3e9}
	if p := planFor(arch{relAttn: true}, qwen.Config{ModelType: "inkling2_loop"}, in); p.Devices != 1 || p.Device != 25.3e9 || !hasNote(p, "not split over devices") {
		t.Errorf("Inkling 2 over two devices: %d devices of %d, %q", p.Devices, p.Device, p.Notes)
	}
}

// A LAYER'S OWN PREFIX IS FOUND FROM ITS BLOCKS, where they share one that
// ends in the layer's number.
func TestALayersPrefixIsWhatItsBlocksShare(t *testing.T) {
	for _, c := range []struct {
		paths []string
		want  string
	}{
		{[]string{"model.layers.7.input_layernorm", "model.layers.7.self_attn", "model.layers.7.mlp"}, "model.layers.7"},
		{[]string{"model.layers.17.self_attn", "model.layers.1.mlp"}, ""}, // two of the checkpoint's layers
		{[]string{"backbone.layers.3.mixer", "backbone.layers.4.mixer"}, ""},
		{[]string{"model.layers.7.self_attn"}, ""}, // a block is not a layer
		{nil, ""},
	} {
		var bs []blocks.Block
		for _, p := range c.paths {
			bs = append(bs, blocks.Block{Path: p})
		}
		if got := layerRoot(bs); got != c.want {
			t.Errorf("%v: %q, want %q", c.paths, got, c.want)
		}
	}
}

// A LIMIT THE PLAN CANNOT HOLD REFUSES IT, AND THE PLANNER LOOKS FOR THE
// STREAMS THAT DO (#500): Mistral-7B's default 40 streams of 2,048 tokens
// pass its token budget of 65k, 31 do not. Asked for 40 it refuses and
// says 31; asked for none it plans 31.
func TestAPlanHeldToItsLimitsRefusesOrPlansTheStreamsThatPass(t *testing.T) {
	a := arch{plain: true, tokenBytes: 131072}
	mistral := qwen.Config{ModelType: "mistral"}
	in := on5090(4.08e9)
	if p := planWithin(a, mistral, in); len(p.Refused) != 0 || p.Streams != 40 {
		t.Errorf("no limit asked: %d streams, refused %q", p.Streams, p.Refused)
	}
	in.Fits = true
	p := planWithin(a, mistral, in)
	if len(p.Refused) != 0 || p.Streams >= 40 || p.Streams*p.Context > p.TokenBudget || p.StreamsSet || !hasNote(p, "is the most that do") {
		t.Fatalf("the default held to fit: %d streams of %d tokens in a budget of %d, refused %q, notes %q", p.Streams, p.Context, p.TokenBudget, p.Refused, p.Notes)
	}
	most := p.Streams
	// One more stream does not pass: the search stopped at the most.
	in.Streams = most + 1
	if q := planWithin(a, mistral, in); len(q.Refused) == 0 {
		t.Errorf("%d streams pass, the planner chose %d", most+1, most)
	}
	in.Streams = 40
	if q := planWithin(a, mistral, in); len(q.Refused) != 1 || q.Streams != 40 || q.Passing != most || !strings.Contains(q.String(), "refused: fits:") {
		t.Errorf("40 asked: %d streams, refused %q, passing %d, want refused with %d passing", q.Streams, q.Refused, q.Passing, most)
	}
	// A step past the indexers' budget is refused whatever the streams.
	hy := on5090(19.76e9)
	hy.recordBudget, hy.Context, hy.Recorded = 4096, 16000, true
	if q := planWithin(arch{hyper: true, tokenBytes: 23040}, qwen.Config{ModelType: "qwen4_moe"}, hy); len(q.Refused) != 0 {
		t.Errorf("16,000 tokens with the picks on the device, held to a recorded step: refused %q", q.Refused)
	}
	hy.Off = []string{indexMaskEnv}
	if q := planWithin(arch{hyper: true, tokenBytes: 23040}, qwen.Config{ModelType: "qwen4_moe"}, hy); len(q.Refused) != 1 || q.Passing != 0 || !strings.Contains(q.Refused[0], "indexers' budget of 4096") {
		t.Errorf("16,000 tokens held to a recorded step: refused %q, passing %d", q.Refused, q.Passing)
	}
	hy.Context = 2048
	if q := planWithin(arch{hyper: true, tokenBytes: 23040}, qwen.Config{ModelType: "qwen4_moe"}, hy); len(q.Refused) != 0 {
		t.Errorf("2,048 tokens held to a recorded step: refused %q", q.Refused)
	}
}

// A LONG CONVERSATION PAST THE SHARE A STREAM WAS COUNTED AT STILL GETS THE
// STREAMS THAT FIT: Qwen4-35B-A3B's conversation of 32,768 tokens holds
// 821 MB by its config, past the 344 MB its architecture's default streams
// are counted at. That holds at every stream count, so as a refusal it left
// --fits with no plan past ~15k tokens (16 streams on an RTX 3090, 40 on an
// RTX 5090, each refused); it is a note, and the budget and the room decide.
func TestALongConversationGetsTheStreamsThatFitPastTheShare(t *testing.T) {
	a := arch{hyper: true, tokenBytes: 23040, stateBytes: 66.2e6}
	in := on5090(19.74e9)
	in.state, in.Context, in.Fits = 66.2e6, 32768, true
	p := planWithin(a, qwen.Config{ModelType: "qwen4_moe"}, in)
	if len(p.Refused) != 0 || p.Streams < 1 || p.Streams*p.Context > p.TokenBudget || int64(p.Streams)*p.Cache > p.Room() {
		t.Fatalf("32,768 tokens on an RTX 5090: %d streams in a budget of %d, refused %q", p.Streams, p.TokenBudget, p.Refused)
	}
	if !hasNote(p, "more than the share") || !strings.Contains(p.String(), "the most that hold the limits") {
		t.Errorf("the share is not noted, or the streams not said to be the most that fit:\n%s", p)
	}
	in.Streams = p.Streams + 1
	if q := planWithin(a, qwen.Config{ModelType: "qwen4_moe"}, in); len(q.Refused) == 0 {
		t.Errorf("%d streams pass, the planner chose %d", in.Streams, p.Streams)
	}
}

// A PLAN'S COST IS WHAT A STEP READS: the weights, of the experts only
// those its rows can route to, and each conversation's cache; a device's
// bandwidth over it is the steps a second at the most.
func TestAPlansCostIsTheBytesAStepReads(t *testing.T) {
	a := arch{hyper: true, tokenBytes: 23040}
	moe := qwen.Config{ModelType: "qwen4_moe", NumExperts: 256, TopK: 8}
	in := on5090(20e9)
	in.weights = &layerWeights{experts: 12.8e9}
	in.Streams, in.Bandwidth = 4, 1792e9
	p := planFor(a, moe, in)
	// 7.2 GB that are not experts, 32 of 256 experts (1.6 GB), 4 caches.
	if want := int64(7.2e9+1.6e9) + 4*p.Cache; p.StepBytes != want {
		t.Errorf("a step of 4 rows reads %d, want %d", p.StepBytes, want)
	}
	if want := 4 * 1792e9 / float64(p.StepBytes); p.Ceiling != want || !strings.Contains(p.String(), "tok/s") {
		t.Errorf("ceiling %v, want %v:\n%s", p.Ceiling, want, p)
	}
	// What lies outside the text stack is not loaded, so not read.
	in.weights, in.hostBytes = &layerWeights{experts: 12.8e9, other: 1e9}, 1e9
	if q := planFor(a, moe, in); q.StepBytes != p.StepBytes-1e9 {
		t.Errorf("1 GB of a vision tower: a step reads %d, want %d", q.StepBytes, p.StepBytes-int64(1e9))
	}
	in.Bandwidth = 0
	if p := planFor(a, moe, in); p.Ceiling != 0 || p.StepBytes == 0 {
		t.Errorf("no bandwidth given: ceiling %v, step %d", p.Ceiling, p.StepBytes)
	}
}

func hasNote(p Plan, part string) bool {
	for _, n := range p.Notes {
		if strings.Contains(n, part) {
			return true
		}
	}
	return false
}

// A MODEL WITH COMPRESSED ROWS IS PLANNED FROM ITS DESCRIPTION, PROMPT AND
// STEP: the plan of DeepSeek V4.1's tiny model (a GGUF) says its step is
// one forward of every row, recorded, each row attending over its window's
// keys and its picks (qwen35.RowKeys), and holds --recorded; its prompt is
// read in the chunk whose scores fit the room the streams leave: the
// engine's 2,048 tokens where they do, fewer on a smaller device, none
// where the streams leave no room.
// The same model without rows (window/) is planned as any other, and the
// lookup's table (lookup/) is counted on the host.
func TestAPlanOfCompressedRowsSaysItsPromptAndItsStep(t *testing.T) {
	const dir = "deepseek41/testdata/"
	at := func(name string, device int64) Plan {
		t.Helper()
		p, err := Explain(dir+name+"/model.gguf", Target{DeviceBytes: device, Streams: 2, Context: 4096, Limits: Limits{Recorded: true}})
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	big := at("rows", 8<<30)
	if !big.Rows || !big.Recorded() || len(big.Refused) != 0 || big.RowKeys != 4+3 {
		t.Errorf("rows/: rows %v, recorded %v, refused %v, %d keys a row: want rows, recorded, nothing refused, a window of 4 and 3 picks", big.Rows, big.Recorded(), big.Refused, big.RowKeys)
	}
	if big.PromptChunk != promptRowsTokens || big.PromptBytes != big.PromptMost || big.PromptBytes <= 0 {
		t.Errorf("rows/ on 8 GiB: a prompt read %d tokens a forward in %d bytes (the most %d)", big.PromptChunk, big.PromptBytes, big.PromptMost)
	}
	if strings.Contains(big.Arch, "delta net") {
		t.Errorf("architecture %q: this model's own", big.Arch)
	}
	if !strings.Contains(big.String(), "recorded once and replayed; a row attends over 7 keys") {
		t.Errorf("the plan does not say how the step runs:\n%s", big)
	}
	// A device with room for a quarter of the engine's chunk's scores.
	small := at("rows", big.Weights()+big.Reserve+2*big.Cache+big.PromptMost/4)
	if small.PromptChunk != promptRowsTokens/4 && small.PromptChunk != promptRowsTokens/8 {
		t.Errorf("rows/ with room for a quarter of the scores: a prompt read %d tokens a forward, want %d or %d", small.PromptChunk, promptRowsTokens/4, promptRowsTokens/8)
	}
	if small.PromptBytes > big.PromptMost/4 || small.PromptBytes <= 0 {
		t.Errorf("its scores take %d bytes, room for %d", small.PromptBytes, big.PromptMost/4)
	}
	said := false
	for _, n := range small.Notes {
		said = said || strings.Contains(n, "a prompt is read")
	}
	if !said {
		t.Errorf("the plan does not say the prompt's chunk is smaller: %v", small.Notes)
	}
	if none := at("rows", big.Weights()+big.Reserve+2*big.Cache); none.PromptChunk != 0 {
		t.Errorf("no room past the streams, and a prompt read %d tokens a forward", none.PromptChunk)
	}
	w := at("window", 8<<30)
	if w.Rows || !w.Recorded() || len(w.Refused) != 0 || w.PromptChunk != 0 {
		t.Errorf("window/: rows %v, recorded %v, refused %v, chunk %d: a model without rows", w.Rows, w.Recorded(), w.Refused, w.PromptChunk)
	}
	l := at("lookup", 8<<30)
	if l.HostBytes <= 0 || l.HostBytes >= l.Checkpoint {
		t.Errorf("lookup/: %d of %d bytes on the host, want its table's", l.HostBytes, l.Checkpoint)
	}
	t.Logf("rows/ on 8 GiB:\n%s", big)
}
