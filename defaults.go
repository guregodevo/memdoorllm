package llm

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/inkling2"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// topKDefault is the fewest candidates a recorded step keeps a row
// (MEMDOORLLM_GGML_TOPK): a released top-k of 20 and the penalty's window of
// 64. The model's own draw raises it when it needs more (DrawCandidates).
const topKDefault = "84"

// ggmlFastPath sets a switch the ggml package reads (ggml.SetFastPath); nil
// in a build without ggml.
var ggmlFastPath func(name string, on bool, n int)

// arch is what a model is made of, read from its config when it opens. A
// fast path acts on a part of a model, not on a family's name: a model of
// the same architecture gets the same defaults.
type arch struct {
	// deltaNet: gated delta net (linear attention) layers between full
	// attention ones, Qwen3.5 and Qwen3.8 (full_attention_interval,
	// linear_num_value_heads).
	deltaNet bool
	// relAttn: Inkling 2's relative attention over sliding windows and its
	// depth visits, with routed experts.
	relAttn bool
	// hyper: delta net and indexed attention layers read through
	// hyper-connection streams, with an n-gram embedding read on the host
	// and routed experts (Qwen4's, blocks.Model.HC). Its fast paths are its
	// own list: those measured on it.
	hyper bool
	// sink: the streams are mixed by a Sinkhorn-normalized matrix
	// (DeepSeek V4.1's, blocks.Model.HCSinkhorn), hyper besides: a fast
	// path measured on Qwen4 alone that lost on it is off for it.
	sink bool
	// plain: attention and MLP layers only, on the delta net
	// architecture's batched stack (qwen35.LoadDescribed): a model with no
	// family, described from its checkpoint. Its cache a token is its
	// config's (blocks.Model.TokenBytes).
	plain bool
	// tokenBytes is a described model's cache bytes a token; stateBytes what
	// a conversation of it holds whatever its length (a Mamba-2 or
	// convolution layer's state and tail: blocks.Model.StateBytes).
	tokenBytes, stateBytes int64
	// routed is the experts a token routes to (num_experts_per_tok), 0
	// for a model with none.
	routed int
	// working is the device memory a plain model's prompts and steps take
	// beside its weights and caches, as its self-check measured it
	// (measuredWorking); 0 for workingBytes.
	working int64
}

// reserve is the working memory a's count leaves beside its weights and
// caches: its measured working, else workingBytes.
func (a arch) reserve() int64 {
	if a.working > 0 {
		return a.working
	}
	return int64(workingBytes)
}

// measuredWorking is a plain model's working memory from the largest batch
// its self-check laid out (a long text read in one pass, ~1,800 tokens, a
// prompt chunk's size): twice it, a batch laid out while the one before is
// still held by its results, and at most workingBytes; 0 when nothing was
// measured. Nemotron 3.5 Lightning on an RTX 3090: a batch of 1,032 MiB,
// and 19 streams in 13,865 tokens peaked 23.9 of 24 GB beside weights
// that hold 20.6 GB, where workingBytes left room for 4 (finding 403).
func measuredWorking(peak int64) int64 {
	if peak <= 0 {
		return 0
	}
	return min(int64(workingBytes), 2*peak)
}

// archOf is the architecture of a model whose shared config is cfg;
// inkling says its config is Inkling 2's own.
func archOf(cfg qwen.Config, inkling bool) arch {
	return arch{deltaNet: cfg.FullAttnInterval > 0 && cfg.LinearVHeads > 0, relAttn: inkling, routed: cfg.TopK}
}

// archFor is the architecture a model opens with: its config's (archOf),
// its description's where it is read on streams (desc.HC), and a plain
// model's where its forward comes from its description on no measured
// architecture. Its cache a token and its state are its description's.
func archFor(cfg qwen.Config, desc blocks.Model, onDescription bool) arch {
	a := archOf(cfg, inkling2.Handles(cfg.ModelType))
	if desc.HC > 0 {
		// On streams: its architecture is its own (arch.hyper), with the
		// fast paths measured on it (AGENTS.md rule 9), not Qwen3.8's.
		a = arch{hyper: true, sink: desc.HCSinkhorn > 0}
		if onDescription {
			// Counted again after the self-check (recountStreams).
			a.stateBytes = desc.StateBytes()
		}
	}
	if onDescription {
		a.tokenBytes = desc.TokenBytes()
	}
	rowTokenBytes = a.tokenBytes
	if onDescription && !a.hyper && !a.deltaNet && !a.relAttn { // on qwen35's stack
		// A model of a measured architecture keeps it, family or not: as
		// plain, Qwen4 took another's fast paths and 34 streams, one
		// stream 91.7 against 169.0 tok/s (finding 411).
		a.plain, a.stateBytes = true, desc.StateBytes()
	}
	return a
}

// fastPath is a measured fast path: the value its env var takes when not
// set, where on says (the model's architecture, an NVIDIA GPU, the replies
// decoded together).
type fastPath struct {
	env, value string
	on         func(a arch, cuda bool, parallel int) bool
}

// fastPaths is each fast path and where a GPU run measured it better
// (docs/flags.md, AGENTS.md rule 9). The delta net architecture: Qwen3.8-27B
// 4-bit on RTX 5090 hosts, 2026-11-29 to 2026-12-03. Rows kept stacked
// across joins, which the conv update needs, did 1.0 to 3.6% more at 2, 6
// and 12 streams (r58); prompt marks in host memory let 16 and more short
// conversations fit on a 32 GB card, and four of ~19k tokens (#141), for
// 25-30 ms a prompt and no tok/s (r58): both whenever replies decode
// together. Inkling 2's: Inkling 2 Mini, 40 streams on an RTX 5090 (r78):
// the set 475.4 / 473.2 tok/s in a burst, none 56.6 and out of memory;
// without the flat conv 419.1, without short dots 424.3, without parallel
// sampling 344.8; without Q8_0 experts, fixed rows with their marks in host
// memory or pooled rows, out of memory or errors. The few-row matmul (patch
// mmq-few.py) for the delta net architecture: a burst of 20 684-687 -> 717
// tok/s (r98). Tokens drawn on the device and the next step launched before
// this one is read (patch sample.py), as vLLM's asynchronous scheduling: one
// stream 74 -> 78 tok/s, a burst of 20 671 -> 701, staggered +2% (r104). Elsewhere (Metal, the CPU, other architectures) nothing was
// measured and nothing changes.
var fastPaths = func() []fastPath {
	deltaNet := func(a arch, cuda bool, _ int) bool { return cuda && a.deltaNet }
	deltaNetFrom := func(n int) func(arch, bool, int) bool {
		return func(a arch, cuda bool, parallel int) bool { return cuda && a.deltaNet && parallel >= n }
	}
	relAttn := func(a arch, cuda bool, _ int) bool { return cuda && a.relAttn }
	relAttnFrom2 := func(a arch, cuda bool, parallel int) bool { return cuda && a.relAttn && parallel >= 2 }
	// Qwen4-35B-A3B 4-bit on an RTX 5090, one stream of 512 tokens through
	// the server, arms alternated twice (2026-12-16): the router's warp
	// top 8 of 256, 150.0 -> 156.8 tok/s; with the delta net layers' paths
	// below as a set, 169.2 (a 1,100-token prompt: 150.7 -> 157.2 -> 170.3,
	// first token 0.34 -> 0.31 s). Next tokens against the reference with
	// the set: KL 0.037 nats, 0.031 without. Staggered arrivals and bursts
	// are one stream after another until it decodes in a batch.
	hyper := func(a arch, cuda bool, _ int) bool { return cuda && a.hyper }
	var out []fastPath
	for _, k := range []string{"MEMDOORLLM_GGML_GQA_ROWS", "MEMDOORLLM_FUSE_PROJ", "MEMDOORLLM_GGML_GDN_INPLACE", "MEMDOORLLM_GGML_FEWER_COPIES",
		"MEMDOORLLM_GGML_CONV_UPDATE", "MEMDOORLLM_GGML_GDN_FUSE", "MEMDOORLLM_GGML_GDN_PROMPT", "MEMDOORLLM_GGML_FLASH_PROMPT", "MEMDOORLLM_GGML_GDN_MMA",
		"MEMDOORLLM_PASS_MARK", "MEMDOORLLM_ONE_END_MARK", "MEMDOORLLM_GGML_EMBED_ROWS", "MEMDOORLLM_MMQ_FEW", "MEMDOORLLM_GGML_GPU_SAMPLE", "MEMDOORLLM_GPU_PIPE",
		"MEMDOORLLM_PARALLEL_SAMPLE", "MEMDOORLLM_GGML_TOPK_WARP"} {
		out = append(out, fastPath{k, "1", hyper})
	}
	out = append(out, fastPath{"MEMDOORLLM_GGML_TOPK", topKDefault, hyper})
	// Over two GPUs the slots are two row groups stepped in turn, one
	// group's step on a device while the other's is on the other device
	// (engine_groups.go). Qwen4-35B-A3B 4-bit on 2× RTX 3090, two rounds
	// alternated against one batch split over both (finding 432): 4 streams
	// 271.2, 272.5 -> 315.9, 315.8 tok/s; 12 short 531.2, 531.1 -> 633.5,
	// 658.6; 40 short 845.7, 850.9 -> 1,023.2, 1,029.2; a burst of 40 596.2,
	// 598.5 -> 705.2, 689.9; one stream and 16k and 32k prompts the same;
	// the first token the same; greedy replies the same bits; peak memory
	// the same. Two groups, as measured; more over more GPUs is opt-in.
	out = append(out, fastPath{"MEMDOORLLM_ROW_GROUPS", "2", func(a arch, cuda bool, parallel int) bool {
		// DeepSeek V4.1 Flash on 2× RTX PRO 6000 (2027-01-01, one run
		// each): the two groups took turns, each busy half the time, 4
		// streams 85 tok/s; one batch of 4 rows, 115.
		return cuda && a.hyper && !a.sink && parallel >= 4 // over two GPUs and more: fastPathDevices
	}})
	// Its mixers' mean over 4 streams and its experts' sum over 8 as an
	// average pooling (ggml.meanPool): alternated twice on the RTX 5090
	// with 100-token prompts, one stream 165.8 -> 171.9 tok/s, 4 streams
	// 405.0 -> 443.5, 8 streams 595.7 -> 691.5; a burst of 8 prompts of
	// 1,100 tokens 457.2 -> 560.5. KL from the reference 0.032 nats.
	out = append(out, fastPath{"MEMDOORLLM_GGML_MEAN_POOL", "1", hyper})
	// Past its indexers' budget (2,048 tokens) each row's pick made on the
	// device and the rows decoded together in the recorded step, not one at
	// a time with the scores read to the host (#489, finding 434). Two RTX
	// 3090s, alternated twice (2026-12-21): a 16k prompt's 256 tokens 81.3,
	// 81.9 -> 9.4, 9.2 s; 20 prompts of 1,900 tokens 17.9, 17.9 -> 310.8,
	// 310.2 tok/s; one stream, 12 short, 40 short, a burst of 40 and peak
	// memory the same. Next token's mean KL from the step alone on the
	// checkpoint 0.00001 nats, under the budget the same.
	out = append(out, fastPath{"MEMDOORLLM_GGML_INDEX_MASK", "1", hyper})
	// Long prompts past the indexers' budget as llama.cpp reads them: each
	// finished block's key kept in its last slot (POOLED_KEYS, one kernel
	// a layer: POOL_KEY), the picks made on the device by a radix select
	// for a step (SPARSE_DECODE) and a prompt's chunk (PROMPT_PICKS), and
	// a replayed step's inputs staged (STAGE_INPUTS). One RTX 3090 against
	// the branch before them, alternated twice, warmed (finding 455): 7k
	// prompts 15-19% up at 1, 2 and 4 streams; 8 staggered prompts of 8k
	// words 61.2 -> 75.4, 74.9 tok/s, first token 4.2 -> 3.0 s; the short
	// loads, agents and arrivals within their spread; peak memory the same.
	// Next token's KL 0.00404 nats against a floor of 0.00406 (findings
	// 444-446).
	for _, k := range []string{"MEMDOORLLM_POOLED_KEYS", "MEMDOORLLM_GGML_SPARSE_DECODE", "MEMDOORLLM_GGML_PROMPT_PICKS", "MEMDOORLLM_GGML_STAGE_INPUTS"} {
		out = append(out, fastPath{k, "1", hyper})
	}
	// The experts summed in turn (one moe_weighted_reduction kernel), not
	// a product and a mean pooled over the 8: same RTX 3090, alternated
	// twice (2026-12-23), a 32k prompt's first token 8.34, 8.40 -> 8.14,
	// 8.13 s; 4 streams 254.2, 251.6 -> 257.4, 254.9 tok/s; 40 short
	// 424.7, 425.9 -> 428.3, 432.0; a burst of 8 282.9 -> 285.9, 286.5.
	// Next token's KL with the four above 0.00356 nats against a floor of
	// 0.00588 (TestLiveKeptKeysAndSparseDecodeWithinTheFloor).
	out = append(out, fastPath{"MEMDOORLLM_GGML_EXPERT_SUM", "1", hyper})
	// Several replies: a reply that ends moves the last row into its
	// place, so the step stays recorded (one request on a server of 8
	// slots 48.5 -> 182.7 tok/s, 8 streams 691.5 -> 747.0), and the
	// requests waiting begin in one round (40 slots: 40 short prompts
	// 1,183 -> 1,574 tok/s, first token 4.52 -> 2.02 s; a burst of 40
	// prompts of 1,100 tokens 855 -> 1,091, 9.7 -> 6.9 s). The Qwen3.5
	// family's fixed rows are not on: with them one request ran 64 tok/s
	// and a server of 40 slots found no device memory at 8 requests.
	hyperFrom := func(n int) func(arch, bool, int) bool {
		return func(a arch, cuda bool, parallel int) bool { return cuda && a.hyper && parallel >= n }
	}
	out = append(out, fastPath{"MEMDOORLLM_MOVE_ROWS", "1", hyperFrom(2)}, fastPath{"MEMDOORLLM_PREFILL_ALL", "20", hyperFrom(6)})
	// The conversations in one store of cells that grows and shrinks
	// (qwen35.Model.SetCells): one of 88,321 tokens where the pools ended it at
	// 75,341, 8 prompts of 4,000 words 19 to 24% faster, short loads within 4%
	// of their rate (finding 462). Every model on its description keeps them
	// there (finding 463): what a layer holds is read from the description.
	inStore := func(a arch, cuda bool, parallel int) bool {
		return cuda && (a.hyper || a.plain || a.deltaNet) && parallel >= 2
	}
	out = append(out, fastPath{"MEMDOORLLM_CELLS", "auto", inStore})
	// Conversations that begin with the same tokens hold the same blocks of
	// that store: 7 agents on a prompt of 9,000 words 148.7, 144.9 -> 206.7,
	// 205.1 tok/s, 10 on 7 slots 174.9, 172.5 -> 202.9, 200.3 with a turn's
	// p90 8.24, 8.36 -> 9.06, 8.98 s, the loads that share nothing the same
	// (RTX 3090, finding 472: Qwen4). On for every model in the store, by
	// decision and not by a measurement on each (finding 473): copies are
	// what fills the card, whatever the model. Inkling 2 keeps a store of
	// its own (inkling2/cells.go), which does not share.
	out = append(out, fastPath{"MEMDOORLLM_SHARE_BLOCKS", "1", inStore})
	// A model with no family on the delta net architecture's stack: the
	// paths of its rows, prompts and draws that read no delta net.
	// Mistral-7B-Instruct v0.3 4-bit on an RTX 5090, 40 slots, arms one
	// after the other (2026-12-16): one stream 198.1 -> 237.6 tok/s, a
	// burst of 40 short prompts 424.5 -> 2,488.2, first token 5.82 ->
	// 1.69 s; the same reply at temperature 0.
	plain := func(a arch, cuda bool, _ int) bool { return cuda && a.plain }
	plainFrom := func(n int) func(arch, bool, int) bool {
		return func(a arch, cuda bool, parallel int) bool { return cuda && a.plain && parallel >= n }
	}
	for _, k := range []string{"MEMDOORLLM_FUSE_PROJ", "MEMDOORLLM_GGML_EMBED_ROWS", "MEMDOORLLM_GGML_FEWER_COPIES", "MEMDOORLLM_GGML_FLASH_PROMPT",
		"MEMDOORLLM_GGML_GPU_SAMPLE", "MEMDOORLLM_GGML_GQA_ROWS", "MEMDOORLLM_GPU_PIPE", "MEMDOORLLM_MMQ_FEW", "MEMDOORLLM_ONE_END_MARK",
		"MEMDOORLLM_PARALLEL_SAMPLE", "MEMDOORLLM_PASS_MARK"} {
		out = append(out, fastPath{k, "1", plain})
	}
	out = append(out, fastPath{"MEMDOORLLM_GGML_TOPK", topKDefault, plain})
	for _, k := range []string{"MEMDOORLLM_FIXED_ROWS", "MEMDOORLLM_HOLD_BY_GATE", "MEMDOORLLM_HOST_MARKS", "MEMDOORLLM_MOVE_ROWS",
		"MEMDOORLLM_ROOMY_ROWS", "MEMDOORLLM_ROW_PREFIX", "MEMDOORLLM_SLICE_ALWAYS"} {
		out = append(out, fastPath{k, "1", plainFrom(2)})
	}
	out = append(out, fastPath{"MEMDOORLLM_GGML_REPLAY_AHEAD", "32", plainFrom(2)}, fastPath{"MEMDOORLLM_PREFILL_SLICE", "512", plainFrom(2)},
		fastPath{"MEMDOORLLM_PREFILL_ALL", "20", plainFrom(6)})
	// The experts' sum of a model with no family that routes 2 to 15
	// experts a token as the products and their rows added in turn, one
	// kernel on ggml-cuda (ggml.ExpertSum), not a mean over the experts'
	// axis copied transposed: Nemotron 3.5 Lightning 30B-A3B (6 experts)
	// on an RTX 3090, alternated twice (2026-12-19): a 1,100-token prompt
	// 223.9 -> 172.5 ms of kernels, first token 0.30 -> 0.25 s; 4 streams
	// 242 -> 257 tok/s, a burst of 8 243 -> 256, agents 199 -> 214, the
	// other loads 1-3% up; its texts' perplexity against vLLM's within
	// ±1.3 points (finding 402).
	routedPlain := func(a arch, cuda bool, _ int) bool { return cuda && a.plain && a.routed >= 2 && a.routed <= 15 }
	out = append(out, fastPath{"MEMDOORLLM_GGML_EXPERT_SUM", "1", routedPlain})
	// A step of 25 to 40 replies on the few-row MMQ, as for Qwen4 below:
	// Muse Glimmer on an RTX 3090 at 35 streams (the working reserve its
	// self-check measured), alternated twice (2026-12-19): 40 short
	// prompts 452.4, 479.1 -> 484.7, 485.6 tok/s; one stream 41.1, 41.0
	// -> 41.1, 41.1; a burst of 8 204.9, 207.1 -> 206.4, 207.0. Over every
	// run 40 short is 452-480 without and 453-486 with: equal, no load lost
	// (findings 403, 404).
	out = append(out, fastPath{"MEMDOORLLM_MMQ_FEW_ROWS", "40", plain})
	// A step of 25 to 40 replies on the few-row MMQ, which upstream leaves
	// to MMQ past 24 (49% of a 40-row step's kernel time): alternated
	// twice, 40 short prompts 1,540 -> 1,620 tok/s, a burst of 40 prompts
	// of 1,100 tokens 1,057 -> 1,104; one stream and 12 short the same.
	out = append(out, fastPath{"MEMDOORLLM_MMQ_FEW_ROWS", "40", hyper})
	// Its mixers on ggml's hyper-connection ops, as llama.cpp's graph of
	// the model (ggml.hcOps): alternated twice, one stream 172.2 -> 181.8
	// tok/s, a burst of 8 prompts of 1,100 tokens 651 -> 720, 40 short
	// prompts 1,649 -> 1,715, 12 short 907 -> 943, a burst of 40 1,177 ->
	// 1,211, first token 5.84 -> 5.42 s. Next tokens against the reference:
	// KL 0.071 nats in one pass and 0.031 to 0.048 in chunks, where the
	// graph without them gives 0.032 and 0.049 to 0.069: within what the
	// rows of a pass change.
	out = append(out, fastPath{"MEMDOORLLM_GGML_HC_OPS", "1", hyper})
	// A cut of a result read where it lies by SiLU, Sigmoid and casts
	// (ggml.lazySlices): Qwen4-35B-A3B on an RTX 5090 (2026-12-20, finding
	// 425), a prompt graph 5,430 -> 5,300 nodes, the same greedy replies,
	// no load lower.
	out = append(out, fastPath{"MEMDOORLLM_GGML_LAZY_SLICES", "1", hyper})
	for _, k := range []string{"MEMDOORLLM_GGML_GQA_ROWS", "MEMDOORLLM_FUSE_PROJ", "MEMDOORLLM_GGML_GDN_INPLACE", "MEMDOORLLM_GGML_FEWER_COPIES",
		"MEMDOORLLM_GGML_CONV_UPDATE", "MEMDOORLLM_GGML_GDN_FUSE", "MEMDOORLLM_GGML_GDN_PROMPT", "MEMDOORLLM_GGML_FLASH_PROMPT", "MEMDOORLLM_GGML_GDN_MMA",
		"MEMDOORLLM_PASS_MARK", "MEMDOORLLM_ONE_END_MARK", "MEMDOORLLM_GGML_EMBED_ROWS", "MEMDOORLLM_MMQ_FEW", "MEMDOORLLM_GGML_GPU_SAMPLE", "MEMDOORLLM_GPU_PIPE"} {
		out = append(out, fastPath{k, "1", deltaNet})
	}
	// Inkling 2's projections and experts are Q4_1 as well: a step of 9 to
	// 24 rows on the few-row MMQ, 2 to 4% on short prompts (finding 278).
	out = append(out, fastPath{"MEMDOORLLM_MMQ_FEW", "1", relAttn})
	// And its steps of 25 to 40 rows, which upstream's kernel leaves to
	// MMQ: 28 short prompts 1,322 to 1,358 tok/s, 40 1,601 to 1,647, a
	// burst of 40 1,117 to 1,129 (finding 284). Not measured on the 27B.
	out = append(out, fastPath{"MEMDOORLLM_MMQ_FEW_ROWS", "40", relAttn})
	out = append(out,
		fastPath{"MEMDOORLLM_GGML_TOPK", topKDefault, deltaNet},
		fastPath{"MEMDOORLLM_PREFILL_ALL", "20", deltaNetFrom(6)},
		fastPath{"MEMDOORLLM_MOVE_ROWS", "1", deltaNetFrom(2)},
		fastPath{"MEMDOORLLM_ROOMY_ROWS", "1", deltaNetFrom(2)},
		// Rows that stay in place, as vLLM's state indexes: a conversation
		// that leaves keeps its row, held by its gates; a step runs over the
		// first rows and is launched ahead (findings 155 to 157).
		fastPath{"MEMDOORLLM_FIXED_ROWS", "1", deltaNetFrom(2)},
		fastPath{"MEMDOORLLM_HOLD_BY_GATE", "1", deltaNetFrom(2)},
		fastPath{"MEMDOORLLM_ROW_PREFIX", "1", deltaNetFrom(2)},
		// A step recorded again 32 tokens before its bucket ends, so that
		// a prompt read meanwhile keeps the steps between its slices
		// (finding 167).
		fastPath{"MEMDOORLLM_GGML_REPLAY_AHEAD", "32", deltaNetFrom(2)},
		// A prompt read in slices with a step of the replies between them:
		// any decoder that can tell a replayed step (Engine.replaysRows).
		fastPath{"MEMDOORLLM_PREFILL_SLICE", "512", func(a arch, cuda bool, parallel int) bool {
			return deltaNetFrom(2)(a, cuda, parallel) || relAttnFrom2(a, cuda, parallel)
		}},
		// Every prompt in slices on the Qwen3.5 family: slicing only while a
		// reply decodes and no prompt waits (Engine.slicesHelp), which gains
		// on Inkling 2, read 20 prompts at 132 tok/s for 163 on the 27B.
		fastPath{"MEMDOORLLM_SLICE_ALWAYS", "1", deltaNetFrom(2)},
		fastPath{"MEMDOORLLM_HOST_MARKS", "1", deltaNetFrom(2)},
		fastPath{"MEMDOORLLM_PARALLEL_SAMPLE", "1", func(a arch, cuda bool, parallel int) bool {
			return deltaNet(a, cuda, parallel) || relAttnFrom2(a, cuda, parallel)
		}},
		// Inkling 2's steps launched ahead as the 27B's: the embedding
		// looked up on the device, the tokens drawn there, the next step
		// queued before this one is read. With a top-k (serve's default 40):
		// a stream's rate at 8 streams 77.1 -> 79.1 tok/s, at 40 streams
		// 36.7 -> 38.7, one stream 171.6 -> 172.8 (finding 253).
		fastPath{"MEMDOORLLM_GGML_EMBED_ROWS", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_GGML_GPU_SAMPLE", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_GPU_PIPE", "1", relAttnFrom2},
		// Keys and values in cells shared by every row and taken a block
		// at a time (ggml_flash_attn_ext_rows), the pools kept for every
		// slot, an ended reply's row parked: a longer prompt no longer
		// rebuilds the pools. First token on a burst of 8 1.67 -> 1.42 s,
		// one stream 0.21 -> 0.18 s (finding 250).
		fastPath{"MEMDOORLLM_INKLING_CELLS", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_INKLING_PERM_ROWS", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_INKLING_PARK", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_GGML_FLATCONV", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_SHORTDOTS", "1", relAttn},
		// A prompt's relative attention by ggml's flash attention with the
		// bias indexed by distance: a burst of 40 prompts of 1,100 tokens
		// read in 265-305 ms each, not 348-420, 6% more tokens a second.
		// Servers ran out of device memory as often without it (findings
		// 169, 171, 172).
		fastPath{"MEMDOORLLM_GGML_REL_FA", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_MXFP8", "q8_0", relAttn},
		// Each expert's scale applied in the NVFP4 expert matmul's
		// epilogue: an 800-token prompt 126.8 -> 116.7 ms of GPU, the
		// server 5-7% on agents and short prompts (finding 187).
		fastPath{"MEMDOORLLM_GGML_EXPERT_SCALE", "1", relAttn},
		// 8,192 results recorded before a flush computes them, not 4,096:
		// each flush is a forced collection (2.4 ms median) and a blocking
		// compute. 64 short prompts 389.6-434.7 -> 451.2-482.6 tok/s, a burst
		// of 40 834.4-843.8 -> 854.7-886.7, peak memory 32.0 -> 31.1 GB
		// (finding 191).
		fastPath{"MEMDOORLLM_GGML_FLUSH", "8192", relAttn},
		// A prompt's caches in buffers kept and taken again, not allocated
		// and freed: the GPU waited 1.7 s of a burst of 40 prompts for
		// cudaMalloc and cudaFree; a burst of 40 661.3, 666.5 -> 706.0,
		// 705.3 tok/s, first token 11.24, 11.10 -> 9.36, 9.38 s (finding 201).
		fastPath{"MEMDOORLLM_GGML_CACHE_POOL", "1", relAttn},
		// The experts' weighted sum in llama.cpp's node order, which ggml-cuda
		// runs as one kernel: a prompt of 1,138 tokens 141.9 -> 136.1 ms of
		// kernels, one stream +2%, 40 prompts read 3% sooner (finding 203).
		fastPath{"MEMDOORLLM_GGML_MOE_REDUCE", "1", relAttn},
		// The message gates of a prompt mixed where h and the messages lie,
		// none of the three copies a layer between the tokens' order and
		// the gates': 40 prompts of 1,100 words 7.57-7.60 -> 7.16-7.18 s,
		// the burst of 8 and 8 agents the same (finding 205).
		fastPath{"MEMDOORLLM_GGML_GATES_IN_PLACE", "1", relAttn},
		// A prompt's relative attention takes q and gives its output in the
		// tokens' order, as vLLM's does: three copies a layer fewer. 40
		// prompts of 1,100 words 7.11-7.16 -> 6.86-6.88 s, the burst of 8
		// the same, 8 agents +1% (finding 206).
		fastPath{"MEMDOORLLM_GGML_REL_TOKENS", "1", relAttn},
		// A looped layer's message is llama.cpp's mix, which ggml-cuda runs
		// as one kernel: 40 prompts 6.85-6.88 -> 6.66-6.71 s, a burst of 8
		// and 8 agents +2% (finding 207).
		fastPath{"MEMDOORLLM_INKLING_MESSAGE_MIX", "1", relAttn},
		// The four cuts of a prompt's joint attention projection and the
		// picks of a depth mix's queries read as strided views: 40 prompts
		// 6.64-6.70 -> 6.57-6.62 s, a burst of 8 +1.4% (finding 208).
		fastPath{"MEMDOORLLM_GGML_SLICE_VIEWS", "1", relAttn},
		// A conv's zero tail made by the graph, not uploaded as a leaf the
		// host waits for: 40 prompts 6.61-6.69 -> 6.41-6.42 s (finding 210).
		fastPath{"MEMDOORLLM_GGML_GRAPH_ZEROS", "1", relAttn},
		// Embedding rows kept on the host once read, and the device's free
		// memory read with cudaMemGetInfo alone: 40 prompts 6.38-6.41 ->
		// 6.29-6.30 s, a burst of 8 +1.8%, 8 agents +2% (findings 211, 212).
		fastPath{"MEMDOORLLM_GGML_HOST_ROWS", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_FAST_FREE", "1", relAttn},
		// A new reply decodes in the first free row, the idle conversation
		// there taken back from the pools and moved, and fewer than four
		// rows are stepped as 1 or 2: one stream after other requests
		// 63.7-63.9 -> 124.2-124.6 tok/s, 4 streams and the rest within
		// spread (finding 215).
		fastPath{"MEMDOORLLM_IDLE_ROWS_BACK", "1", relAttn},
		// A conversation alone joins the pools and the recorded step the
		// one before it left: no step recorded again at each request, 25
		// to 35 ms before the first token (finding 239).
		fastPath{"MEMDOORLLM_INKLING_KEEP_EMPTY", "1", relAttn},
		fastPath{"MEMDOORLLM_INKLING_FIRST_POW2", "1", relAttn},
		// A decode step's short convolutions as one ssm_conv each, not a
		// product and a sum: 136 kernels a step fewer, one stream
		// 124.6-125.9 -> 128.1-128.5 tok/s, every cell +2% (finding 216).
		fastPath{"MEMDOORLLM_GGML_CONV_SSM", "1", relAttn},
		// One token's message gates [2D, 64] times s with the operands
		// swapped: cuBLAS, not one warp a row. One stream 128.4-128.6 ->
		// 132.4-133.1 tok/s (finding 217).
		fastPath{"MEMDOORLLM_GGML_GATES_SWAP", "1", relAttn},
		// One token's MLP gate in llama.cpp's nodes: ggml-cuda computes it
		// as loop_ctrl_down and loop_ctrl_up, about eight kernels fewer.
		// One stream 131.9-132.5 -> 135.4-135.9 tok/s (finding 218).
		fastPath{"MEMDOORLLM_GGML_LOOP_CTRL", "1", relAttn},
		// An f32 weight of few rows (the router, the gates' down) times 4 to
		// 8 rows as batches of one column: ggml-cuda's vector kernel, not
		// mul_mat_f's 32 rows a block. 4 streams 280.7-284.9 -> 309.6-314.2
		// tok/s, a burst of 8 +6%, 8 agents +5% (finding 219).
		fastPath{"MEMDOORLLM_GGML_THIN_ROWS", "1", relAttn},
		// The gates' down products of 17 to 64 rows as one product of the
		// gates stacked, not a cuBLAS batch on 3 thread blocks: 40 short
		// prompts 1,641-1,651 -> 1,685-1,695 tok/s, a burst of 40
		// 1,123-1,128 -> 1,141-1,146 (finding 289).
		fastPath{"MEMDOORLLM_GGML_GATES_STACK", "1", relAttn},
		// A prompt's attention taken in pieces writes each piece's result
		// once into the layer's output, not through a chain of concats
		// (finding 291).
		fastPath{"MEMDOORLLM_GGML_REL_JOIN", "1", relAttn},
		// A prompt's attention in one call a layer on rel-one.py's kernel,
		// vLLM's: the query heads of a key head together on tensor cores,
		// each query's distance to a key computed, no mask, no index, no
		// pieces. A lone read of 1,100 tokens 99.5 -> 86.1 ms (finding 303).
		fastPath{"MEMDOORLLM_GGML_REL_ONE", "1", relAttn},
		// A prompt's keys and values transposed and cast to the cache's f16
		// in one copy, not an f32 copy then a cast (finding 292).
		fastPath{"MEMDOORLLM_GGML_CAST_VIEWS", "1", relAttn},
		// A step's keys clipped and values normed, written into the cells as
		// one kernel, not a clip, a norm and two set_rows: 8 streams +0.65%,
		// 12 +0.59% (finding 345).
		fastPath{"MEMDOORLLM_GGML_KV_WRITE", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_CELL_ATTN", "1", relAttn},
		// The router's top 8 of 128 by one warp a row, not ggml's bitonic
		// argsort: 6.96 -> 1.97 us, 48 a step. One stream 132.8-134.6 ->
		// 139.9-140.4 tok/s, 4 streams +2.2% (finding 222).
		fastPath{"MEMDOORLLM_GGML_TOPK_WARP", "1", relAttn},
		// The router's sigmoid, bias, top 8, gather, sum, divide and scale
		// as two kernels, not seven: 2,705 -> 2,472 kernels a one-row step
		// (finding 236).
		fastPath{"MEMDOORLLM_GGML_ROUTE", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_ROUTE_ONE", "1", relAttn},
		// The experts' weighted sum as one kernel also where its result was
		// allocated over an input (through the pool, then a copy): which
		// layers that was followed the allocator, and a graph change moved
		// a layer's rounding (finding 237).
		fastPath{"MEMDOORLLM_GGML_MOE_REDUCE_TEMP", "1", relAttn},
		// The end of the message gates, a tanh, two multiplies and two
		// adds, as one kernel: 96 kernels a one-row step fewer, a prompt
		// read of 1,138 tokens 118.5 -> 113.9 ms of kernels (finding 238).
		fastPath{"MEMDOORLLM_GGML_GATE_TAIL", "1", relAttn},
		// The start of the message gates at decode, two norms, two
		// down projections and an add, as one kernel: 4 streams +2.2%,
		// a burst of 8 +0.9% (finding 358).
		fastPath{"MEMDOORLLM_GGML_GATE_DOWN", "1", relAttn},
		// A decode step's dynamic convolution, a gather, an add, the
		// products, the sum and the scale, as one kernel with the same
		// bits: 128 kernels a step fewer (finding 361).
		fastPath{"MEMDOORLLM_GGML_CONV_TAPS", "1", relAttn},
		// The queries' clips and the full layers' query scale in the cell
		// kernel: 112 kernels a step fewer, the same values to the bit;
		// 4 streams +2.7%, 12 short +2.0% (finding 359).
		fastPath{"MEMDOORLLM_GGML_CELL_UNIT", "1", relAttn},
		// The depth mix as one kernel also where its result was allocated
		// over an input, as MOE_REDUCE_TEMP for the experts' sum: 1 of a
		// step's 87 ran unfused, by the allocator (finding 238).
		fastPath{"MEMDOORLLM_GGML_DEPTH_MIX_TEMP", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_DEPTH_MIX_SPLIT", "48", relAttn},
		fastPath{"MEMDOORLLM_GGML_MMID_VEC_MAX", "4", relAttn},
		// A prompt's short convolution, the input added to it, the scale and
		// the residual as one kernel, three times a layer visit: 496 kernels
		// a prompt read fewer, 131.8 -> 129.5 ms for 1,138 tokens (finding
		// 240).
		fastPath{"MEMDOORLLM_GGML_CONV_ADD", "1", relAttn},
		// A conversation whose reply ends under the window is pooled with
		// no copy of its mark's window: 40 short prompts' first token
		// 1.50 -> 1.30 s (finding 244).
		fastPath{"MEMDOORLLM_INKLING_LAZY_MARKS", "1", relAttn},
		// Prompts read together keep their caches from one tensor of every
		// row's: 14 prompts were 12,000 kernels of a few values a forward
		// (finding 245).
		fastPath{"MEMDOORLLM_INKLING_FRESH_TAILS", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_CONV_WINDOW", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_CONV_PLUS", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_FA_LIVE", "1", relAttn},
		fastPath{"MEMDOORLLM_GGML_STAGE_INPUTS", "1", relAttn},
		// A recorded step's graph has a uid of its own: ggml-cuda launches
		// its CUDA graph without comparing its 9,000 nodes with the capture
		// first, 0.45 ms a step (finding 231).
		fastPath{"MEMDOORLLM_GGML_GRAPH_UID", "1", relAttn},
		// A prompt that parts fewer than 64 tokens past the mark its
		// session returns to gets no mark there: the mark was a forward of
		// its own, 22 to 30 ms of an agent's next prompt read of 100
		// (finding 232).
		fastPath{"MEMDOORLLM_MARK_GAP_TOKENS", "64", relAttn},
		// Under 17 rows a decode step's convolution windows shift as one
		// concat with the taps innermost, not flat (a concat with the
		// channels innermost and a transposed copy back): the same bits,
		// 4 streams 310.8-313.5 -> 332.8-336.1 tok/s (finding 220), a
		// 12-row step 17.79 -> 17.14 ms; even at 24 rows (finding 223).
		fastPath{"MEMDOORLLM_GGML_FLAT_SHIFT_ROWS", "17", relAttn},
		// The prompts of several conversations in one forward take one
		// flash attention over the conversations: 8 to 32 prompts of 100
		// tokens 2.6-3.2x faster than one at a time (finding 185).
		fastPath{"MEMDOORLLM_INKLING_PROMPT_ROWS", "1", relAttn},
		fastPath{"MEMDOORLLM_INKLING_ROWS", "1", relAttnFrom2},
		// The pooled rows' decode attention as ggml's flash attention over
		// the pool in place, the scores in shared memory: a step at 40 rows
		// 35.1-36.4 ms for 36.0-39.2, a burst of 40 600.7, 604.1 tok/s for
		// 546.8, 581.3 (finding 183).
		fastPath{"MEMDOORLLM_GGML_REL_FA_POOL", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_FIXED_ROWS", "1", relAttnFrom2},
		fastPath{"MEMDOORLLM_INKLING_HOST_MARKS", "1", relAttnFrom2},
		// A row's token from 256 candidates and their share of the softmax,
		// both taken on the device: Inkling 2's own sampling has no top-k,
		// and the host took an exponent of every logit of every row.
		fastPath{"MEMDOORLLM_GGML_TOPK", "256", relAttnFrom2},
		fastPath{"MEMDOORLLM_GGML_TOPK_PROBS", "1", relAttnFrom2},
	)
	return out
}()

// streamBytes is the device memory one stream takes on average at the
// streams measured best, by architecture: the memory left beside the
// weights on an RTX 5090 (33.7 GB as ggml reads it) over those streams and
// a half, so that the card gives them whatever its last digits. The 27B
// (16.05 GB of safetensors) at 20 streams, the most it ran in a burst with
// its marks in host memory (r58-r80); Inkling 2 Mini (17.31 GB) at 40
// (r78). One stream short of a burst is a cliff: at 19 streams the 20th of
// a burst of 20 waited for a whole reply, 380.3 tok/s against 670.2 (r80).
var streamBytes = map[arch]int64{
	{deltaNet: true}: perStream(33.7e9, 16.05e9, 20.5),
	{relAttn: true}:  perStream(33.7e9, 17.31e9, 40.5),
	// Qwen4-35B-A3B: 19.76 GB of its 31.26 GB go to the device (its n-gram
	// tables stay on the host). 40 requests of 1,100 tokens and 512 out
	// took 28.7 GB of the card at their peak (2026-12-16).
	{hyper: true}: perStream(33.7e9, 19.76e9, 40.5),
}

// kind is the architecture alone, as streamBytes is keyed: what a model
// holds and has measured (tokenBytes, stateBytes, working) left out.
func (a arch) kind() arch {
	return arch{deltaNet: a.deltaNet, relAttn: a.relAttn, hyper: a.hyper, plain: a.plain, routed: a.routed}
}

// perStream is a stream's share of the memory left beside the weights.
func perStream(device, weights, streams float64) int64 { return int64((device - weights) / streams) }

// maxStreams bounds the streams a default gives.
const maxStreams = 64

// defaultStreams is how many replies decode together when MEMDOORLLM_PARALLEL is
// not set: on a GPU, for an architecture measured batching, the memory left
// beside the weights over a stream's share of it; 1 elsewhere. A prompt
// that finds no room for its cache waits for a reply to end (#141).
func defaultStreams(a arch, device, weights int64) int {
	if a.plain {
		return plainStreams(a.tokenBytes, a.stateBytes, device, weights, a.reserve())
	}
	per, ok := streamBytes[a.kind()]
	if !ok || device <= 0 || device <= weights {
		return 1
	}
	return int(max(1, min(maxStreams, (device-weights)/per)))
}

// plainStreamTokens is the tokens a stream of a plain model has room for
// when its streams are counted: a short conversation's (40 short prompts
// and 256 out measured), its cache a token from the config (rule 7).
const plainStreamTokens = 2048

// plainMaxStreams bounds a plain model's default streams at the most
// measured: 40 (Mistral-7B on an RTX 5090).
const plainMaxStreams = 40

// plainStreams is the streams a plain model decodes together on a device:
// the memory left beside its weights and its working reserve over a stream's
// cache of plainStreamTokens and its state, at most plainMaxStreams; a
// prompt past the token budget waits for a reply to end. Granite 4.0 H
// Small by its attention's cache alone took 40, its 36 Mamba-2 layers'
// states 151 MB a stream beside, and its first prompt found no room.
func plainStreams(tokenBytes, stateBytes, device, weights, reserve int64) int {
	left := device - weights - reserve
	per := tokenBytes*plainStreamTokens + heldState(stateBytes)
	if per <= 0 || left <= 0 {
		return 1
	}
	return int(max(1, min(plainMaxStreams, left/per)))
}

// heldState is the device memory a stream's recurrent state takes at
// most: its own; its rows' first batched step stacks them inside its graph
// with the new states beside, a graph kept while the stacks are its
// results (qwen35.BatchDecoder.StepOn with rows held, as fixed rows hold
// the empty ones); and the next step's recording. Granite 4.0-H Small, 151
// MB a stream (RTX 5090, 2026-12-17): the first step's graph 5.2 GB for 27
// rows (1.3 states a row), the recording 2.7 GB for 19 (0.9), and at 2.5
// states counted 19 streams ran out of memory recording. Stacked ahead of
// the step (joinAhead, as rows held by none are), the 9B's one
// conversation alone gave other tokens: rule 1.
func heldState(stateBytes int64) int64 { return stateBytes * 7 / 2 }

// weightBytes is the size of a model's safetensors files.
func weightBytes(modelDir string) int64 {
	files, _ := filepath.Glob(filepath.Join(modelDir, "*.safetensors"))
	var n int64
	for _, f := range files {
		if fi, err := os.Stat(f); err == nil {
			n += fi.Size()
		}
	}
	return n
}

// defaultFastPaths is the value each fast path takes when its env var is
// not set, for a model of architecture a on a backend (cuda: ggml on an
// NVIDIA GPU) decoding up to parallel replies together.
func defaultFastPaths(cuda bool, a arch, parallel int) map[string]string {
	return fastPathsOver(cuda, a, parallel, gpuDevices())
}

// fastPathDevices is the fewest GPUs a model is split over for a fast path
// to be on, for those measured over several (finding 432).
var fastPathDevices = map[string]int{"MEMDOORLLM_ROW_GROUPS": 2}

// fastPathsOver is defaultFastPaths for a model split over devices GPUs:
// what an opening reads from MEMDOORLLM_GGML_DEVICES and a plan made
// before it is given (Explain).
func fastPathsOver(cuda bool, a arch, parallel, devices int) map[string]string {
	d := map[string]string{}
	for _, f := range fastPaths {
		if f.on(a, cuda, parallel) && devices >= fastPathDevices[f.env] {
			d[f.env] = f.value
		}
	}
	return d
}

// defaultPrefillAll is MEMDOORLLM_PREFILL_ALL's default as resolved (Open): 0
// leaves it to the server's own (one a round).
var defaultPrefillAll int

// DefaultPrefillAll is how many waiting requests a server begins in one
// round when MEMDOORLLM_PREFILL_ALL is not set, as memdoorllm resolved it for the
// model it opened: 0 for the server's own default.
func DefaultPrefillAll() int { return defaultPrefillAll }

// applyFastPath turns on the default k=v: a switch of this package or of
// another one, or the env var itself for a switch read where it acts, at
// each call (os.Setenv). A default read there that is not set here is
// printed on and stays off: MEMDOORLLM_GGML_REL_FA did, from #234 on.
func applyFastPath(k, v string, n int) {
	switch k {
	case "MEMDOORLLM_GGML_TOPK":
		candidatesNow = n
	case "MEMDOORLLM_PARALLEL_SAMPLE":
		qwen.ParallelSample = true
	case "MEMDOORLLM_FUSE_PROJ":
		qwen.FuseProjections = true
	case "MEMDOORLLM_MOVE_ROWS":
		engine.MoveRows = true
	case "MEMDOORLLM_ROOMY_ROWS":
		engine.RoomyRows = true
	case "MEMDOORLLM_ONE_END_MARK":
		qwen.SetOneEndMark(true)
	case "MEMDOORLLM_HOST_MARKS":
		qwen35.SetHostMarks(true)
	case "MEMDOORLLM_FIXED_ROWS":
		fixedRows = true
	case "MEMDOORLLM_INKLING_PERM_ROWS":
		permRows = true
	case "MEMDOORLLM_INKLING_HOST_MARKS":
		inkling2.SetHostMarks(true)
	case "MEMDOORLLM_GGML_EXPERT_SUM", "MEMDOORLLM_GGML_FLATCONV", "MEMDOORLLM_GGML_SHORTDOTS", "MEMDOORLLM_GGML_MXFP8", "MEMDOORLLM_INKLING_ROWS", "MEMDOORLLM_GGML_REL_FA", "MEMDOORLLM_GGML_REL_FA_POOL",
		"MEMDOORLLM_GGML_EXPERT_SCALE", "MEMDOORLLM_INKLING_PROMPT_ROWS", "MEMDOORLLM_GGML_CACHE_POOL",
		"MEMDOORLLM_POOLED_KEYS", "MEMDOORLLM_GGML_MEAN_POOL", "MEMDOORLLM_GGML_INDEX_MASK", "MEMDOORLLM_GGML_HC_OPS", "MEMDOORLLM_GGML_MOE_REDUCE", "MEMDOORLLM_GGML_ROUTE", "MEMDOORLLM_GGML_ROUTE_ONE", "MEMDOORLLM_GGML_MOE_REDUCE_TEMP", "MEMDOORLLM_GGML_GATE_TAIL", "MEMDOORLLM_GGML_GATE_DOWN", "MEMDOORLLM_GGML_CONV_TAPS", "MEMDOORLLM_GGML_CELL_UNIT", "MEMDOORLLM_GGML_DEPTH_MIX_TEMP", "MEMDOORLLM_GGML_DEPTH_MIX_SPLIT", "MEMDOORLLM_GGML_MMID_VEC_MAX", "MEMDOORLLM_GGML_CONV_PLUS", "MEMDOORLLM_GGML_CONV_ADD", "MEMDOORLLM_INKLING_FRESH_TAILS", "MEMDOORLLM_INKLING_LAZY_MARKS", "MEMDOORLLM_INKLING_KEEP_EMPTY", "MEMDOORLLM_GGML_GATES_IN_PLACE", "MEMDOORLLM_GGML_REL_TOKENS", "MEMDOORLLM_INKLING_MESSAGE_MIX", "MEMDOORLLM_GGML_SLICE_VIEWS", "MEMDOORLLM_GGML_GRAPH_ZEROS", "MEMDOORLLM_GGML_HOST_ROWS", "MEMDOORLLM_GGML_FAST_FREE", "MEMDOORLLM_IDLE_ROWS_BACK", "MEMDOORLLM_INKLING_FIRST_POW2", "MEMDOORLLM_GGML_CONV_SSM", "MEMDOORLLM_GGML_GATES_SWAP", "MEMDOORLLM_GGML_LOOP_CTRL", "MEMDOORLLM_GGML_THIN_ROWS", "MEMDOORLLM_GGML_GATES_STACK", "MEMDOORLLM_GGML_REL_JOIN", "MEMDOORLLM_GGML_REL_ONE", "MEMDOORLLM_GGML_CAST_VIEWS", "MEMDOORLLM_GGML_KV_WRITE", "MEMDOORLLM_GGML_CELL_ATTN", "MEMDOORLLM_GGML_FLAT_SHIFT_ROWS", "MEMDOORLLM_GGML_TOPK_WARP", "MEMDOORLLM_GGML_CONV_WINDOW", "MEMDOORLLM_GGML_FA_LIVE", "MEMDOORLLM_GGML_STAGE_INPUTS", "MEMDOORLLM_GGML_GRAPH_UID", "MEMDOORLLM_MARK_GAP_TOKENS", "MEMDOORLLM_INKLING_CELLS", "MEMDOORLLM_INKLING_PARK", "MEMDOORLLM_CELLS":
		// Read where they act, at each call.
		os.Setenv(k, v)
	case "MEMDOORLLM_SHARE_BLOCKS":
		qwen35.ShareBlocks = true
	case "MEMDOORLLM_PASS_MARK":
		qwen.SetPassMark(true)
	case "MEMDOORLLM_PREFILL_ALL":
		defaultPrefillAll = n
	case "MEMDOORLLM_HOLD_BY_GATE":
		engine.HoldByGate = true
	case "MEMDOORLLM_ROW_PREFIX":
		engine.RowPrefix = n
	case "MEMDOORLLM_PREFILL_SLICE":
		prefillSlice = n
	case "MEMDOORLLM_SLICE_ALWAYS":
		sliceAlways = true
	case "MEMDOORLLM_GPU_PIPE":
		engine.GPUPipe = true
	case "MEMDOORLLM_ROW_GROUPS":
		rowGroups = n
	}
}

// unsetFastPaths is the defaults d whose env var lookup does not find set:
// an env var set, to 0 among others, decides its fast path.
func unsetFastPaths(d map[string]string, lookup func(string) (string, bool)) map[string]string {
	out := map[string]string{}
	for k, v := range d {
		if _, set := lookup(k); !set {
			out[k] = v
		}
	}
	return out
}

// affine8Share is the share of the device's room past the weights that the
// 8-bit weights may take more as f16 and still be kept as f16.
const affine8Share = 0.10

// affine8Values is the values of the checkpoint's 8-bit affine weights a
// backend may keep at 8.5 bits (ggml's affine8): matrices of 8-bit words
// with scales beside them, as the config's quantization names them.
func affine8Values(st *safetensors.File, cfg qwen.Config) int64 {
	var n int64
	for _, name := range st.Names() {
		base, ok := strings.CutSuffix(name, ".scales")
		if !ok || cfg.QuantModeFor(base) != "" {
			continue
		}
		if gs, bits := cfg.QuantFor(base); bits != 8 || gs%32 != 0 {
			continue
		}
		if dt, shape, err := st.Info(base + ".weight"); err == nil && dt == "U32" && len(shape) == 2 {
			n += int64(shape[0]) * int64(shape[1]) * 4 // four 8-bit values a word
		}
	}
	return n
}

// heldSize is the bytes tensor name of st takes on a GPU once ggml's packed
// has repacked it at its first use: an affine 4-bit weight in groups of a
// multiple of 32 becomes Q4_1, 20 bytes a block of 32 (5 bits a value
// against the checkpoint's 4 and a scale and a bias a group of 64: 4.5),
// and its scales and biases are freed with its words (dropPacked); one of
// other bits but 8 becomes f16, 2 bytes a value. An 8-bit weight keeps its
// 8.5 bits, or is f16 by affine8AsF16, counted there; another mode (mxfp4)
// its own; a weight whose rows are gathered (the embedding) keeps its words
// beside a repack, not counted here. Qwen4-35B-A3B's 17.51 GB of 4-bit
// words held 20,870.6 MiB as Q4_1 on an RTX 3090, the 21.88 GB this gives,
// where its checkpoint's 19.74 GB was counted and 11 streams ran out of
// memory (#502).
func heldSize(st *safetensors.File, cfg qwen.Config, name string) int64 {
	n := st.HeldBytes(name)
	i := strings.LastIndexByte(name, '.')
	if i < 0 {
		return n
	}
	base, last := name[:i], name[i+1:]
	if cfg.QuantModeFor(base) != "" {
		return n
	}
	gs, bits := cfg.QuantFor(base)
	if bits <= 0 || bits == 8 || st.Size(base+".scales") == 0 {
		return n
	}
	dt, shape, err := st.Info(base + ".weight")
	if err != nil || dt != "U32" {
		return n
	}
	switch last {
	case "scales", "biases":
		return 0
	case "weight":
		values := int64(32 / bits)
		for _, d := range shape {
			values *= int64(d)
		}
		if bits == 4 && gs%32 == 0 {
			return values / 32 * 20
		}
		return values * 2
	}
	return n
}

// notOnDevice is the weights of a described model the device never holds,
// their bytes and their names or prefixes: the n-gram tables read on the
// host, and what lies outside the text stack (other), a vision tower, which
// nothing here loads. Muse Glimmer 1.5's 3.8 GB of it, counted, left a 24 GB
// card room for one reply of 256 tokens. A draft layer (mtp.) in
// the model's own files is one: the one loaded has a file of its own
// (qwen35.DraftFile), not in st.
func notOnDevice(st *safetensors.File, d blocks.Model) (bytes, other int64, names []string) {
	if d.NGram != nil || d.EngramTable.Kind != "" {
		bytes, names = qwen35.HostBytes(st, d), qwen35.HostTables(d)
	}
	for _, name := range st.Names() {
		if !strings.HasPrefix(name, d.Prefix) {
			other += st.Size(name)
			names = append(names, name)
		}
	}
	return bytes + other, other, names
}

// repackBytes is what the model's weights the device holds take on a GPU
// past their bytes in the checkpoint (heldSize); host is the prefixes of
// the tensors the device never holds (notOnDevice), skipped.
func repackBytes(st *safetensors.File, cfg qwen.Config, host []string) int64 {
	var n int64
names:
	for _, name := range st.Names() {
		for _, h := range host {
			if strings.HasPrefix(name, h) {
				continue names
			}
		}
		n += heldSize(st, cfg, name) - st.Size(name)
	}
	return n
}

// deviceWeightBytes is the bytes the model's weights take on a GPU: the
// checkpoint's, less the n-gram tables read on the host (hostBytes, its
// tables' prefixes host), repacked (repackBytes). The one count the
// streams, the token budget, the 8-bit weights' form and a plan (Explain)
// read.
func deviceWeightBytes(modelDir string, st *safetensors.File, cfg qwen.Config, host []string, hostBytes int64) int64 {
	return weightBytes(modelDir) - hostBytes + repackBytes(st, cfg, host)
}

// affine8AsF16 is whether the 8-bit weights, values of them, are kept as
// f16: when the bytes f16 takes more than 8.5 bits are under affine8Share
// of the device's room past the weights. The f16 product is one multiply
// where affine8's is a row sum, a multiply and a concat more, 0.8 ms of a
// 40-row step of gpt-oss-20b on an RTX 5090 (15.1 -> 15.9 ms), and 5% of
// one stream and 10% of a burst of 40 on Qwen3.5-0.8B-8bit; 8.5 bits are
// what lets Qwen3.8-27B-8bit fit (54 GB as f16). Finding 427, #466.
func affine8AsF16(values, device, weights int64) (more int64, f16 bool) {
	more = values * (16*2 - 17) / 16 // 2 bytes a value against 8.5 bits
	return more, values > 0 && device > weights && float64(more) <= affine8Share*float64(device-weights)
}

// resolveAffine8 keeps the model's 8-bit weights as f16 where the device
// has the room (affine8AsF16), before the model loads, on CUDA, when
// MEMDOORLLM_GGML_AFFINE8 is not set; elsewhere each weight is decided by
// the input it first multiplies (ggml's affine8Reads). It prints the choice.
func resolveAffine8(b engine.Backend, st *safetensors.File, cfg qwen.Config, weights int64) {
	if _, set := envvar.Lookup("MEMDOORLLM_GGML_AFFINE8"); set {
		return
	}
	c, cuda := b.(interface{ IsCUDA() bool })
	d, sized := b.(interface{ DeviceTotal() int64 })
	s, sets := b.(interface{ SetAffine8(bool) })
	if !cuda || !c.IsCUDA() || !sized || !sets {
		return
	}
	device := d.DeviceTotal()
	more, f16 := affine8AsF16(affine8Values(st, cfg), device, weights)
	if more == 0 {
		return
	}
	if f16 {
		s.SetAffine8(false)
		fmt.Fprintf(os.Stderr, "memdoorllm: the 8-bit weights are kept as f16: %.1f GB more than 8.5 bits, under %.0f%% of the device's %.1f GB past the weights (MEMDOORLLM_GGML_AFFINE8=1 keeps 8.5 bits)\n",
			float64(more)/1e9, 100*affine8Share, float64(device-weights)/1e9)
		return
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: the 8-bit weights are kept at 8.5 bits where their first input allows: f16 would take %.1f GB more, past %.0f%% of the device's %.1f GB past the weights (MEMDOORLLM_GGML_AFFINE8=0 keeps f16)\n",
		float64(more)/1e9, 100*affine8Share, float64(device-weights)/1e9)
}

// severalDevices reports whether b holds a model over more than one device.
func severalDevices(b engine.Backend) bool {
	d, ok := b.(interface{ Devices() int })
	return ok && d.Devices() > 1
}

// resolveFastPaths turns on, before the model loads, the fast paths
// measured better for this backend and model, each one whose env var is
// not set (an env var set, to 0 among others, decides it). It prints what
// it turned on.
func resolveFastPaths(b engine.Backend, a arch, modelType string) {
	cuda := false
	if c, ok := b.(interface{ IsCUDA() bool }); ok {
		cuda = c.IsCUDA()
	}
	var on []string
	for k, v := range unsetFastPaths(defaultFastPaths(cuda, a, parallel), os.LookupEnv) {
		if k == "MEMDOORLLM_CELLS" && severalDevices(b) {
			// The store of a model on several devices, each layer's on its
			// own, is tested on two CPU devices, which read each other's
			// memory: until it has run on two GPUs it is asked for
			// (MEMDOORLLM_CELLS=auto), and the conversations stay in pools.
			continue
		}
		n, _ := strconv.Atoi(v)
		applyFastPath(k, v, n)
		if ggmlFastPath != nil {
			ggmlFastPath(k, true, n)
		}
		on = append(on, k+"="+v)
	}
	if len(on) > 0 {
		sort.Strings(on)
		fmt.Fprintf(os.Stderr, "memdoorllm: fast paths on by default for %s on %s, %d streams (docs/flags.md; set one to 0 to turn it off): %s\n",
			modelType, "CUDA", parallel, strings.Join(on, " "))
	}
}

// resolveStreams sets the replies decoded together, before the model loads,
// when MEMDOORLLM_PARALLEL is not set (defaultStreams), and prints it.
func resolveStreams(b engine.Backend, a arch, weights int64) {
	d, ok := b.(interface{ DeviceTotal() int64 })
	if !ok {
		return
	}
	device := d.DeviceTotal()
	if _, set := envvar.Lookup("MEMDOORLLM_PARALLEL"); set {
		if _, kept := envvar.Lookup("MEMDOORLLM_IDLE_KEEP"); !kept {
			if n := defaultStreams(a, device, weights); n > 1 && n < parallel {
				idleKeep = n
			}
		}
		return
	}
	if n := defaultStreams(a, device, weights); n > 1 {
		parallel = n
		fmt.Fprintf(os.Stderr, "memdoorllm: %d streams by default (%.1f GB of device memory, %.1f GB of weights; MEMDOORLLM_PARALLEL=N sets them)\n",
			n, float64(device)/1e9, float64(weights)/1e9)
	}
}

// resolveMeasured sets the streams and the token budget from the memory
// model fitted to this checkpoint's loads on these cards (PlanStats, kept by
// memdoorllm analyze), where there is one and the environment sets neither:
// the constants above are one model's figures on one card, and a card they
// were not measured on got streams it could not hold (#488, #502). It
// reports whether it did. Without statistics nothing changes.
// streamFloor is MEMDOORLLM_STREAM_TOKS: the fewest tokens a second one
// stream decodes at, 0 for none asked. A server that counts its streams
// (no MEMDOORLLM_PARALLEL) takes no more than ANALYZE measured holding it.
func streamFloor() float64 { return float64(envFloat32("MEMDOORLLM_STREAM_TOKS", 0)) }

// streamsAtRate is streams, or fewer: the most streams whose measured
// load (a burst of 2,048-token prompts or the shortest longer, at main's
// settings) decoded one stream at floor tok/s or more, and why. The
// memory's count stands with no floor and with no such load measured: a
// rate is promised only from a measurement (SLA). One stream stays when no
// load held the floor.
func (s PlanStats) streamsAtRate(streams int, floor float64) (int, string) {
	if floor <= 0 || streams <= 1 {
		return streams, ""
	}
	n, _, why := s.streamsFor(SLA{Load: "burst", StreamTokS: floor}, plainStreamTokens)
	switch {
	case n == 0 && strings.HasPrefix(why, "no "):
		return streams, "" // nothing measured
	case n == 0:
		return 1, fmt.Sprintf("no load measured decodes one stream at %.0f tok/s (%s)", floor, why)
	case n < streams:
		return n, fmt.Sprintf("%d is the most measured decoding one stream at %.0f tok/s or more", n, floor)
	}
	return streams, ""
}

// unfitKept opens resolveMeasured's reason when statistics were kept and
// give no memory model, as against none kept.
const unfitKept = "kept, and no model of them: "

func resolveMeasured(b engine.Backend, a arch, modelDir string, stateBytes int64) (applied, fitted bool, why string) {
	if !statsModelled(b, a) {
		return false, false, ""
	}
	devices := 1
	if n, ok := b.(interface{ Devices() int }); ok {
		devices = n.Devices()
	}
	device := b.(interface{ DeviceTotal() int64 }).DeviceTotal()
	stats := LoadPlanStats(modelDir, device, devices)
	m, why, ok := stats.MemModel(a.tokenBytes, stateBytes)
	if !ok {
		if len(stats.Points) >= minFitPoints(stateBytes) {
			// ANALYZE ran, and its loads give no model: running it again
			// measures the same loads. The defaults serve (unfitKept).
			why = unfitKept + why
		}
		return false, false, why
	}
	_, streamsSet := envvar.Lookup("MEMDOORLLM_PARALLEL")
	_, budgetSet := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET")
	if !streamsSet {
		parallel = m.streams(device, a.tokenBytes, stateBytes, plainStreamTokens)
		if n, why := stats.streamsAtRate(parallel, streamFloor()); n < parallel {
			fmt.Fprintf(os.Stderr, "memdoorllm: %d streams, not the %d the memory holds: %s (MEMDOORLLM_STREAM_TOKS)\n", n, parallel, why)
			parallel = n
		}
	}
	if !budgetSet {
		// The room with no state taken: each reply decoding takes its own
		// (stateTokens) when it begins. A budget less the most streams'
		// states held 4 replies of 7,500 tokens to 2 where the device, as
		// measured, held 4 of 8,448 (Qwen4-35B-A3B, RTX 3090: 19,565
		// tokens at 7 streams' states, 38,764 at 4's).
		tokenBudget = m.tokenBudget(device, a.tokenBytes, stateBytes, 0)
		if per := m.TokenCopies * float64(a.tokenBytes); per > 0 {
			stateTokens = int(math.Ceil(m.StateCopies * float64(stateBytes) / per))
		}
		if _, set := envvar.Lookup("MEMDOORLLM_ROWS_IN_PLACE_TOKENS"); !set && rowsInPlaceTokens > 0 {
			rowsInPlaceTokens = m.tokenBudget(device, a.tokenBytes, stateBytes, parallel)
		}
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: %d streams and %d tokens decoding together less %d a reply for its states (%d at %d streams), from this checkpoint's %d loads measured on this card (%.2f GB working, %.1f states and %.1f caches a token a stream; memdoorllm analyze show; MEMDOORLLM_PLAN_STATS=0 for the constants)\n",
		parallel, tokenBudget, stateTokens, tokenBudget-parallel*stateTokens, parallel, m.Points, float64(m.Working)/1e9, m.StateCopies, m.TokenCopies)
	return !streamsSet || !budgetSet, true, ""
}

// setParam sets a planner's parameter k to v in this process, either way
// (applyFastPath only turns one on), for ANALYZE to measure its values one
// after another and the server to run the value chosen. false: k is read
// once, at start (the cache's type, a package's switch read at init), or
// not by the engine (a server's arrivals): one process cannot measure it.
func setParam(k, v string) bool {
	n, _ := strconv.Atoi(v)
	switch k {
	case "MEMDOORLLM_PREFILL_SLICE":
		prefillSlice = n
	case "MEMDOORLLM_PREFILL_ALL":
		defaultPrefillAll = n
	case "MEMDOORLLM_FIXED_ROWS":
		fixedRows = v == "1"
	case "MEMDOORLLM_GGML_TOPK":
		candidatesNow = n
		if ggmlFastPath != nil {
			ggmlFastPath(k, true, n)
		}
	case "MEMDOORLLM_MMQ_FEW_ROWS", "MEMDOORLLM_GGML_JIT_FUSE":
		if ggmlFastPath == nil {
			return false
		}
		ggmlFastPath(k, v == "1", n)
	default:
		return false
	}
	os.Setenv(k, v)
	return true
}

// resolveChoices runs, for each parameter the planner resolves and no env
// var sets, the value this checkpoint's statistics on this card chose
// (PlanStats.Choices); one they do not resolve keeps its default.
func resolveChoices(b engine.Backend, a arch, modelDir string) {
	devices := 1
	if n, ok := b.(interface{ Devices() int }); ok {
		devices = n.Devices()
	}
	device := b.(interface{ DeviceTotal() int64 }).DeviceTotal()
	var on []string
	for _, c := range LoadPlanStats(modelDir, device, devices).Choices(a, parallel, devices) {
		if _, set := envvar.Lookup(c.Env); set || c.Chosen == c.Default {
			continue
		}
		if setParam(c.Env, c.Chosen) {
			on = append(on, c.Env+"="+c.Chosen+" ("+c.Why+")")
		}
	}
	if len(on) > 0 {
		fmt.Fprintf(os.Stderr, "memdoorllm: chosen from this checkpoint's statistics on this card (memdoorllm analyze show): %s\n", strings.Join(on, "; "))
	}
}

// statsModelled reports whether statistics model a's memory on b: a
// device whose memory is read, a cache a token, not Inkling 2's relative
// attention (its pool is counted otherwise), and MEMDOORLLM_PLAN_STATS not 0.
func statsModelled(b engine.Backend, a arch) bool {
	d, ok := b.(interface{ DeviceTotal() int64 })
	return ok && d.DeviceTotal() > 0 && !a.relAttn && a.tokenBytes > 0 && envvar.Getenv("MEMDOORLLM_PLAN_STATS") != "0"
}

// bothSet reports whether the streams and the budget are both set by hand.
func bothSet() bool {
	_, streams := envvar.Lookup("MEMDOORLLM_PARALLEL")
	_, budget := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET")
	return streams && budget
}

// idleKeep is the most conversations no reply holds that stay on the device
// when more streams are set than the formula gives (defaultStreams): the
// least recently used past it are dropped before prompts begin, and read
// again at their next call (dropIdle). 0: no bound. At 40 streams of the
// 27B, idle conversations held what the formula gives 20 streams, and the
// prompts that came after them moved them to host memory, 18 to 107 ms
// each: 20 arrivals 0.5 s apart 2% slower than at 20 streams, 4 prompts of
// ~16k tokens 12% (finding 385). MEMDOORLLM_IDLE_KEEP=N sets it, 0 none.
var idleKeep = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_IDLE_KEEP"))
	return n
}()

// recountStreams counts a described model's default streams and token
// budget again after its self-check, the device's bytes in use then in
// place of the checkpoint's (resolveStreams), and lowers them when they
// come out fewer. GLM-4.7-Flash held 20.2 GB after it, for 16.9 GB of
// weights: its 6 streams by the checkpoint ran out of memory at the
// second prompt. A plain model's working reserve is the one its self-check
// measured (peak, measuredWorking). Fast paths keep what the first count
// turned on.
func recountStreams(b engine.Backend, a arch, cfg qwen.Config, peak int64) {
	d, ok := b.(interface {
		DeviceTotal() int64
		DeviceFree() int64
	})
	if !ok {
		return
	}
	total, free := d.DeviceTotal(), d.DeviceFree()
	if total <= 0 || free < 0 || cellsHeld {
		return // cellsHeld: the store was sized from the device, and is in use on it
	}
	used := total - free
	if a.hyper && a.stateBytes > 0 {
		a.recountHyper(total, used)
		return
	}
	if a.plain {
		a.working = measuredWorking(peak)
	}
	if _, set := envvar.Lookup("MEMDOORLLM_PARALLEL"); !set && parallel > 1 {
		if n := max(1, defaultStreams(a, total, used)); n < parallel {
			parallel = n
			fmt.Fprintf(os.Stderr, "memdoorllm: %d streams by default after the self-check (%.1f GB in use, %.1f GB kept for a prompt's work; MEMDOORLLM_PARALLEL=N sets them)\n", n, float64(used)/1e9, float64(a.reserve())/1e9)
		}
	}
	if _, set := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET"); !set && tokenBudget > 0 {
		if n := defaultTokenBudget(a, cfg, total, used); n > 0 && n < tokenBudget {
			tokenBudget = n
			if _, set := envvar.Lookup("MEMDOORLLM_ROWS_IN_PLACE_TOKENS"); !set && rowsInPlaceTokens > 0 {
				rowsInPlaceTokens = n * 3 / 2
			}
			fmt.Fprintf(os.Stderr, "memdoorllm: the replies decoding together hold up to %d tokens after the self-check\n", n)
		}
	}
}

// hyperStreams is the streams a model on streams (Qwen4's) decodes together
// on devices of total bytes, used of them in use after its self-check: the
// room left over a stream's cache of plainStreamTokens and its recurrent
// state held hyperStateCopies times, at most plainMaxStreams. Over several
// devices total and used are every device's, so the streams grow with them.
func hyperStreams(tokenBytes, stateBytes, total, used int64) int {
	per := tokenBytes*plainStreamTokens + stateBytes*hyperStateCopies/2
	if per <= 0 || total <= used {
		return 1
	}
	return int(max(1, min(plainMaxStreams, (total-used)/per)))
}

// hyperStateCopies is twice the states a conversation of Qwen4 holds on the
// device at most: its own, its mark, and a share of a join's stack. One RTX
// 3090 beside Qwen4-35B-A3B (23.0 of 25.3 GB in use after the self-check,
// 66.2 MB a state), a burst of 40 (2026-12-21): 13 conversations held 1,749
// MiB of states, 2.14 each; 12 streams served a burst of 40, 16 failed the
// engine. 2.5 states and 2,048 tokens' cache, 212.6 MB a stream, give 10,
// which served every load (finding 433).
const hyperStateCopies = 5

// recountHyper counts a model on streams' default streams and token budget
// from its config and the devices' memory in use after its self-check
// (hyperCounts), lowering them when they come out fewer: an RTX 5090's
// share (streamBytes) gave one RTX 3090 16 streams, and a burst of 40
// failed the engine (#488).
func (a arch) recountHyper(total, used int64) {
	_, streamsSet := envvar.Lookup("MEMDOORLLM_PARALLEL")
	_, budgetSet := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET")
	n, budget := a.hyperCounts(total, used, parallel, tokenBudget, streamsSet, budgetSet)
	if n != parallel {
		parallel = n
		fmt.Fprintf(os.Stderr, "memdoorllm: %d streams by default after the self-check (%.1f of %.1f GB in use; %.1f MB a stream: %d tokens' cache, %.1f states of %.1f MB; MEMDOORLLM_PARALLEL=N sets them)\n",
			n, float64(used)/1e9, float64(total)/1e9, float64(a.tokenBytes*plainStreamTokens+a.stateBytes*hyperStateCopies/2)/1e6,
			plainStreamTokens, float64(hyperStateCopies)/2, float64(a.stateBytes)/1e6)
	}
	if budget != tokenBudget {
		tokenBudget = budget
		fmt.Fprintf(os.Stderr, "memdoorllm: the replies decoding together hold up to %d tokens after the self-check\n", tokenBudget)
	}
}

// hyperCounts is the streams and the token budget a model on streams keeps
// once its self-check has run, total bytes on its devices and used of them
// in use then: streams lowered to hyperStreams, and the budget lowered to
// the tokens the room left holds once the streams' states are counted. The
// opening's budget (resolveHyperBudget) counts a 4 GB working reserve, which
// one RTX 3090 beside Qwen4-35B-A3B's 21.93 GB of weights never has: it is
// 0 there, and this sets it (#502). Either count set by hand stays.
func (a arch) hyperCounts(total, used int64, streams, budget int, streamsSet, budgetSet bool) (int, int) {
	if !streamsSet && streams > 1 {
		streams = min(streams, hyperStreams(a.tokenBytes, a.stateBytes, total, used))
	}
	if !budgetSet && a.tokenBytes > 0 {
		// The streams' states first: the tokens share what is left.
		left := total - used - int64(max(streams, 1))*a.stateBytes*hyperStateCopies/2
		if n := max(int(max(0, left)/a.tokenBytes), plainStreamTokens); budget == 0 || n < budget {
			budget = n
		}
	}
	return streams, budget
}

// tokenBudget is the most tokens the replies decoding together may hold, a
// prompt and the most its reply may add each (Engine.BeginChat), 0 for no
// bound: a request past it waits for a reply to end. Set when a model opens
// (resolveTokenBudget), MEMDOORLLM_TOKEN_BUDGET=N sets it, 0 turns it off.
var tokenBudget int

// rowTokenBytes is the open model's cache bytes a token (archDefaults's
// tokenBytes), 0 when its description does not say.
var rowTokenBytes int64

// stateTokens is the tokens of tokenBudget one reply's states take beside
// its own tokens, where the budget comes from the memory measured
// (resolveMeasured): BeginChat counts it for each reply decoding and the
// one beginning. 0 where the budget already counts the streams' states.
var stateTokens int

// rowsInPlaceTokens is the most tokens the rows stacked may have room for
// in place, each as long as the longest conversation and the pools' spare
// (Engine.placeRows): half of what the device has left past the weights,
// tokenBudget x 3/2, unless MEMDOORLLM_ROWS_IN_PLACE_TOKENS sets it; 0 for
// no bound. 20 rows of 5,304 tokens (106k) ran and 20 of 6,304 (126k)
// failed with 207k left (RTX 5090, the 27B).
var rowsInPlaceTokens int

// workingBytes is the device memory a step and a prompt's chunk take beside
// the weights and the caches: a step after a row joins asked for up to 3.2
// GB of results at 8 agents of the 27B (r90).
const workingBytes = 4e9

// defaultTokenBudget is the tokens the device holds for a model of
// architecture a beside its weights and workingBytes: a token's keys and
// values in the full attention layers, three times (a conversation's
// caches, the batch's results while it stacks them, and the pools they are
// stacked into). The 27B on an RTX 5090: 69k. 8 agents of conversations of
// 10k to 26k tokens, at 8 and 6 streams, failed steps (14 and 5 errors, r90);
// with twice (104k) 3 errors were left (r92): 8 conversations of ~10k joined
// together, and stacking them asked for 7.1 GB of results. Every
// architecture with keys and values a layer has one, known when the model
// opens as vLLM knows its blocks: a dense model's layers all hold them
// (the factor of three is the 27B's, not measured there). 0 for Inkling 2,
// whose budget is in bytes (resolvePoolBudget), and on the CPU.
func defaultTokenBudget(a arch, cfg qwen.Config, device, weights int64) int {
	return tokenBudgetAt(a, cfg, device, weights, parallel)
}

// tokenBudgetAt is defaultTokenBudget for streams replies decoded
// together, which a plain model's states are counted over: the one formula
// a model's opening and its plan (Explain) both read.
func tokenBudgetAt(a arch, cfg qwen.Config, device, weights int64, streams int) int {
	if a.hyper {
		return 0 // its own (resolveHyperBudget)
	}
	if a.plain {
		// The streams' states first: the tokens share what is left.
		return tokenBudgetFor(a.tokenBytes, device, weights+int64(max(streams, 1))*heldState(a.stateBytes), a.reserve())
	}
	if a.relAttn || device <= 0 || cfg.Layers <= 0 || cfg.NKVHeads <= 0 || cfg.HeadDim <= 0 {
		return 0
	}
	perToken := int64(cfg.Layers) * 2 * int64(cfg.NKVHeads) * int64(cfg.HeadDim) * 2 // f16 keys and values
	if a.deltaNet {
		if a.tokenBytes <= 0 {
			return 0
		}
		perToken = a.tokenBytes // its description's (rule 7)
	}
	return tokenBudgetFor(perToken, device, weights, int64(workingBytes))
}

// tokenBudgetFor is the tokens a device holds beside weights bytes and
// reserve bytes of working memory, at perToken bytes of caches a token,
// three times over (defaultTokenBudget).
func tokenBudgetFor(perToken, device, weights, reserve int64) int {
	left := device - weights - reserve
	if perToken <= 0 || left <= 0 {
		return 0
	}
	return int(left / (3 * perToken))
}

// resolveHyperBudget sets tokenBudget for a model on streams (Qwen4's) when
// it opens, as resolveTokenBudget does for the others: its cache bytes a
// token are its description's (blocks.Model.TokenBytes), and the weights the device
// holds are the checkpoint less hostBytes, the n-gram tables read from
// disk.
func resolveHyperBudget(b engine.Backend, weights, perToken int64) {
	if v, set := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET"); set {
		tokenBudget, _ = strconv.Atoi(v)
		return
	}
	d, ok := b.(interface{ DeviceTotal() int64 })
	if !ok {
		return
	}
	if n := tokenBudgetFor(perToken, d.DeviceTotal(), weights, int64(workingBytes)); n > 0 {
		tokenBudget = n
		fmt.Fprintf(os.Stderr, "memdoorllm: the replies decoding together hold up to %d tokens, a prompt and its reply's room each (%d bytes of caches a token; MEMDOORLLM_TOKEN_BUDGET=N sets it, 0 turns it off)\n", n, perToken)
	}
}

// deviceRoom reports whether the device has need bytes free beside
// workingBytes: the one question every path asks before it takes device
// memory it did not hold (a forward of several prompts, conversations
// copied out of a batch, pools). True where the device does not say what
// is free (the CPU). A path that finds no room takes the way that needs
// less, or waits; it never starts and fails inside a forward, where what
// was being read is dropped.
func deviceRoom(b engine.Backend, need int64) bool {
	free := stackFree(b)
	return free < 0 || need+int64(workingBytes) <= free
}

// resolvePoolBudget is the device memory Inkling 2's pools may take, read
// once its weights are on the device: what is free less workingBytes, for
// a step's results and a prompt's chunk; 0 for no bound (the CPU, or
// MEMDOORLLM_POOL_BUDGET_MB=0). On an RTX 5090: 32,607 MiB, 17,182 held at
// open. MEMDOORLLM_POOL_BUDGET_MB=N sets it.
func resolvePoolBudget(b engine.Backend) int64 {
	if v, set := envvar.Lookup("MEMDOORLLM_POOL_BUDGET_MB"); set {
		mb, _ := strconv.Atoi(v)
		return int64(max(mb, 0)) << 20
	}
	d, ok := b.(engine.DeviceMemory)
	if !ok {
		return 0
	}
	free := d.DeviceFree() - int64(workingBytes)
	if free <= 0 {
		return 0
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: the pools of keys and values may take %.1f GiB (MEMDOORLLM_POOL_BUDGET_MB=N sets it, 0 turns it off)\n", float64(free)/(1<<30))
	return free
}

// forkPrefix: a new conversation starts from the prefix another conversation
// shares with it and is marked at (Engine.startFromShared).
// MEMDOORLLM_FORK_PREFIX=0 turns it off.
var forkPrefix = envvar.Getenv("MEMDOORLLM_FORK_PREFIX") != "0"

// parkBudget is the host memory the conversations moved off the device for
// room may take (Engine.giveUpWaiting), 0 for none: a conversation given
// up is then dropped and read again. MEMDOORLLM_PARK_MB sets it; a quarter of
// the host's memory otherwise (resolveParkBudget).
var parkBudget int64

var parkBudgetOnce sync.Once

// resolveParkBudget sets parkBudget, once.
func resolveParkBudget() {
	parkBudgetOnce.Do(func() {
		if v, set := envvar.Lookup("MEMDOORLLM_PARK_MB"); set {
			mb, _ := strconv.Atoi(v)
			parkBudget = int64(max(mb, 0)) << 20
			return
		}
		if h, err := hostfit.Detect(); err == nil {
			parkBudget = int64(h.RAMGiB) << 30 / 4
		}
	})
}

// resolveTokenBudget sets tokenBudget when a model opens, unless
// MEMDOORLLM_TOKEN_BUDGET sets it, and prints it.
func resolveTokenBudget(b engine.Backend, a arch, cfg qwen.Config, weights int64) {
	if v, set := envvar.Lookup("MEMDOORLLM_TOKEN_BUDGET"); set {
		tokenBudget, _ = strconv.Atoi(v)
		return
	}
	d, ok := b.(interface{ DeviceTotal() int64 })
	if !ok {
		return
	}
	if n := defaultTokenBudget(a, cfg, d.DeviceTotal(), weights); n > 0 {
		tokenBudget = n
		if v, set := envvar.Lookup("MEMDOORLLM_ROWS_IN_PLACE_TOKENS"); set {
			rowsInPlaceTokens, _ = strconv.Atoi(v)
		} else if a.deltaNet || a.plain {
			// Measured on the 27B. A described model's fixed rows pool every
			// slot at the longest conversation's room plus 2,048: unbounded,
			// Devstral's 37 rows of 3,360 tokens (its template's ~1,300-token
			// system prompt) asked 19 GB with 15 GB left, and the server died
			// at the first request (RTX 5090, 2026-12-17).
			rowsInPlaceTokens = n * 3 / 2
		}
		fmt.Fprintf(os.Stderr, "memdoorllm: the replies decoding together hold up to %d tokens, a prompt and its reply's room each (MEMDOORLLM_TOKEN_BUDGET=N sets it, 0 turns it off)\n", n)
	}
}

// candidatesNow is the candidates a recorded step keeps a row when the
// default turned them on (MEMDOORLLM_GGML_TOPK), 0 when it did not.
var candidatesNow int

// DrawCandidates makes recorded steps keep the candidates a draw of top-k
// topK and repetition penalty penalty needs (0: the engine's own, as
// sampleParams resolves it): the top-k and, with a penalty, its window
// (qwen.candidatesFor). Called with a model's default sampling before its
// first step, so a request that says nothing is drawn on the device and
// launched ahead. With fewer, every step read the whole vocabulary back and
// drew on the host: Qwen3.5-9B from MLX, which ships no generation config,
// takes top-k 40 and the penalty over 64 tokens, 104, where the default
// kept 84; one stream on an RTX 5090 ran 187-190 tok/s, 251-260 with 104.
// A count set in the environment, or no candidates at all, is left alone.
func DrawCandidates(topK int, penalty float32) {
	if topK <= 0 || candidatesNow == 0 || ggmlFastPath == nil {
		return
	}
	if _, set := os.LookupEnv("MEMDOORLLM_GGML_TOPK"); set {
		return
	}
	p := repeatPenalty
	if penalty > 0 && !repeatPenaltySet {
		p = penalty
	}
	need := topK
	if p > 1 {
		need += repeatLastN
	}
	if need <= candidatesNow || need > 1024 {
		return
	}
	candidatesNow = need
	ggmlFastPath("MEMDOORLLM_GGML_TOPK", true, need)
	fmt.Fprintf(os.Stderr, "memdoorllm: a step keeps %d candidates a row: the model's draw, top-k %d and a penalty %.2f over %d tokens\n", need, topK, p, repeatLastN)
}
