package engine

import "github.com/guregodevo/memdoorllm/envvar"

// CandidateStep is a recorded batched step that can read each row's most
// likely tokens and their logits instead of every logit (MEMDOORLLM_GGML_TOPK):
// ids and vals hold n a row, rows one after another, in no order. ok false,
// nothing run, when it was recorded without them.
type CandidateStep interface {
	// Candidates is how many a row the step was recorded with, 0 for none.
	Candidates() int
	RunRowsCandidates(toks []int32, offs []int) (ids []int32, vals []float32, n int, ok bool)
}

// HeldCandidateStep is a CandidateStep that runs with rows held: on[j]
// false keeps row j as it was, and its candidates are not to be read.
type HeldCandidateStep interface {
	CandidateStep
	RunRowsCandidatesOn(toks []int32, offs []int, on []bool) (ids []int32, vals []float32, n int, ok bool)
}

// ProbCandidateStep is a HeldCandidateStep that can also read each
// candidate's probability among every token at its row's temperature
// (MEMDOORLLM_GGML_TOPK_PROBS): invT[j] is 1 over row j's temperature.
// need is whether a row reads the probabilities: probs is nil without it.
// RowLogits is one row's logits of the run before, for the draw the
// candidates do not reach.
type ProbCandidateStep interface {
	HeldCandidateStep
	HasProbs() bool
	RunRowsCandidateProbsOn(toks []int32, offs []int, on []bool, invT []float32, need bool) (ids []int32, vals, probs []float32, n int, ok bool)
	RowLogits(j int) []float32
}

// SampleStep is a recorded batched step that draws each row's token on the
// device from its candidates (MEMDOORLLM_GGML_GPU_SAMPLE), the draw the host's
// sampler makes from them (qwen.sampleCandidates): set holds each row's
// settings, 8 a row (seed low and high words, the tokens drawn before, the
// top-k, the penalty's window, then the temperature, top-p and penalty as
// float32 bits), ring its last SampleWindow tokens by position. ok false,
// nothing run, when it was recorded without the draw.
type SampleStep interface {
	// Sampled is how many candidates a row's draw reads, 0 for none.
	Sampled() int
	RunRowsSampled(toks []int32, offs []int, set, ring []int32) ([]int32, bool)
}

// SampleWindow is how many of a row's last tokens a device draw keeps for
// the repetition penalty: memdoorllm's default window (MEMDOORLLM_REPEAT_LAST_N).
const SampleWindow = 64

// GPUSample is MEMDOORLLM_GGML_GPU_SAMPLE=1 as the ggml backend reads it: a
// recorded batched step draws its rows' tokens on the device.
var GPUSample = envvar.Getenv("MEMDOORLLM_GGML_GPU_SAMPLE") == "1"

// PipeStep is a SampleStep that can be launched ahead (vLLM's asynchronous
// scheduling): LaunchRows queues a run without waiting for it, its tokens
// drawn and fed to the run after it on the device; Collect waits for the
// oldest run launched and returns its tokens. The host reads one step's
// tokens while the next one runs.
type PipeStep interface {
	SampleStep
	// Piped is whether this step can be launched ahead.
	Piped() bool
	// LaunchRows launches a run of the rows at offs: toks and set, ring nil
	// take what the run before left on the device. false: nothing launched.
	LaunchRows(offs []int, toks, set, ring []int32) bool
	Collect() []int32
	Launched() int
}

// GPUPipe is MEMDOORLLM_GPU_PIPE=1: a batched step whose tokens are drawn on the
// device (GPUSample) is launched before the one before it is read.
var GPUPipe = envvar.Getenv("MEMDOORLLM_GPU_PIPE") == "1"
