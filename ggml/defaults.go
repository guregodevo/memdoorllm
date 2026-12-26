//go:build ggml

package ggml

import (
	"strings"

	"github.com/guregodevo/memdoorllm/engine"
)

// IsCUDA reports whether the backend runs on an NVIDIA GPU (ggml-cuda), where
// memdoorllm's fast paths were measured.
// WholeWords: a quantized weight's 32-bit words each hold whole values here,
// so 3, 5 and 6 bits, packed across words, are widened as they are read
// (qwen.WidenBits).
func (b *Backend) WholeWords() bool { return true }

func (b *Backend) IsCUDA() bool { return strings.HasPrefix(b.name, "CUDA") }

// SetFastPath sets one of the switches this package reads from the
// environment, for the graphs built from now on: the defaults memdoorllm resolves
// at start (memdoorllm.Open). name is the env var; on its value when on.
func SetFastPath(name string, on bool, n int) {
	switch name {
	case "MEMDOORLLM_GGML_GQA_ROWS":
		gqaRows = on
	case "MEMDOORLLM_GGML_GDN_INPLACE":
		gdnInPlaceWanted = on
	case "MEMDOORLLM_GGML_FEWER_COPIES":
		fewerCopies = on
	case "MEMDOORLLM_GGML_LAZY_SLICES":
		lazySlices = on
	case "MEMDOORLLM_GGML_TOPK":
		TopKCandidates = n
	case "MEMDOORLLM_GGML_TOPK_PROBS":
		CandidateProbs = on
	case "MEMDOORLLM_GGML_CONV_UPDATE":
		convUpdateWanted = on
	case "MEMDOORLLM_GGML_GDN_FUSE":
		gdnFuseWanted = on
	case "MEMDOORLLM_GGML_GDN_MMA":
		gdnMMAWanted = on
	case "MEMDOORLLM_GGML_GPU_SAMPLE":
		engine.GPUSample = on
	case "MEMDOORLLM_GGML_EMBED_ROWS":
		embedRowsWanted = on
	case "MEMDOORLLM_GGML_GDN_PROMPT":
		gdnPromptWanted = on
	case "MEMDOORLLM_GGML_FLASH_PROMPT":
		freshFlash = on
	case "MEMDOORLLM_GGML_SPARSE_DECODE":
		sparseDecode = on
	case "MEMDOORLLM_GGML_PROMPT_SPARSE":
		promptSparse = on
	case "MEMDOORLLM_GGML_PROMPT_PICKS":
		promptPicks = on
	case "MEMDOORLLM_PARALLEL_SAMPLE":
		keepRowLogits = on
	case "MEMDOORLLM_MMQ_FEW":
		SetMMQFew(on)
	case "MEMDOORLLM_GGML_JIT_FUSE":
		jitFuseOn = on
	case "MEMDOORLLM_MMQ_FEW_ROWS":
		SetMMQFewRows(n)
	case "MEMDOORLLM_GGML_REPLAY_AHEAD":
		replayAhead = aheadTokens(n)
	case "MEMDOORLLM_GGML_FLUSH":
		if n > 0 && n <= maxNodes/2 {
			flushEvery = n
		}
	}
}
