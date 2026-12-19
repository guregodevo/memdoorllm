package llm

import (
	"fmt"
	"math"
	"os"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// scalesKL bounds the next token's KL between a text read a token a step
// with ggml-cuda's affine block scales multiplied in half precision and in
// f32 (scripts/ggml-patches/vecdot-subnormal.py): past it, the half
// products were subnormal and the steps read another text. Trinity-Mini's
// steps read its text at a KL of 3.82 from its one pass in half, 0.0042 in
// f32; models whose steps read right part by a few thousandths.
const scalesKL = 0.1

// scalesSteps is how many of the self-check's tokens are read a step at a
// time, the text before them in one pass: Trinity-Mini's replies broke
// after a dozen tokens; the whole text a step at a time held Qwen4-35B-A3B's
// open 46.4 s.
const scalesSteps = 16

// measureScales decides MEMDOORLLM_GGML_VECDOT_F32 for a model on CUDA by
// what its steps read, not by its name: the self-check's text read a token
// a step in half and in f32; f32 is kept only where the two part by more
// than scalesKL (it cost Qwen4-35B-A3B 6% at 8 streams). A model with no
// 4- or 5-bit affine weights reads the same both ways: half. Set by hand,
// the variable is kept.
func measureScales(b engine.Backend, sm sessionMaker, tok *tokenizer.Tokenizer) {
	if vecdotF32Set {
		return
	}
	if c, ok := b.(interface{ IsCUDA() bool }); !ok || !c.IsCUDA() {
		return
	}
	ids := tok.Encode(selfCheckText)
	from := max(1, len(ids)-scalesSteps)
	read := func(f32 bool) []float32 {
		setVecdotF32(f32)
		s := sm.NewSession()
		s.Prefill(b, ids[:from], nil) // many rows: MMQ, f32 either way
		var out []float32
		for i := from; i < len(ids); i++ {
			out = append(out, s.Prefill(b, ids[:i+1], nil)...)
		}
		return out
	}
	t0 := time.Now()
	half, full := read(false), read(true)
	if len(half) == 0 || len(half) != len(full) {
		return
	}
	kl, same := nextTokenKL(full, half, len(half)/(len(ids)-from))
	on := kl > scalesKL || math.IsNaN(kl)
	setVecdotF32(on)
	says := "half precision"
	if on {
		says = "f32"
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: a step's affine block scales in %s: the last %d tokens of %d read a step at a time, KL %.5f between half and f32 (top token the same %.1f%%, f32 past %g; %.1f s; MEMDOORLLM_GGML_VECDOT_F32=0 or 1 sets it)\n", says, len(ids)-from, len(ids), kl, 100*same, scalesKL, time.Since(t0).Seconds())
}

// nextTokenKL is the mean over positions of KL(p || q), p and q logits of
// vocab a position laid end to end, and the share of positions whose top
// token is the same.
func nextTokenKL(p, q []float32, vocab int) (kl, same float64) {
	n := min(len(p), len(q)) / vocab
	for i := 0; i < n; i++ {
		lp, lq := logSoftmax64(p[i*vocab:(i+1)*vocab]), logSoftmax64(q[i*vocab:(i+1)*vocab])
		ap, aq := 0, 0
		for j := range lp {
			kl += math.Exp(lp[j]) * (lp[j] - lq[j])
			if lp[j] > lp[ap] {
				ap = j
			}
			if lq[j] > lq[aq] {
				aq = j
			}
		}
		if ap == aq {
			same++
		}
	}
	return kl / float64(n), same / float64(n)
}

func logSoftmax64(x []float32) []float64 {
	m := float64(x[0])
	for _, v := range x {
		m = max(m, float64(v))
	}
	s := 0.0
	for _, v := range x {
		s += math.Exp(float64(v) - m)
	}
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) - m - math.Log(s)
	}
	return out
}
