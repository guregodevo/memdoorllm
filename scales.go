package llm

import (
	"fmt"
	"math"
	"os"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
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
	t0 := time.Now()
	kl, same, steps, n, ok := stepsKL(b, sm, tok, setVecdotF32)
	if !ok {
		return
	}
	on := kl > scalesKL || math.IsNaN(kl)
	setVecdotF32(on)
	says := "half precision"
	if on {
		says = "f32"
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: a step's affine block scales in %s: the last %d tokens of %d read a step at a time, KL %.5f between half and f32 (top token the same %.1f%%, f32 past %g; %.1f s; MEMDOORLLM_GGML_VECDOT_F32=0 or 1 sets it)\n", says, steps, n, kl, 100*same, scalesKL, time.Since(t0).Seconds())
}

// fp4KL bounds the next token's KL between the self-check's steps read with
// the FP4 experts' input at 4 bits and at 8 (ggml-cuda's W4A4 MMQ on
// Blackwell): past it, 8 bits. It is scalesKL's bound: a reading that moves
// the next token's distribution this much reads another text.
const fp4KL = scalesKL

// fp4Q8Set is whether MEMDOORLLM_GGML_FP4_Q8 was set: the backend keeps it.
var _, fp4Q8Set = envvar.Lookup("MEMDOORLLM_GGML_FP4_Q8")

// measureFP4Input decides the FP4 experts' input precision (ggml
// SetFP4InputQ8) for a model with FP4 experts on CUDA by what its steps
// read, not by its name: the self-check's text read a token a step with
// the input at 4 bits and at 8; 8 bits only where the two part by more than
// fp4KL. Where ggml-cuda takes 8 bits anyway (before Blackwell) the two read
// the same: 4 bits, which is ggml's default.
func measureFP4Input(b engine.Backend, sm sessionMaker, tok *tokenizer.Tokenizer) {
	s, ok := b.(interface {
		SetFP4InputQ8(bool)
		HasFP4() bool
		IsCUDA() bool
	})
	if !ok || fp4Q8Set || !s.HasFP4() || !s.IsCUDA() {
		return
	}
	t0 := time.Now()
	kl, same, steps, n, ok := stepsKL(b, sm, tok, s.SetFP4InputQ8)
	if !ok {
		return
	}
	on := kl > fp4KL || math.IsNaN(kl)
	s.SetFP4InputQ8(on)
	says := "4 bits"
	if on {
		says = "8 bits"
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: the FP4 experts' input at %s: the last %d tokens of %d read a step at a time, KL %.5f between 4 and 8 bits (top token the same %.1f%%, 8 bits past %g; %.1f s; MEMDOORLLM_GGML_FP4_Q8=0 or 1 sets it)\n", says, steps, n, kl, 100*same, fp4KL, time.Since(t0).Seconds())
}

// stepsKL reads the self-check's last scalesSteps tokens a step at a time,
// the text before them in one pass, with set(false) and then set(true),
// and gives the next token's KL of the first from the second (the reading
// set(true) gives is the reference), the share of steps with the same top
// token, the steps and the text's tokens.
func stepsKL(b engine.Backend, sm sessionMaker, tok *tokenizer.Tokenizer, set func(bool)) (kl, same float64, steps, n int, ok bool) {
	ids := tok.Encode(selfCheckText)
	from := max(1, len(ids)-scalesSteps)
	read := func(on bool) []float32 {
		set(on)
		s := sm.NewSession()
		s.Prefill(b, ids[:from], nil)
		var out []float32
		for i := from; i < len(ids); i++ {
			out = append(out, s.Prefill(b, ids[:i+1], nil)...)
		}
		return out
	}
	off, on := read(false), read(true)
	if len(off) == 0 || len(off) != len(on) {
		return 0, 0, 0, 0, false
	}
	kl, same = nextTokenKL(on, off, len(off)/(len(ids)-from))
	return kl, same, len(ids) - from, len(ids), true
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
