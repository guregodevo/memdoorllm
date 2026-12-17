package llm

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sort"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
	"github.com/guregodevo/memdoorllm/safetensors"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// A DESCRIBED MODEL'S READINGS AGAINST A REFERENCE'S LOGITS.
//
// MEMDOORLLM_REF_MODEL is a checkpoint's directory and MEMDOORLLM_REF_LOGITS
// a safetensors file of a reference's forward over prompts of it (ids0,
// logits0, ids1, …: every position's logits, as scripts/ref/mlx_logits.py
// writes them with MLX). Each reading the self-check may choose (the
// attention's: norms before or after RoPE, values normed, q·k unscaled) is
// set on the described model and its logits compared with the reference's:
// the mean KL of the reference's next token from ours, and how often their
// top tokens agree. The reading nearest the reference is the model's; the
// test logs them all and fails when the self-check's own choice is not it.
func TestADescribedModelsReadingsAgainstAReference(t *testing.T) {
	dir, ref := envvar.Getenv("MEMDOORLLM_REF_MODEL"), envvar.Getenv("MEMDOORLLM_REF_LOGITS")
	if dir == "" || ref == "" {
		t.Skip("MEMDOORLLM_REF_MODEL and MEMDOORLLM_REF_LOGITS not set")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	d, err := describe(dir, &cfg)
	if err != nil {
		t.Fatal(err)
	}
	rf, err := safetensors.Open(ref)
	if err != nil {
		t.Fatal(err)
	}
	type prompt struct {
		ids    []int32
		logits []float32
	}
	var prompts []prompt
	for i := 0; ; i++ {
		_, _, rawIDs, err := rf.Get(fmt.Sprintf("ids%d", i))
		if err != nil {
			break
		}
		_, sh, rawL, err := rf.Get(fmt.Sprintf("logits%d", i))
		if err != nil {
			t.Fatal(err)
		}
		var p prompt
		for j := 0; j+4 <= len(rawIDs); j += 4 {
			p.ids = append(p.ids, int32(binary.LittleEndian.Uint32(rawIDs[j:])))
		}
		for j := 0; j+4 <= len(rawL); j += 4 {
			p.logits = append(p.logits, math.Float32frombits(binary.LittleEndian.Uint32(rawL[j:])))
		}
		if len(sh) != 2 || sh[0] != len(p.ids) {
			t.Fatalf("logits%d: shape %v for %d ids", i, sh, len(p.ids))
		}
		prompts = append(prompts, p)
	}
	if len(prompts) == 0 {
		t.Fatal("no ids0 in the reference")
	}
	b := newBackend()
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := qwen35.LoadDescribed(b, st, cfg, d)
	if err != nil {
		t.Fatal(err)
	}
	pinAll(b)
	bc, err := blocks.ReadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	scales := embedScales(bc, d)
	type reading struct {
		offset                    bool
		scale                     float32
		normLate, vNorm, unscaled bool
	}
	set := func(r reading) {
		m.SetNormOffset(b, r.offset)
		m.SetEmbedScale(r.scale)
		m.SetRopeTraditional(false)
		m.SetQKNormAfterRope(r.normLate)
		m.SetNormedValues(b, r.vNorm, r.unscaled)
	}
	// klNow is the model as it is set against the reference.
	var kls []float64 // the last klNow's, a position each
	klNow := func() (float64, float64) {
		var sum, agree, n float64
		kls = kls[:0]
		for _, p := range prompts {
			got := b.Floats(m.LogitsAll(b, p.ids))
			V := len(got) / len(p.ids)
			for i := range p.ids {
				lp := logSoftmax(p.logits[i*V : (i+1)*V])
				lq := logSoftmax(got[i*V : (i+1)*V])
				var k float64
				for j := range lp {
					k += math.Exp(lp[j]) * (lp[j] - lq[j])
				}
				sum += k
				kls = append(kls, k)
				if argmaxOf(lp) == argmaxOf(lq) {
					agree++
				}
				n++
			}
		}
		return sum / n, agree / n
	}
	kl := func(r reading) (float64, float64) {
		set(r)
		return klNow()
	}
	var best reading
	bestKL := math.Inf(1)
	for _, off := range []bool{false, true} {
		for _, sc := range scales {
			for _, late := range []bool{false, true} {
				for _, at := range [][2]bool{{false, false}, {true, true}, {true, false}, {false, true}} {
					r := reading{off, sc, late, at[0], at[1]}
					k, a := kl(r)
					t.Logf("offset %v, embedding x %v, norms after RoPE %v, values normed %v, unscaled %v: KL %.4g, top token agrees %.1f%%", off, sc, late, at[0], at[1], k, 100*a)
					if k < bestKL {
						best, bestKL = r, k
					}
				}
			}
		}
	}
	t.Logf("nearest the reference: %+v, KL %.4g", best, bestKL)

	// What the self-check's texts read under the attention's readings, at
	// the nearest reading's offset and scale: the short text and the long
	// one after the user's opening and the reply's.
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	mt, err := chat.LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, at := range [][2]bool{{false, false}, {true, true}, {true, false}, {false, true}} {
		r := reading{best.offset, best.scale, best.normLate, at[0], at[1]}
		m.SetNormOffset(b, r.offset)
		m.SetEmbedScale(r.scale)
		m.SetQKNormAfterRope(r.normLate)
		m.SetNormedValues(b, r.vNorm, r.unscaled)
		var says []string
		for _, o := range []string{mt.Opening(), mt.ReplyOpening()} {
			for _, text := range []string{selfCheckText, selfCheckLongText()} {
				ids := tok.Encode(o + text)
				says = append(says, fmt.Sprintf("%.4f", math.Exp(m.NLL(b, ids, len(tok.Encode(o))))))
			}
		}
		t.Logf("values normed %v, unscaled %v: short, long after the user's opening %v; after the reply's %v", r.vNorm, r.unscaled, says[:2], says[2:])
	}
	// The model as it loads: the readings above leave their last set, which
	// the self-check sets only where the model has them (values normed
	// where q and k are).
	set(reading{scale: 1})
	if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir)); err != nil {
		t.Fatal(err)
	}
	k, a := klNow()
	sorted := append([]float64(nil), kls...)
	sort.Float64s(sorted)
	q := func(f float64) float64 { return sorted[int(f*float64(len(sorted)-1))] }
	t.Logf("the self-check's reading: KL %.4g (a position's median %.3g, p90 %.3g, largest %.3g), top token agrees %.1f%%", k, q(0.5), q(0.9), q(1), 100*a)
	if k > 2*bestKL+1e-3 {
		t.Errorf("the self-check's reading reads the reference at KL %.4g, the nearest at %.4g", k, bestKL)
	}
}

func logSoftmax(x []float32) []float64 {
	mx := math.Inf(-1)
	for _, v := range x {
		mx = max(mx, float64(v))
	}
	var s float64
	for _, v := range x {
		s += math.Exp(float64(v) - mx)
	}
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) - mx - math.Log(s)
	}
	return out
}

func argmaxOf(x []float64) int {
	k := 0
	for i, v := range x {
		if v > x[k] {
			k = i
		}
	}
	return k
}
