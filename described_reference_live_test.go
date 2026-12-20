package llm

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/chat"
	"github.com/guregodevo/memdoorllm/engine"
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
	b := describedBackend()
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
	if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir), ""); err != nil {
		t.Fatal(err)
	}
	k, a := klNow()
	sorted := append([]float64(nil), kls...)
	sort.Float64s(sorted)
	q := func(f float64) float64 { return sorted[int(f*float64(len(sorted)-1))] }
	t.Logf("the self-check's reading: KL %.4g (a position's median %.3g, p90 %.3g, largest %.3g), top token agrees %.1f%%", k, q(0.5), q(0.9), q(1), 100*a)
	// Where the positions above 0.5 are: prompt and position, the token
	// there, and each side's three likeliest next tokens.
	at := 0
	for pi, p := range prompts {
		var got []float32
		for i := range p.ids {
			if kls[at] > 0.5 {
				if got == nil {
					got = b.Floats(m.LogitsAll(b, p.ids))
				}
				V := len(got) / len(p.ids)
				top := func(l []float32) string {
					lp := logSoftmax(l)
					idx := make([]int, len(lp))
					for j := range idx {
						idx[j] = j
					}
					sort.Slice(idx, func(a, c int) bool { return lp[idx[a]] > lp[idx[c]] })
					var out []string
					for _, j := range idx[:3] {
						out = append(out, fmt.Sprintf("%q %.2f", tok.Decode([]int32{int32(j)}), math.Exp(lp[j])))
					}
					return strings.Join(out, ", ")
				}
				t.Logf("  prompt %d position %d (%q): KL %.3g; the reference %s; ours %s", pi, i, tok.Decode(p.ids[i:i+1]), kls[at], top(p.logits[i*V:(i+1)*V]), top(got[i*V:(i+1)*V]))
			}
			at++
		}
	}
	if m.MixesWindows() {
		// The layers reading every key, rotating or not, the self-check's
		// other choices kept: the self-check settles it on long texts.
		short := func() string {
			var out []string
			for _, o := range []string{mt.Opening(), mt.ReplyOpening(), ""} {
				ids := tok.Encode(o + selfCheckText)
				out = append(out, fmt.Sprintf("%.3f", math.Exp(m.NLL(b, ids, len(tok.Encode(o))))))
			}
			return strings.Join(out, " ")
		}
		m.SetGlobalNoRope(true)
		gk, ga := klNow()
		gs := short()
		m.SetGlobalNoRope(false)
		rk, ra := klNow()
		rs := short()
		t.Logf("the layers reading every key not rotating: KL %.4g, top token %.1f%%, the short text after a user's opening, a reply's, none %s; rotating: KL %.4g, top token %.1f%%, %s", gk, 100*ga, gs, rk, 100*ra, rs)
		fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir), "")
	}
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

// A DESCRIBED MODEL'S LAYERS AGAINST A REFERENCE'S.
//
// MEMDOORLLM_REF_HIDDEN is a safetensors file of a reference's residual
// stream after each decoder layer over one prompt (ids, h0, h1, …, as
// scripts/ref/mlx_hidden.py writes them with MLX), for the checkpoint at
// MEMDOORLLM_REF_MODEL. The model is loaded and its self-check run, as the
// engine does; each layer's stream is compared with the reference's: the
// largest row's error over the row's norm. Where the error jumps is the
// block to read. It logs, and fails on no figure.
func TestADescribedModelsLayersAgainstAReference(t *testing.T) {
	dir, ref := envvar.Getenv("MEMDOORLLM_REF_MODEL"), envvar.Getenv("MEMDOORLLM_REF_HIDDEN")
	if dir == "" || ref == "" {
		t.Skip("MEMDOORLLM_REF_MODEL and MEMDOORLLM_REF_HIDDEN not set")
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
	floats := func(name string) []float32 {
		_, _, raw, err := rf.Get(name)
		if err != nil {
			return nil
		}
		out := make([]float32, len(raw)/4)
		for j := range out {
			out[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:]))
		}
		return out
	}
	var ids []int32
	for _, v := range floats("ids") { // int32 bits read as floats
		ids = append(ids, int32(math.Float32bits(v)))
	}
	b := describedBackend()
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := qwen35.LoadDescribed(b, st, cfg, d)
	if err != nil {
		t.Fatal(err)
	}
	pinAll(b)
	tok, err := tokenizer.New(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tok.Close()
	mt, err := chat.LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	bc, err := blocks.ReadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := fitDescribed(b, m, cfg.ModelType, tok, mt.Opening(), mt.ReplyOpening(), embedScales(bc, d), ContextLength(dir), ""); err != nil {
		t.Fatal(err)
	}
	layers := make([]int, len(d.Layers))
	for i := range layers {
		layers[i] = i
	}
	var routes [][3]engine.Tensor
	qwen35.RouteSeen = func(idx, w, x engine.Tensor) { routes = append(routes, [3]engine.Tensor{idx, w, x}) }
	var parts [][3]engine.Tensor
	qwen35.BlockSeen = func(x, h, r engine.Tensor) { parts = append(parts, [3]engine.Tensor{x, h, r}) }
	var attns [][4]engine.Tensor
	qwen35.AttnSeen = func(q, k, v, o engine.Tensor) { attns = append(attns, [4]engine.Tensor{q, k, v, o}) }
	hs := m.Hidden(b, ids, layers)
	qwen35.RouteSeen, qwen35.BlockSeen, qwen35.AttnSeen = nil, nil, nil
	if dump := envvar.Getenv("MEMDOORLLM_DUMP_PARTS"); dump != "" && len(attns) > 0 {
		for k, name := range []string{"q", "k", "v", "o"} {
			v := b.Floats(b.Cast(attns[0][k], engine.F32))
			raw := make([]byte, 4*len(v))
			for j, f := range v {
				binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(f))
			}
			if err := os.WriteFile(dump+"."+name+".f32", raw, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	if dump := envvar.Getenv("MEMDOORLLM_DUMP_PARTS"); dump != "" && len(parts) > 0 {
		// The first layer's input, input norm's output and mixer's output,
		// raw f32 [T, hidden] each.
		for k, name := range []string{"x", "h", "r"} {
			v := b.Floats(b.Cast(parts[0][k], engine.F32))
			raw := make([]byte, 4*len(v))
			for j, f := range v {
				binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(f))
			}
			if err := os.WriteFile(dump+"."+name+".f32", raw, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	if dump := envvar.Getenv("MEMDOORLLM_DUMP_ROUTES"); dump != "" && len(routes) > 0 {
		// The first routed block's experts and weights, a token a line.
		idx, w := b.Floats(b.Cast(routes[0][0], engine.F32)), b.Floats(routes[0][1])
		K := len(idx) / len(ids)
		var sb strings.Builder
		for r := range ids {
			for k := 0; k < K; k++ {
				fmt.Fprintf(&sb, "%d:%.4f ", int(idx[r*K+k]), w[r*K+k])
			}
			sb.WriteString("\n")
		}
		if err := os.WriteFile(dump, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		// And the block's input, raw f32 [T, hidden].
		in := b.Floats(b.Cast(routes[0][2], engine.F32))
		raw := make([]byte, 4*len(in))
		for j, v := range in {
			binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(v))
		}
		if err := os.WriteFile(dump+".in.f32", raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	T := len(ids)
	for i, h := range hs {
		want := floats(fmt.Sprintf("h%d", i))
		if want == nil {
			continue
		}
		got := b.Floats(h)
		H := len(want) / T
		if dump := envvar.Getenv("MEMDOORLLM_DUMP_LAYER0"); dump != "" && i == 0 {
			// Layer 0's stream, raw f32 [T, hidden], to hold against a
			// reference's variants.
			raw := make([]byte, 4*len(got))
			for j, v := range got {
				binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(v))
			}
			if err := os.WriteFile(dump, raw, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		worst, at, mean := 0.0, 0, 0.0
		var first []string // the first tokens' errors, in the first layers
		for r := 0; r < T; r++ {
			var e, n float64
			for j := 0; j < H; j++ {
				dv := float64(got[r*H+j] - want[r*H+j])
				e += dv * dv
				n += float64(want[r*H+j]) * float64(want[r*H+j])
			}
			rel := math.Sqrt(e / max(n, 1e-30))
			mean += rel / float64(T)
			if i < 2 && r < 8 {
				first = append(first, fmt.Sprintf("%.3g", rel))
			}
			if rel > worst {
				worst, at = rel, r
			}
		}
		t.Logf("layer %2d: error over the row's norm, mean %.3g, largest %.3g at token %d %v", i, mean, worst, at, first)
	}
}

// describedBackend is the backend as the engine sets it for a model with no
// family (engine.go): q·k accumulated in f32, affine dots in f32, FP4
// experts' input at 8 bits, 8-bit weights as f16.
func describedBackend() engine.Backend {
	setVecdotF32(true)
	b := newBackend()
	if s, ok := b.(interface{ SetScoresF32(bool) }); ok {
		s.SetScoresF32(true)
	}
	if s, ok := b.(interface{ SetFP4InputQ8(bool) }); ok {
		s.SetFP4InputQ8(true)
	}
	if s, ok := b.(interface{ SetAffine8(bool) }); ok {
		s.SetAffine8(false)
	}
	return b
}
