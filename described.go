package llm

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/inkling2"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/tokenizer"
)

// hasFamily: the model type's layout and chat are written here, so its
// description needs no self-check to pick them: Qwen2, Qwen3, Qwen3-MoE and
// Llama, whose forward is their description's on Qwen3.5's stack like any
// other model's (the qwen family's own forward is gone: #468, performance.md
// findings 408 and 456), and Inkling 2, the one family with a forward of its
// own. Any other model is described from its checkpoint (blocks.InferDir)
// and fitted by its self-check, with nothing written for it. Gemma 2 is
// described: its family's prompt read from a reused prefix masked [L, L]
// scores of [L, offset+L] (a ggml assert, the server down), and it decoded
// one conversation at a time.
func hasFamily(t string) bool {
	switch t {
	case "qwen2", "qwen3", "qwen3_moe", "llama":
		return true
	}
	return inkling2.Handles(t)
}

// onDescription: the model's forward is built from what its checkpoint
// says: every type but Inkling 2's, on every backend.
func onDescription(t string) bool { return !inkling2.Handles(t) }

// scoresF32 is whether attention's q·k accumulates in f32: a forward from
// its description with an attention that leaves q and k unnormed (by its
// tensors: no q_norm, and no key saying its norms have no weight). A gated
// attention's are always normed (blocks.Infer refuses one without), which
// Model.QKNorm, read from plain attention, does not say: Qwen3.5-0.8B with
// no family took f32 and 4 of 6 greedy replies parted from its family's.
// A latent attention's (MLA) are not read: f32, as before.
func scoresF32(onDescription bool, d blocks.Model) bool {
	if !onDescription {
		return false
	}
	for _, l := range d.Layers {
		switch l.Mixer.Kind {
		case blocks.GatedAttention:
		case blocks.Attention, blocks.FusedAttention:
			if !d.QKNorm && !d.QKNormPlain {
				return true
			}
		case blocks.MLAttention:
			return true
		}
	}
	return false
}

// describe fits cfg to a model with no family from what its checkpoint
// says, and returns its description: refused, naming why, when a config
// key or a tensor needs a block the library does not have, or a layer is
// not attention and an MLP (the blocks that run outside their family so
// far).
func describe(dir string, cfg *qwen.Config) (blocks.Model, error) {
	c, err := blocks.ReadConfig(dir)
	if err != nil {
		return blocks.Model{}, err
	}
	if u := c.Unread(); len(u) > 0 {
		return blocks.Model{}, fmt.Errorf("%s: config keys no block reads: %v", cfg.ModelType, u)
	}
	d, err := blocks.InferDir(dir)
	if err != nil {
		return blocks.Model{}, fmt.Errorf("%s: %w", cfg.ModelType, err)
	}
	for i, l := range d.Layers {
		if l.Mixer.Kind != blocks.Attention && l.Mixer.Kind != blocks.SharedAttention && l.Mixer.Kind != blocks.FusedAttention && l.Mixer.Kind != blocks.MLAttention && l.Mixer.Kind != blocks.ShortConv && l.Mixer.Kind != blocks.Mamba2 &&
			l.Mixer.Kind != blocks.GatedDeltaNet && l.Mixer.Kind != blocks.GatedAttention ||
			l.FFN.Kind != "" && l.FFN.Kind != blocks.MLP && l.FFN.Kind != blocks.FusedMLP && l.FFN.Kind != blocks.PlainMLP && l.FFN.Kind != blocks.RoutedExperts {
			return blocks.Model{}, fmt.Errorf("%s: layer %d is %s and %s; outside their families only attention (plain, latent or gated), a gated delta net, a short convolution, Mamba-2, an MLP and routed experts run so far", cfg.ModelType, i, l.Mixer.Kind, l.FFN.Kind)
		}
	}
	cfg.QKNorm, cfg.QKNormPlain, cfg.AttentionBias = d.QKNorm, d.QKNormPlain, d.QKVBias
	// The stack's layers as the description pairs them: Nemotron-H's
	// mixers and MLPs, each a layer in the checkpoint, are one here.
	cfg.Layers = len(d.Layers)
	// The heads the caches hold are the description's (a latent attention's
	// are nope+rope wide, not hidden/heads).
	if d.Dims.HeadDim > 0 {
		cfg.HeadDim, cfg.NKVHeads = d.Dims.HeadDim, d.Dims.KVHeads
	}
	return d, nil
}

// fittable is a described model the self-check measures.
type fittable interface {
	SetRopeTraditional(pairs bool)
	// TypePartial: a layer type rotating its own share of the head, as its
	// first dimensions or the whole head's halves (SetZeroTail).
	TypePartial() bool
	SetZeroTail(b engine.Backend, on bool)
	// Rotates: some layer applies RoPE (else its layout is not searched).
	Rotates() bool
	// NormsHeads: per-head q and k norms, before or after RoPE
	// (SetQKNormAfterRope); MixesWindows: windowed and global attention,
	// the global layers rotating or not (SetGlobalNoRope).
	NormsHeads() bool
	SetQKNormAfterRope(on bool)
	MixesWindows() bool
	SetGlobalNoRope(on bool)
	// StateBesideRope: attention rotating beside Mamba-2 mixers, which may
	// rotate nothing (SetNoRope's all); MambaGroups: a Mamba-2 gated norm
	// over each group or every channel (SetMambaNormWhole).
	StateBesideRope() bool
	SetNoRope(global, all bool)
	MambaGroups() bool
	SetMambaNormWhole(b engine.Backend, on bool)
	// SetNormedValues: attention's value heads normed, q·k unscaled
	// (searched when NormsHeads).
	SetNormedValues(b engine.Backend, values, unscaled bool)
	SetNormOffset(b engine.Backend, on bool)
	// SetFinalNormPlain: the last norm by its weight where the layers' are
	// by theirs plus one (searched when they are).
	SetFinalNormPlain(on bool)
	KeepNormOffset()
	SetEmbedScale(s float32)
	// EmbedRowRMS is the embedding table's rows' mean RMS and their
	// spread (the largest one's distance from the mean, over the mean),
	// over rows spread through the table.
	EmbedRowRMS(b engine.Backend) (mean, spread float64)
	// NLL is the mean negative log-likelihood of ids[from:].
	NLL(b engine.Backend, ids []int32, from int) float64
}

// embedScales are the embedding scales the self-check tries: the
// config's when it gives one (Granite's embedding_multiplier, in d), else
// none and sqrt(hidden) (embedScaleOf).
func embedScales(cfg blocks.Config, d blocks.Model) []float32 {
	if d.EmbedScale != 0 {
		return []float32{float32(d.EmbedScale)}
	}
	return []float32{1, embedScaleOf(cfg)}
}

// embedScaleOf is the embedding scale a model may take that its
// checkpoint does not say, sqrt(hidden) (Gemma's), rounded to the
// checkpoint's dtype as its forward rounds it.
func embedScaleOf(cfg blocks.Config) float32 {
	s := float32(math.Sqrt(float64(cfg.Int("hidden_size"))))
	if t := cfg.String("torch_dtype"); t == "bfloat16" || cfg.String("dtype") == "bfloat16" {
		bits := math.Float32bits(s)
		bits += 0x7FFF + (bits>>16)&1 // to nearest even, as torch rounds
		s = math.Float32frombits(bits &^ 0xFFFF)
	}
	return s
}

// selfCheckText is read by a described model at load: its perplexity says
// whether the forward is the model's (no reference is at hand), and picks
// what the checkpoint does not say, as RoPE's layout.
const selfCheckText = `The river rises in the hills to the north of the town and runs south through farmland for about forty miles before it reaches the sea. In the spring the water is high and fast, and the old stone bridge near the market has been closed more than once when the current carried branches against its arches. Most of the year, though, the river is calm. Children fish from the banks in the summer, and in the autumn the fields on either side are full of people bringing in the harvest. The town grew up around the bridge because it was the only place for many miles where carts could cross, and the market that began there four hundred years ago is still held every Saturday morning.`

// selfCheckLongText is a text of ~1,700 tokens that refers back to what it
// said: what attention across distance reads (fitDescribed).
// longMargin is the share by which a reading of the long text must beat
// the usual one to replace it: Hy-MT2's q and k normed after RoPE won by
// 0.9%, Command R7B's global layers not rotating by 9%; LFM2-8B-A1B's
// norms after RoPE, not its forward, by 0.4%.
const longMargin = 0.005

// normLateMargin is how much better q and k normed after RoPE must read
// every long text to replace them normed before it, transformers' usual
// order: the text tells the two apart by less than the noise of the
// forward. Ling-mini-2.0's own code norms before (MLX's logits: KL 0.019
// against 0.27), and after read its long texts 0.63% and 0.37% better and
// its short text at 18.25 against 19.14; LFM2-2.6B's (KL 0.003 against
// 0.18) 0.55% better in a user's turn. Hy-MT2, whose code norms after,
// read 0.9% and 0.02% better: it is read before now.
const normLateMargin = 0.02

// attnMargin is the factor by which another attention than the model's
// (values normed, q·k unscaled), which no key or tensor says, must read
// the text below the model's own: Gemma 4 read 77 and 15,000 times lower,
// a model without it (LFM3) 1.14.
const attnMargin = 2

// offsetMargin is the factor by which the norms read by their weight plus one
// must read the text better than by their weight as loaded to be taken. A
// checkpoint that stores weight - 1 has weights near 0, and read as loaded
// reads nothing: Gemma 3 91,590,335 against 73, Muse Glimmer 1.5 159,462
// against 144. Weights near 1 read about as well either way: Qwen4-35B-A3B
// 6.39 as loaded and 6.76 plus one, a gap a rounding turns round, and plus
// one, kept by a self-check, its replies repeated themselves until they were
// cut (2026-12-25).
const offsetMargin = 2

// offsetBeats is whether a reading at perplexity p, its norms by their weight
// plus one or not, replaces the best at bestPPL.
func offsetBeats(offset bool, p float64, bestOffset bool, bestPPL float64) bool {
	if offset && !bestOffset {
		return p < bestPPL/offsetMargin
	}
	return p < bestPPL
}

// selfCheckRules is the version of the rules a verdict is chosen by: one kept
// under other rules is searched again.
const selfCheckRules = "norms plus one past offsetMargin"

// maxLongPerplexity is the most a reading may read the long text at to
// replace the usual one: a forward that reads it as a model does reads it
// near 1 (1.12 to 3.3 measured), and a model that does not read a user's
// text cannot judge by it. gpt-oss-20b reads it at 1,743 (vLLM 2,822,
// transformers 2,008), and its layers reading every key not rotating, not
// its forward, at 506.
const maxLongPerplexity = 10

func selfCheckLongText() string {
	var ps []string
	for i := 0; i < 45; i++ {
		ps = append(ps, fmt.Sprintf("Paragraph %d: the river rises in the hills north of town %d and runs south for %d miles through farmland, past a stone bridge and a market held every Saturday.", i, i, i+40))
	}
	return strings.Join(ps, " ")
}

// maxSelfCheckPerplexity bounds a described model's perplexity on the
// text: a forward that is not the model's gives thousands. gpt-oss-20b's
// own reads it at 439 (vLLM 405, transformers 380, MLX 426 on the same
// checkpoint): a user's text it was not trained to predict.
const maxSelfCheckPerplexity = 1000

// ropeMargin is how much better adjacent pairs must read the text than
// the halves to replace them: where the layout is the model's, the other
// reads it far worse (ERNIE's pairs 23.41 against 77.57, Mistral's halves
// 6.88 against 146.75, Qwen4's 6.15 against 6.68); where a quarter of the
// head rotates in 6 layers of 24 (Qwen3.5-0.8B) the two read it 2% apart,
// pairs as its reply and halves in a user's turn, and pairs changed 5 of 6
// greedy replies from its family's.
const ropeMargin = 0.05

// replyRetryPerplexity is the perplexity past which the self-check reads
// the text again as the model's reply, and keeps the lower. Under it the
// text is read as the reply too, and kept where it reads under the user's
// turn by attnMargin: Qwen4-35B-A3B read it at 33.37 in a user's turn
// with norms by weight + 1 and adjacent pairs, which its replies are not
// (its family's conventions 41-44 there), and as its reply at 6.15 with
// them against 6.68.
const replyRetryPerplexity = 100

// fitDescribed measures the perplexity of a described model on the
// self-check's text under the conventions its checkpoint does not say,
// and keeps the lowest: norms by their weight or by it plus one, the
// embedding scaled by each of embedScales (embedScales: one when the
// config gives it), then RoPE rotating halves or adjacent pairs. It refuses the
// model when even the best is past maxSelfCheckPerplexity.
//
// The text is read as the model's chat template opens a user's message
// (opening): with its BOS when the template writes one (Gemma reads a
// text without it at perplexity in the hundreds), and only the text's
// tokens are scored.
// attnSays is what the self-check read of attention's values and scale.
func attnSays(vNorm, unscaled bool) string {
	s := ""
	if vNorm {
		s += ", values normed"
	}
	if unscaled {
		s += ", q·k unscaled"
	}
	return s
}

// keptReading is a self-check's verdict kept on disk (kept, fitDescribed):
// the reading, the opening it read the text after, and its perplexity.
type keptReading struct {
	Offset, FinalPlain               bool
	Scale                            float32
	Pairs, ZeroTail, NormLate        bool
	GlobalNoRope, NoRope, MambaWhole bool
	VNorm, Unscaled, AsReply         bool
	Perplexity                       float64
	Says                             string
}

// keptMargin is how far a kept verdict's perplexity may read from the one
// it was kept with: past it the self-check searches again.
const keptMargin = 0.02

// selfCheckKept is the file a checkpoint's self-check verdict is kept in,
// beside the JIT's plans: by its directory, its description and the text,
// so that another checkpoint, a description read otherwise, another text or
// other rules (selfCheckRules) search again. "" when there is no cache directory.
func selfCheckKept(modelDir, modelType string, desc blocks.Model) string {
	d := envvar.Getenv("MEMDOORLLM_JIT_CACHE")
	if d == "" {
		u, err := os.UserCacheDir()
		if err != nil {
			return ""
		}
		d = filepath.Join(u, "memdoorllm", "jit")
	}
	abs, _ := filepath.Abs(modelDir)
	dj, err := json.Marshal(desc) // its pointers followed, not printed
	if err != nil {
		return ""
	}
	h := sha256.Sum256([]byte(fmt.Sprintf("%s\x00%s\x00%s\x00%s\x00%s", abs, modelType, dj, selfCheckText, selfCheckRules)))
	return filepath.Join(d, fmt.Sprintf("selfcheck-%x.json", h[:8]))
}

// fitDescribed measures the conventions no key or tensor gives; kept is
// where its verdict is kept (selfCheckKept), "" for nowhere. A kept verdict
// is read once and taken when it reads within keptMargin of its perplexity
// then: Qwen4-35B-A3B's search held its first reply 145 s against 33.
func fitDescribed(b engine.Backend, m fittable, modelType string, tok *tokenizer.Tokenizer, opening, replyOpening string, embedScales []float32, window int, kept string) error {
	// What the model asks, before a reading changes it.
	rotates, mambaGroups, stateRope, qkNormed, partial := m.Rotates(), m.MambaGroups(), m.StateBesideRope(), m.NormsHeads(), m.TypePartial()
	type reading struct {
		offset bool
		// finalPlain: the last norm by its weight, the others plus one.
		finalPlain bool
		scale      float32
		pairs      bool
		// zeroTail: a layer type's share of the head rotated as the whole
		// head's halves (SetZeroTail).
		zeroTail bool
		// normLate: q and k normed after RoPE; globalNoRope: the layers
		// that read every key do not rotate; noRope: no layer rotates.
		normLate, globalNoRope, noRope bool
		// mambaWhole: a Mamba-2 gated norm over every channel.
		mambaWhole bool
		// vNorm: each value head normed by its RMS; unscaled: q·k at scale
		// 1 (Gemma 4's, beside its q and k norms).
		vNorm, unscaled bool
	}
	set := func(r reading) {
		m.SetNormOffset(b, r.offset)
		if r.offset {
			m.SetFinalNormPlain(r.finalPlain)
		}
		m.SetEmbedScale(r.scale)
		m.SetRopeTraditional(r.pairs)
		if partial {
			m.SetZeroTail(b, r.zeroTail)
		}
		m.SetQKNormAfterRope(r.normLate)
		m.SetNoRope(r.globalNoRope, r.noRope)
		if mambaGroups {
			m.SetMambaNormWhole(b, r.mambaWhole)
		}
		if qkNormed {
			m.SetNormedValues(b, r.vNorm, r.unscaled)
		}
	}
	// A kept verdict, read once.
	if raw, err := os.ReadFile(kept); kept != "" && err == nil {
		var k keptReading
		if json.Unmarshal(raw, &k) == nil && k.Perplexity > 0 {
			r := reading{offset: k.Offset, finalPlain: k.FinalPlain, scale: k.Scale, pairs: k.Pairs, zeroTail: k.ZeroTail, normLate: k.NormLate,
				globalNoRope: k.GlobalNoRope, noRope: k.NoRope, mambaWhole: k.MambaWhole, vNorm: k.VNorm, unscaled: k.Unscaled}
			o := opening
			if k.AsReply {
				o = replyOpening
			}
			set(r)
			ids := tok.Encode(o + selfCheckText)
			p := math.Exp(m.NLL(b, ids, len(tok.Encode(o))))
			if math.Abs(p-k.Perplexity) <= keptMargin*k.Perplexity {
				m.KeepNormOffset()
				fmt.Fprintf(os.Stderr, "memdoorllm: %s, described from its checkpoint: %s (perplexity %.2f, %.2f when kept in %s)\n", modelType, k.Says, p, k.Perplexity, kept)
				return nil
			}
			fmt.Fprintf(os.Stderr, "memdoorllm: %s: the self-check's kept verdict reads %.2f against %.2f; searching again\n", modelType, p, k.Perplexity)
		}
	}
	// search reads the text after opening under each reading: the best,
	// its perplexity, what it says, and every perplexity tried.
	search := func(opening, other string) (reading, float64, string, []string) {
		from := len(tok.Encode(opening))
		ids := tok.Encode(opening + selfCheckText)
		ppl := func(r reading) float64 {
			set(r)
			return math.Exp(m.NLL(b, ids, from))
		}
		best, bestPPL := reading{scale: embedScales[0]}, math.Inf(1)
		var tried []string
		try := func(r reading) {
			p := ppl(r)
			tried = append(tried, fmt.Sprintf("%.2f", p))
			if offsetBeats(r.offset, p, best.offset, bestPPL) || math.IsNaN(bestPPL) {
				best, bestPPL = r, p
			}
		}
		// Attention that norms its q and k heads may norm its values and read
		// q·k unscaled (Gemma 4's), which no tensor or key says; with another
		// attention than the model's the norms and scales read nothing, so
		// they are searched together.
		// The model's own attention stays unless another reads the text at
		// under half its perplexity (attnMargin): Gemma 4's 26.21 against
		// 2,007 as a reply; LFM3's values normed read 12.07 against 13.75,
		// and its attention norms none (an independent forward of its
		// modeling code gave 12.14 and 13.82).
		attns := []reading{{}}
		if qkNormed {
			attns = append(attns, reading{vNorm: true, unscaled: true}, reading{vNorm: true}, reading{unscaled: true})
		}
		plain := math.Inf(1)
		// alts are the other attentions' best readings that beat the model's
		// own by attnMargin: the long texts choose among those the short
		// one reads near the best (below).
		type alt struct {
			r reading
			p float64
		}
		var alts []alt
		for i, at := range attns {
			a := alt{p: math.Inf(1)}
			for _, off := range []bool{false, true} {
				for _, sc := range embedScales {
					r := reading{offset: off, scale: sc, vNorm: at.vNorm, unscaled: at.unscaled}
					if i == 0 || math.IsNaN(plain) || math.IsInf(plain, 1) {
						try(r)
						continue
					}
					p := ppl(r)
					tried = append(tried, fmt.Sprintf("%.2f", p))
					if p < plain/attnMargin && offsetBeats(r.offset, p, a.r.offset, a.p) {
						a = alt{r, p}
					}
					if p < plain/attnMargin && offsetBeats(r.offset, p, best.offset, bestPPL) {
						best, bestPPL = r, p
					}
				}
			}
			if i == 0 {
				plain = bestPPL
			} else if !math.IsInf(a.p, 1) {
				alts = append(alts, a)
			}
		}
		// The embedding's rows normed by their RMS with no weight (Muse
		// Glimmer's embed_norm, which no key or tensor says): when every
		// row's RMS is one, it is a scale, 1/RMS, read like the others but
		// kept only past attnMargin. Its rows: 0.063 each.
		if mean, spread := m.EmbedRowRMS(b); mean > 0 && spread < 0.05 && len(embedScales) > 1 {
			for _, off := range []bool{false, true} {
				r := best
				r.offset, r.scale = off, float32(1/mean)
				p := ppl(r)
				tried = append(tried, fmt.Sprintf("rows normed %.2f", p))
				if p < bestPPL/attnMargin {
					best, bestPPL = r, p
				}
			}
			set(best)
		}
		layout := "no layer rotates by RoPE"
		if rotates {
			// Adjacent pairs replace the halves only past ropeMargin.
			r := best
			r.pairs = true
			p := ppl(r)
			tried = append(tried, fmt.Sprintf("pairs %.2f", p))
			if p < bestPPL*(1-ropeMargin) {
				best, bestPPL = r, p
			}
			layout = "RoPE rotates halves"
			if best.pairs {
				layout = "RoPE rotates adjacent pairs"
			}
			if partial {
				r := best
				r.zeroTail = true
				try(r)
			}
		}
		mambaSays := ""
		if mambaGroups {
			// mamba_ssm norms each group (Nemotron-H); a port may norm every
			// channel.
			r := best
			r.mambaWhole = true
			try(r)
			mambaSays = map[bool]string{true: ", the Mamba-2 norm over every channel", false: ", the Mamba-2 norm by groups"}[best.mambaWhole]
		}
		// Where the q and k norms sit around RoPE, and whether the layers that
		// read every key rotate: both act on attention across distance, and the
		// text reads them by less than its noise (Hy-MT2's order 137 against
		// 145 one way, 142 against 143 on other kernels; Gemma 3 1B's global
		// layers 70 not rotating against 73, though they rotate). A long text
		// that refers back reads them apart: 2.94 against 2.95, 1.20 against
		// 1.36, and 1.12 against 68 where Qwen3 norms before RoPE. The usual
		// reading (norms before RoPE, every layer rotating) stays unless the
		// other is clearly better, by longMargin: LFM2-8B-A1B's 1.1828 after
		// against 1.1873 before was not, and transformers norms before.
		if rotates && (m.NormsHeads() || m.MixesWindows() || stateRope || partial) {
			// The long text after each opening: a reading must read it
			// better by longMargin after one, and no worse after the one
			// that reads it best as it stands. Each opening alone chose
			// wrong: in a user's turn LFM3's q and k normed after RoPE read
			// 6.64 against 8.36 and its own RoPE 8.36 against 2.00 (8.28 in
			// an independent forward of its modeling code), as its reply
			// 1.1388 against 1.1358 and 1.1358 against 1.3217; Hy-MT2's
			// (which transformers norms after RoPE) 0.9% better in a user's
			// turn, 0.02% as its reply.
			type longText struct {
				ids  []int32
				from int
			}
			var texts []longText
			for _, o := range []string{opening, other} {
				if o == "" || len(texts) > 0 && o == opening {
					continue
				}
				ids := tok.Encode(o + selfCheckLongText())
				if window > 0 && len(ids) > window {
					ids = ids[:window]
				}
				texts = append(texts, longText{ids, len(tok.Encode(o))})
			}
			long := func(r reading, t longText) float64 {
				set(r)
				p := math.Exp(m.NLL(b, t.ids, t.from))
				tried = append(tried, fmt.Sprintf("long %.4f", p))
				return p
			}
			// The attention itself, first: another reading that beat the
			// model's own and reads the short text within attnMargin of the
			// best takes its place when it reads every long text better by
			// longMargin. Gemma 3n's values unnormed read the short text in a
			// user's turn at 26.4 against 34.9 normed (as a reply 67.2 against
			// 27.4), the long ones at 1.268 and 1.322 against 1.162 and 1.192;
			// MLX's logits are the normed ones' (KL 0.006 against 0.49, the
			// top token 99% of the time against 69%).
			for _, a := range alts {
				if a.r.vNorm == best.vNorm && a.r.unscaled == best.unscaled || a.p >= bestPPL*attnMargin {
					continue
				}
				r := best
				r.offset, r.scale, r.vNorm, r.unscaled = a.r.offset, a.r.scale, a.r.vNorm, a.r.unscaled
				wins := len(texts) > 0
				for _, t := range texts {
					lr, lb := long(r, t), long(best, t)
					wins = wins && lr < maxLongPerplexity && lr < lb*(1-longMargin)
				}
				if wins {
					best = r
				}
			}
			for _, f := range []struct {
				asked bool
				on    func(*reading)
				says  string
				// every: the reading must read every long text better by
				// normLateMargin, not one by longMargin.
				every bool
			}{
				// A layer type's share, which a text read badly does not
				// tell apart (LFM3 as a reply: 13.48 against 13.47; as
				// plain text 13.7 against 41), before whether those layers
				// rotate at all.
				{partial, func(r *reading) { r.zeroTail = !r.zeroTail }, "", false},
				{m.NormsHeads(), func(r *reading) { r.normLate = true }, ", q and k normed after it", true},
				{m.MixesWindows(), func(r *reading) { r.globalNoRope = true }, ", the layers reading every key not rotating", false},
				// Beside Mamba-2 layers, attention may read no positions
				// (Nemotron-H's, whose config gives a rope_theta all the same).
				{stateRope, func(r *reading) { r.noRope = true }, "", false},
				// The layers' norms by their weight plus one, the last by its
				// weight alone: no key says it (Muse Glimmer 1.5's modeling
				// code), and a short text reads it by 7%.
				{best.offset, func(r *reading) { r.finalPlain = true }, "", false},
			} {
				if !f.asked {
					continue
				}
				r := best
				f.on(&r)
				// Nor worse by longMargin after any opening: LFM2-2.6B's q
				// and k normed after RoPE read 1.1805 against 1.1870 in a
				// user's turn, 1.3013 against 1.2578 as its reply; MLX's
				// logits are those normed before (KL 0.003 against 0.18).
				wins, worse, read, lost := false, false, math.Inf(1), false
				all := len(texts) > 0
				for _, t := range texts {
					lr, lb := long(r, t), long(best, t)
					wins = wins || lr < maxLongPerplexity && lr < lb*(1-longMargin)
					all = all && lr < maxLongPerplexity && lr < lb*(1-normLateMargin)
					lost = lost || lr > lb*(1+longMargin)
					if lb < read {
						read, worse = lb, lr > lb
					}
				}
				worse = worse || lost
				if f.every {
					wins = all
				}
				if wins && !worse {
					best, layout = r, layout+f.says
					if r.noRope {
						layout = "no layer rotates by RoPE (read from a long text)"
					}
				}
			}
			bestPPL = ppl(best)
		}
		if partial && rotates {
			layout += map[bool]string{true: ", a layer type's share as the whole head's halves", false: ", a layer type's share as its first dimensions"}[best.zeroTail]
		}
		return best, bestPPL, layout + mambaSays + attnSays(best.vNorm, best.unscaled) + map[bool]string{true: ", the last norm by its weight alone"}[best.finalPlain], tried
	}
	best, bestPPL, layout, tried := search(opening, replyOpening)
	if (bestPPL > replyRetryPerplexity || math.IsNaN(bestPPL)) && replyOpening != "" && replyOpening != opening {
		// An instruction model may read a text in a user's turn as
		// unlikely whatever the forward (Gemma 4 31B: 6,078 at best, and
		// MLX alike), and reads it as its own reply; where it reads it
		// badly the readings differ by less than its noise (LFM3: 233 in a
		// user's turn, 13.8 as plain text, and its long text chose q and k
		// normed after RoPE and its global layers not rotating, 4.29
		// against 8.36, which plain text reads 1.151 against 1.139, as an
		// independent forward of its modeling code does).
		r, p, l, t := search(replyOpening, opening)
		tried = append(append(tried, "as a reply:"), t...)
		if p < bestPPL || math.IsNaN(bestPPL) {
			best, bestPPL, layout = r, p, l+", the text read as its reply"
		}
	} else if replyOpening != "" && replyOpening != opening {
		r, p, l, t := search(replyOpening, opening)
		tried = append(append(tried, "as a reply:"), t...)
		if p < bestPPL/attnMargin {
			best, bestPPL, layout = r, p, l+", the text read as its reply"
		}
	}
	set(best)
	m.KeepNormOffset()
	if kept != "" && bestPPL <= maxSelfCheckPerplexity {
		k := keptReading{Offset: best.offset, FinalPlain: best.finalPlain, Scale: best.scale, Pairs: best.pairs, ZeroTail: best.zeroTail, NormLate: best.normLate,
			GlobalNoRope: best.globalNoRope, NoRope: best.noRope, MambaWhole: best.mambaWhole, VNorm: best.vNorm, Unscaled: best.unscaled,
			AsReply: strings.HasSuffix(layout, ", the text read as its reply"), Perplexity: bestPPL}
		k.Says = fmt.Sprintf("norms by weight%s, embedding x %g, %s", map[bool]string{true: " + 1", false: ""}[best.offset], best.scale, layout)
		if raw, err := json.Marshal(k); err == nil && os.MkdirAll(filepath.Dir(kept), 0o755) == nil {
			_ = os.WriteFile(kept, raw, 0o644)
		}
	}
	fmt.Fprintf(os.Stderr, "memdoorllm: %s, described from its checkpoint: norms by weight%s, embedding x %g, %s (perplexity %.2f on %d tokens; the readings tried: %v)\n",
		modelType, map[bool]string{true: " + 1", false: ""}[best.offset], best.scale, layout, bestPPL, len(tok.Encode(selfCheckText)), tried)
	if bestPPL > maxSelfCheckPerplexity || math.IsNaN(bestPPL) {
		return fmt.Errorf("%s: the described forward reads a plain text at perplexity %.0f: not this model's forward", modelType, bestPPL)
	}
	return nil
}

// vecdotF32Set is whether MEMDOORLLM_GGML_VECDOT_F32 was set when the
// process started: then it holds for every model.
var _, vecdotF32Set = envvar.Lookup("MEMDOORLLM_GGML_VECDOT_F32")

// setVecdotF32 turns ggml-cuda's affine block scales multiplied in f32 on
// or off (on CUDA measureScales decides it as the model opens), unless set
// by hand
// (scripts/ggml-patches/vecdot-subnormal.py, read when a step launches):
// in half precision Trinity-Mini's small products were subnormal and its
// replies broke; in f32 Qwen4-35B-A3B lost 6% at 8 streams, and the
// families keep their bits (AGENTS.md rules 1, 9).
func setVecdotF32(on bool) {
	if vecdotF32Set {
		return
	}
	v := "0"
	if on {
		v = "1"
	}
	os.Setenv("MEMDOORLLM_GGML_VECDOT_F32", v)
}
