package blocks

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/guregodevo/memdoorllm/hfconfig"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// Config is a checkpoint's config.json, a multimodal one's text_config
// laid over its top level.
type Config map[string]any

// ReadConfig reads dir's config.json.
func ReadConfig(dir string) (Config, error) {
	raw, err := hfconfig.Read(dir)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	if tc, ok := c["text_config"].(map[string]any); ok {
		for k, v := range tc {
			c[k] = v
		}
	}
	return c, nil
}

// Int is a key's integer, 0 when it is absent.
func (c Config) Int(key string) int {
	if f, ok := c[key].(float64); ok {
		return int(f)
	}
	return 0
}

// String is a key's string, "" when it is absent.
func (c Config) String(key string) string {
	s, _ := c[key].(string)
	return s
}

// InferDir is Infer over dir's config.json and safetensors header: no
// tensor data is read.
func InferDir(dir string) (Model, error) {
	cfg, err := ReadConfig(dir)
	if err != nil {
		return Model{}, err
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		return Model{}, err
	}
	defer st.Close()
	shapes := map[string][]int{}
	for _, n := range st.Names() {
		_, sh, err := st.Info(n)
		if err != nil {
			return Model{}, err
		}
		shapes[n] = sh
	}
	return Infer(cfg, shapes)
}

var layerName = regexp.MustCompile(`^(.*\.)?layers\.(\d+)\.(.+)$`)

// mixers and ffns are the kinds a layer's two blocks may be.
var mixers = []Kind{GatedDeltaNet, GatedAttention, Attention, FusedAttention, MLAttention, RankAttention, ShortConv, Mamba2}
var ffns = []Kind{MLP, FusedMLP, PlainMLP, RoutedExperts}

// Infer is a model's description from what its checkpoint says, with no
// code for the model: the decoder stack is the run of layers.N with the
// most layers, each layer's blocks the kinds whose tensors are under one
// of its paths, the norms by their place (input_layernorm before the
// mixer, post_attention_layernorm before the feed-forward block), and the
// sizes from the config's standard keys. A tensor in the stack no block
// claims is an error naming it: the model needs a block the library does
// not have yet.
func Infer(cfg Config, shapes map[string][]int) (Model, error) {
	// The stack: the root under which layers.N has the most N.
	count := map[string]map[int]bool{}
	for n := range shapes {
		if m := layerName.FindStringSubmatch(n); m != nil {
			i, _ := strconv.Atoi(m[2])
			if count[m[1]] == nil {
				count[m[1]] = map[int]bool{}
			}
			count[m[1]][i] = true
		}
	}
	root, layers := "", 0
	for r, is := range count {
		if len(is) > layers || len(is) == layers && r < root {
			root, layers = r, len(is)
		}
	}
	if layers == 0 {
		return Model{}, fmt.Errorf("no layers.N in the checkpoint")
	}
	if n := cfg.Int("num_hidden_layers"); n != 0 && n != layers {
		return Model{}, fmt.Errorf("%d layers under %q, config.json says %d", layers, root, n)
	}
	shapes, joins, plusOne, err := published(cfg, shapes)
	if err != nil {
		return Model{}, err
	}
	// Names the library reads by other spellings.
	shapes, renames := respell(shapes, root)
	if len(renames) == 0 {
		renames = nil
	}
	shapes, stacks := stackExperts(shapes)
	// Paths keep the stack's own "model.": the prefix is what is above it
	// ("language_model." in a multimodal checkpoint).
	// A root of one name (Nemotron-H's "backbone.") is the stack's own too.
	prefix, base := root, ""
	if strings.HasSuffix(root, "model.") {
		prefix, base = strings.TrimSuffix(root, "model."), "model."
	} else if strings.Count(root, ".") == 1 {
		prefix, base = "", root
	}
	has := func(path string) bool { _, ok := shapes[prefix+path]; return ok }

	heads, kvHeads := cfg.Int("num_attention_heads"), cfg.Int("num_key_value_heads")
	if n := cfg.Int("num_heads"); n != 0 && n != heads {
		return Model{}, fmt.Errorf("num_heads %d, num_attention_heads %d", n, heads)
	}
	if t, ok := cfg["theta"].(float64); ok {
		if r, ok := cfg["rope_theta"].(float64); !ok || r != t {
			return Model{}, fmt.Errorf("theta %v, rope_theta %v", t, cfg["rope_theta"])
		}
	}
	if g := cfg.Int("num_query_groups"); g != 0 { // Megatron's spelling (Nemotron-H 9B v2)
		if kvHeads != 0 && kvHeads != g {
			return Model{}, fmt.Errorf("num_query_groups %d, num_key_value_heads %d", g, kvHeads)
		}
		kvHeads = g
	}
	if kvHeads == 0 {
		kvHeads = heads
	}
	headDim := cfg.Int("head_dim")
	if a := cfg.Int("attention_head_dim"); a != 0 { // Hunyuan's spelling
		if headDim != 0 && headDim != a {
			return Model{}, fmt.Errorf("head_dim %d, attention_head_dim %d", headDim, a)
		}
		headDim = a
	}
	// A latent attention's head: its unrotated and rotated key parts.
	nope, rope := cfg.Int("qk_nope_head_dim"), cfg.Int("qk_rope_head_dim")
	if nope > 0 && rope > 0 {
		// qk_head_dim is the two parts summed where the config gives it:
		// the parts are what the tensors have. A class default's head_dim
		// beside them is not read: the parts say the head's width.
		if h := cfg.Int("qk_head_dim"); h != 0 && h != nope+rope {
			return Model{}, fmt.Errorf("qk_head_dim %d, qk_nope_head_dim + qk_rope_head_dim %d", h, nope+rope)
		}
		headDim = nope + rope
	}
	if headDim == 0 && heads > 0 {
		headDim = cfg.Int("hidden_size") / heads
	}
	m := Model{
		Type:    cfg.String("model_type"),
		Prefix:  prefix,
		Renames: renames,
		Stacks:  stacks,
		Joins:   joins,
		PlusOne: plusOne,
		Dims: Dims{
			KVHeads: kvHeads, HeadDim: headDim, KVBytes: 2,
			LinKHeads: cfg.Int("linear_num_key_heads"), LinVHeads: cfg.Int("linear_num_value_heads"),
			LinKDim: cfg.Int("linear_key_head_dim"), LinVDim: cfg.Int("linear_value_head_dim"),
			ConvKernel: cfg.Int("linear_conv_kernel_dim"),
		},
	}
	if m.Act, err = activation(cfg); err != nil {
		return Model{}, err
	}
	if m.FP8Block, err = fp8Block(cfg); err != nil {
		return Model{}, err
	}
	if s, ok := cfg["query_pre_attn_scalar"].(float64); ok && s > 0 {
		m.AttnScale = 1 / math.Sqrt(s)
	}
	if s, ok := cfg["attention_multiplier"].(float64); ok && s > 0 {
		if m.AttnScale != 0 {
			return Model{}, fmt.Errorf("query_pre_attn_scalar and attention_multiplier both set the attention's scale")
		}
		m.AttnScale = s
	}
	m.EmbedScale, _ = cfg["embedding_multiplier"].(float64)
	m.ResidualScale, _ = cfg["residual_multiplier"].(float64)
	if s, ok := cfg["logits_scaling"].(float64); ok && s != 0 {
		m.LogitScale = 1 / s
	}
	if s, ok := cfg["logit_scale"].(float64); ok && s != 0 { // Cohere's
		if m.LogitScale != 0 {
			return Model{}, fmt.Errorf("logits_scaling and logit_scale both scale the logits")
		}
		m.LogitScale = s
	}
	m.AttnSoftcap, _ = cfg["attn_logit_softcapping"].(float64)
	m.FinalSoftcap, _ = cfg["final_logit_softcapping"].(float64)
	// Muse Glimmer's: q and k normed with no weight (the stack below checks
	// it has no norms), q·k scaled by qk_scale_factor (plainQKScale); the
	// logits times output_multiplier, then capped.
	if f, ok := cfg["qk_scale_factor"].(float64); ok && f > 0 {
		if m.AttnScale != 0 {
			return Model{}, fmt.Errorf("qk_scale_factor and %v both set the attention's scale", map[bool]string{true: "query_pre_attn_scalar", false: "attention_multiplier"}[cfg["query_pre_attn_scalar"] != nil])
		}
		m.AttnScale, m.QKNormPlain = plainQKScale(cfg, f, headDim), true
	}
	if s, ok := cfg["output_multiplier"].(float64); ok && s != 0 {
		if m.LogitScale != 0 {
			return Model{}, fmt.Errorf("output_multiplier and another key both scale the logits")
		}
		m.LogitScale = s
	}
	if c, ok := cfg["output_soft_cap_temp"].(float64); ok && c > 0 {
		if m.FinalSoftcap != 0 && m.FinalSoftcap != c {
			return Model{}, fmt.Errorf("output_soft_cap_temp %v, final_logit_softcapping %v", c, m.FinalSoftcap)
		}
		m.FinalSoftcap = c
	}
	m.OutNormEps, _ = cfg["post_norm_eps"].(float64)
	if m.RopeTheta, err = ntkAlpha(cfg, headDim); err != nil {
		return Model{}, err
	}
	if m.RopeFactors, m.RopeMScale, err = longRope(cfg, headDim); err != nil {
		return Model{}, err
	}
	noRope, err := layersWithoutRope(cfg, layers)
	if err != nil {
		return Model{}, err
	}
	if s := cfg.Int("sliding_window_size"); s != 0 && s != cfg.Int("sliding_window") {
		return Model{}, fmt.Errorf("sliding_window_size %d, sliding_window %d", s, cfg.Int("sliding_window"))
	}
	windows, err := layerWindows(cfg, layers)
	if err != nil {
		return Model{}, err
	}
	embed := base + "embed_tokens"
	if !has(embed + ".weight") {
		return Model{}, fmt.Errorf("no %s.weight", prefix+embed)
	}
	m.Embed = Block{Kind: Embedding, Path: embed}
	// The streams' last hyper-connection mixes them in the final norm's
	// place (Qwen4's).
	mixer := base + "hyper_connection_mixer"
	if !has(base+"norm.weight") && !has(mixer+".hc_norm.weight") {
		return Model{}, fmt.Errorf("no %snorm.weight", root)
	}
	// A norm is a LayerNorm when it has a bias, or the config names only
	// LayerNorm's epsilon.
	rmsKey := "rms_norm_eps"
	if _, ok := cfg[rmsKey]; !ok {
		rmsKey = "norm_eps" // LFM2's
	}
	_, rmsEps := cfg[rmsKey].(float64)
	lnEps, layerEps := cfg["layer_norm_eps"].(float64)
	norm := func(p string) Block {
		if has(p+".bias") || layerEps && !rmsEps {
			return Block{Kind: LayerNorm, Path: p}
		}
		return Block{Kind: RMSNorm, Path: p}
	}
	if m.NormEps, _ = cfg[rmsKey].(float64); !rmsEps && layerEps {
		m.NormEps = lnEps
	}
	if e, ok := cfg["layer_norm_epsilon"].(float64); ok && m.NormEps != 0 && e != m.NormEps { // Nemotron-H's, again
		return Model{}, fmt.Errorf("layer_norm_epsilon %v, the norms' epsilon %v", e, m.NormEps)
	}
	if f, ok := cfg["partial_rotary_factor"].(float64); ok && f > 0 && f < 1 {
		if d := int(math.Round(float64(headDim) * f)); d%2 != 0 || d == 0 {
			return Model{}, fmt.Errorf("partial_rotary_factor %v rotates %d of a head's %d dimensions: not pairs", f, d, headDim)
		}
		m.RotaryFraction = f
	}
	if has(base + "norm.weight") {
		m.Norm = norm(base + "norm")
	}
	if has("lm_head.weight") {
		m.Head = &Block{Kind: Linear, Path: "lm_head"}
	} else {
		for _, k := range []string{"tie_word_embeddings", "tie_embedding"} {
			if t, ok := cfg[k].(bool); ok && !t {
				return Model{}, fmt.Errorf("config.json's %s says the head is not tied, and there is no %slm_head.weight", k, prefix)
			}
		}
	}

	// A kind is at path p when every tensor it owns is under p.
	at := func(k Kind, p string) bool {
		for _, t := range tensors[k] {
			if !has(p + "." + t) {
				return false
			}
		}
		return true
	}
	// GatedAttention's q_proj gives the queries and a gate: twice the heads,
	// beside keys and values of the usual heads. Heads twice as wide
	// (global_head_dim, Gemma 4's global layers) are not a gate.
	gated := func(p string) bool {
		q, k := shapes[prefix+p+".q_proj.weight"], shapes[prefix+p+".k_proj.weight"]
		wide := cfg.Int("global_head_dim")
		return len(q) > 0 && len(k) > 0 && heads > 0 && q[0] == 2*heads*headDim && k[0] == kvHeads*headDim &&
			has(p+".v_proj.weight") && (wide == 0 || q[0] != heads*wide)
	}
	sharedFrom := 0 // the first layer reading another's keys and values
	if n := cfg.Int("num_kv_shared_layers"); n > 0 {
		sharedFrom = layers - n
	}
	for i := 0; i < layers; i++ {
		lp := fmt.Sprintf("%slayers.%d", base, i)
		subs := map[string]bool{} // the layer's first path components
		for n := range shapes {
			if rest, ok := strings.CutPrefix(n, prefix+lp+"."); ok {
				subs[strings.SplitN(rest, ".", 2)[0]] = true
			}
		}
		names := make([]string, 0, len(subs))
		for s := range subs {
			names = append(names, s)
		}
		sort.Strings(names)
		var l Layer
		// With a norm named before the feed-forward block
		// (pre_feedforward_layernorm, pre_mlp_layernorm),
		// post_attention_layernorm norms the mixer's output (Gemma's
		// sandwich); so it does in a layer with no input norm whose
		// feed-forward output is normed (OLMo 2's and EXAONE 4's post-norm
		// layer); beside a norm named after the mixer
		// (post_self_attn_layernorm, GLM-4's) or else, it is the norm
		// before the feed-forward block (Llama's).
		hasNorm := func(s string) bool { return has(lp + "." + s + ".weight") }
		preFFN := hasNorm("pre_feedforward_layernorm") || hasNorm("pre_mlp_layernorm")
		ffnOut := hasNorm("post_feedforward_layernorm") || hasNorm("post_mlp_layernorm")
		postOnly := !hasNorm("input_layernorm") && !preFFN && ffnOut && hasNorm("post_attention_layernorm")
		sandwich := (preFFN || postOnly) && !hasNorm("post_self_attn_layernorm") && !hasNorm("post_attn_norm")
		for _, s := range names {
			p := lp + "." + s
			switch {
			case s == "input_layernorm" && has(p+".weight"):
				l.InputNorm = norm(p)
			case s == "post_attention_layernorm" && has(p+".weight") && sandwich,
				s == "post_self_attn_layernorm" && has(p+".weight"),
				s == "post_attn_norm" && has(p+".weight"): // Muse Glimmer's
				if l.MixerOutNorm.Kind != "" {
					return Model{}, fmt.Errorf("%s: two norms after the mixer, %s and %s", prefix+lp, l.MixerOutNorm.Path, p)
				}
				l.MixerOutNorm = norm(p)
			case s == "post_attention_layernorm" && has(p+".weight"),
				s == "pre_feedforward_layernorm" && has(p+".weight"),
				s == "pre_mlp_layernorm" && has(p+".weight"):
				if l.PostNorm.Kind != "" {
					return Model{}, fmt.Errorf("%s: two norms before the feed-forward block, %s and %s", prefix+lp, l.PostNorm.Path, p)
				}
				l.PostNorm = norm(p)
			case s == "post_feedforward_layernorm" && has(p+".weight"),
				s == "post_mlp_layernorm" && has(p+".weight"),
				s == "post_ffn_norm" && has(p+".weight"): // Muse Glimmer's
				if l.FFNOutNorm.Kind != "" {
					return Model{}, fmt.Errorf("%s: two norms after the feed-forward block, %s and %s", prefix+lp, l.FFNOutNorm.Path, p)
				}
				l.FFNOutNorm = norm(p)
			// A second feed-forward branch's norms (Gemma 4's experts beside
			// its MLP): before the branch, after the first, after the second.
			case s == "pre_feedforward_layernorm_2" && has(p+".weight"):
				l.SideNorm = norm(p)
			case s == "post_feedforward_layernorm_1" && has(p+".weight"):
				l.FFNMidNorm = norm(p)
			case s == "post_feedforward_layernorm_2" && has(p+".weight"):
				l.SideOutNorm = norm(p)
			case at(StackedExperts, p):
				l.Side = Block{Kind: StackedExperts, Path: p}
			case s == "layer_scalar" && has(p):
				if sh := shapes[prefix+p]; len(sh) != 1 || sh[0] != 1 {
					return Model{}, fmt.Errorf("%s: shape %v, a layer's scalar is [1]", prefix+p, sh)
				}
				l.Scalar = Block{Kind: LayerScalar, Path: lp}
			// Gemma 3n's: a low-rank branch, the streams' mixing, and the
			// per-layer input's three tensors at the layer's own path.
			case at(Laurel, p):
				l.Laurel = Block{Kind: Laurel, Path: p}
			case at(AltUp, p):
				l.AltUp = Block{Kind: AltUp, Path: p}
			// Qwen4's: the hyper-connections around the mixer and the
			// feed-forward block, in the norms' place, and the n-gram
			// embedding before the layer.
			case s == "attn_hyper_connection" && at(HyperConnection, p):
				l.MixerHC = Block{Kind: HyperConnection, Path: p}
			case s == "mlp_hyper_connection" && at(HyperConnection, p):
				l.FFNHC = Block{Kind: HyperConnection, Path: p}
			case s == "ple" && at(NGramEmbedding, p):
				l.NGram = Block{Kind: NGramEmbedding, Path: p}
			// DeepSeek V4.1's: the streams' mixes beside the norms, and the
			// lookup before the layer.
			case s == "attn_hyper_connection" && at(SinkhornHyperConnection, p):
				l.MixerHC = Block{Kind: SinkhornHyperConnection, Path: p}
			case s == "mlp_hyper_connection" && at(SinkhornHyperConnection, p):
				l.FFNHC = Block{Kind: SinkhornHyperConnection, Path: p}
			case s == "engram" && at(Engram, p):
				l.Engram = Block{Kind: Engram, Path: p}
			case s == "per_layer_input_gate" && at(PerLayerGate, lp):
				l.PerLayer = Block{Kind: PerLayerGate, Path: lp}
			case (s == "per_layer_projection" || s == "post_per_layer_input_norm") && at(PerLayerGate, lp):
			// A layer reading an earlier one's keys and values whose own
			// projections of them the checkpoint dropped (Model.streams
			// checks it against its source).
			case sharedFrom > 0 && i >= sharedFrom && at(SharedAttention, p) && !has(p+".k_proj.weight") && !has(p+".qkv_proj.weight"):
				if l.Mixer.Kind != "" {
					return Model{}, fmt.Errorf("%s: two mixers, %s and %s", prefix+lp, l.Mixer.Path, p)
				}
				l.Mixer = Block{Kind: SharedAttention, Path: p}
			default:
				for _, k := range mixers {
					if at(k, p) && (k != GatedAttention || gated(p)) && (k != Attention || !gated(p)) && (k != FusedAttention || !at(Attention, p)) {
						if l.Mixer.Kind != "" {
							return Model{}, fmt.Errorf("%s: two mixers, %s and %s", prefix+lp, l.Mixer.Path, p)
						}
						l.Mixer = Block{Kind: k, Path: p}
						break
					}
				}
				for _, k := range ffns {
					if at(k, p) && (k != PlainMLP || !at(MLP, p) && !at(RoutedExperts, p)) {
						l.FFN = Block{Kind: k, Path: p}
					}
				}
				if at(Router, p) && l.Mixer.Path != p && l.FFN.Path != p {
					l.Router = Block{Kind: Router, Path: p}
				}
				if at(Indexer, p+".indexer") && l.Mixer.Path == p {
					l.Indexer = Block{Kind: Indexer, Path: p + ".indexer"}
				}
				if l.Mixer.Path == p && l.Mixer.Kind == RankAttention {
					if at(RowIndexer, p+".indexer") {
						l.Indexer = Block{Kind: RowIndexer, Path: p + ".indexer"}
					}
					if at(Compressor, p+".compressor") {
						l.Compressor = Block{Kind: Compressor, Path: p + ".compressor"}
					}
				}
				if at(GatedSharedExpert, p) && l.FFN.Path == p && l.FFN.Kind == RoutedExperts {
					l.Shared = Block{Kind: GatedSharedExpert, Path: p}
				}
			}
		}
		if (l.Side.Kind == "") != (l.Router.Kind == "") || l.Side.Kind != "" && (l.SideNorm.Kind == "" || l.FFN.Kind == "" || l.FFN.Kind == RoutedExperts) {
			return Model{}, fmt.Errorf("%s (paths %v): experts beside the feed-forward block need a router, a norm before them and a dense block beside", prefix+lp, names)
		}
		if l.Side.Kind == "" && (l.SideNorm.Kind != "" || l.FFNMidNorm.Kind != "" || l.SideOutNorm.Kind != "") {
			return Model{}, fmt.Errorf("%s (paths %v): a second feed-forward branch's norms with no branch", prefix+lp, names)
		}
		if e, ok := cfg["enable_moe_block"].(bool); ok && e != (l.Side.Kind != "") {
			return Model{}, fmt.Errorf("%s: enable_moe_block %v, its tensors say %v", prefix+lp, e, l.Side.Kind != "")
		}
		// One norm before both blocks: they run side by side.
		l.Parallel = l.PostNorm.Kind == "" && l.MixerOutNorm.Kind == "" && l.InputNorm.Kind != "" && l.Mixer.Kind != "" && l.FFN.Kind != ""
		if p, ok := cfg["use_parallel_block"].(bool); ok && p != l.Parallel {
			return Model{}, fmt.Errorf("%s: use_parallel_block %v, its norms say %v", prefix+lp, p, l.Parallel)
		}
		// A layer of one block, its one norm before it (Nemotron-H's): a
		// mixer, or a feed-forward block that pairs with the mixer before.
		single := l.InputNorm.Kind != "" && l.PostNorm.Kind == "" && l.MixerOutNorm.Kind == "" && l.FFNOutNorm.Kind == "" && (l.Mixer.Kind == "") != (l.FFN.Kind == "")
		// A post-norm layer: each block's output normed, neither input.
		post := postOnly && l.MixerOutNorm.Kind != "" && l.FFNOutNorm.Kind != "" && l.Mixer.Kind != "" && l.FFN.Kind != ""
		// A layer between hyper-connections has them in its norms' place.
		// (Qwen4's; DeepSeek V4.1's mixes stand beside the norms.)
		hyper := l.MixerHC.Kind == HyperConnection && l.FFNHC.Kind == HyperConnection && l.InputNorm.Kind == "" && l.PostNorm.Kind == ""
		if l.MixerHC.Kind != l.FFNHC.Kind || (l.MixerHC.Kind == HyperConnection && !hyper) {
			return Model{}, fmt.Errorf("%s (paths %v): a hyper-connection around one block only, or beside a norm", prefix+lp, names)
		}
		if hyper && (l.Mixer.Kind == "" || l.FFN.Kind == "") {
			return Model{}, fmt.Errorf("%s (paths %v): no block of the library is its %s", prefix+lp, names, map[bool]string{true: "mixer (attention or recurrence)", false: "feed-forward block"}[l.Mixer.Kind == ""])
		}
		if !single && !post && !hyper && (l.InputNorm.Kind == "" || l.Mixer.Kind == "" || l.PostNorm.Kind == "" && !l.Parallel || l.FFN.Kind == "") {
			return Model{}, fmt.Errorf("%s (paths %v): no block of the library is its %s", prefix+lp, names, missingSlot(l))
		}
		if p, ok := cfg["hybrid_override_pattern"].(string); ok {
			if err := hybridPattern(p, i, l); err != nil {
				return Model{}, fmt.Errorf("%s: %w", prefix+lp, err)
			}
		}
		if ts, ok := cfg["layers_block_type"].([]any); ok { // the pattern by names
			var p []byte
			for _, t := range ts {
				p = append(p, map[any]byte{"mamba": 'M', "linear_attention": 'M', "attention": '*', "full_attention": '*', "mlp": '-', "moe": 'E'}[t])
			}
			if err := hybridPattern(string(p), i, l); err != nil {
				return Model{}, fmt.Errorf("%s: layers_block_type: %w", prefix+lp, err)
			}
		}
		if l.Mixer.Kind == Mamba2 {
			if err := m.mamba(cfg, shapes, prefix+l.Mixer.Path); err != nil {
				return Model{}, err
			}
		}
		if l.Mixer.Kind == ShortConv {
			sh := shapes[prefix+l.Mixer.Path+".conv.weight"]
			// [C, K, 1] (MLX's) or [C, 1, K] (PyTorch's).
			if len(sh) != 3 || sh[1] != 1 && sh[2] != 1 {
				return Model{}, fmt.Errorf("%s.conv.weight: shape %v, a depthwise convolution's is [C, K, 1]", prefix+l.Mixer.Path, sh)
			}
			c, k := sh[0], sh[1]*sh[2]
			if m.Dims.ShortConvDim != 0 && (c != m.Dims.ShortConvDim || k != m.Dims.ShortConvKernel) {
				return Model{}, fmt.Errorf("%s: a short convolution of %d channels and %d taps, another layer's has %d and %d", prefix+l.Mixer.Path, c, k, m.Dims.ShortConvDim, m.Dims.ShortConvKernel)
			}
			m.Dims.ShortConvDim, m.Dims.ShortConvKernel = c, k
			if n := cfg.Int("conv_L_cache"); n != 0 && n != k {
				return Model{}, fmt.Errorf("conv_L_cache %d, the convolution's weight has %d taps", n, k)
			}
		}
		if types, ok := cfg["layer_types"].([]any); ok && len(types) == layers {
			// A type that names attention, or a mixer that is not, against
			// the tensors; another name is not checked.
			k := l.Mixer.Kind
			isAttn := k.Attends()
			switch types[i] {
			case "full_attention", "sliding_attention", "attention", "chunked_attention":
				if !isAttn {
					return Model{}, fmt.Errorf("%s: layer_types[%d] %v, its tensors a %s", prefix+lp, i, types[i], k)
				}
			case "conv", "mamba", "linear_attention":
				if isAttn {
					return Model{}, fmt.Errorf("%s: layer_types[%d] %v, its tensors attention", prefix+lp, i, types[i])
				}
			}
		}
		l.Window, l.RopeBase, l.NoRope = windows[i], 0, noRope[i]
		if windows[i] > 0 {
			if f, ok := cfg["rope_local_base_freq"].(float64); ok {
				l.RopeBase = f
			}
		} else if rs, _ := cfg["rope_scaling"].(map[string]any); ropeType(rs) == "proportional" {
			// The global layers' RoPE (rope_parameters' full_attention).
			l.RopeProportional = 1
			if f, ok := rs["partial_rotary_factor"].(float64); ok {
				l.RopeProportional = f
			}
		}
		if f, err := typePartial(cfg, windows[i] > 0, headDim); err != nil {
			return Model{}, err
		} else if f > 0 && l.RopeProportional == 0 && !l.NoRope {
			l.RopePartial = f
		}
		if s, ok := cfg["use_sandwich_norm"].(bool); ok && s != (l.MixerOutNorm.Kind != "" && l.FFNOutNorm.Kind != "") {
			return Model{}, fmt.Errorf("%s: use_sandwich_norm %v, its norms say %v", prefix+lp, s, !s)
		}
		// A feed-forward block alone joins the mixer alone before it, its
		// norm as the layer's second: x + mixer(norm(x)), then + ffn(norm).
		if n := len(m.Layers); single && l.Mixer.Kind == "" {
			if n == 0 || m.Layers[n-1].FFN.Kind != "" || m.Layers[n-1].PostNorm.Kind != "" {
				return Model{}, fmt.Errorf("%s: a feed-forward block alone, after no mixer alone", prefix+lp)
			}
			m.Layers[n-1].PostNorm, m.Layers[n-1].FFN = l.InputNorm, l.FFN
			continue
		}
		m.Layers = append(m.Layers, l)
	}
	// The attention's optional tensors, the same in every layer.
	seen, qkSeen := false, false
	keysAsValues, _ := cfg["attention_k_eq_v"].(bool)
	for i := range m.Layers {
		l := &m.Layers[i]
		if l.Mixer.Kind != Attention && l.Mixer.Kind != FusedAttention {
			continue
		}
		fused := l.Mixer.Kind == FusedAttention
		hd, kvh := headDim, kvHeads
		if !fused {
			// A layer's own heads' width and cached heads, from its
			// projections (Gemma 4's global layers: global_head_dim and
			// num_global_key_value_heads).
			q, k := shapes[prefix+l.Mixer.Path+".q_proj.weight"], shapes[prefix+l.Mixer.Path+".k_proj.weight"]
			if heads > 0 && len(q) == 2 && len(k) == 2 && q[0] != heads*headDim {
				if q[0]%heads != 0 || k[0]%(q[0]/heads) != 0 {
					return Model{}, fmt.Errorf("%s: q_proj %v and k_proj %v for %d heads", prefix+l.Mixer.Path, q, k, heads)
				}
				hd = q[0] / heads
				kvh = k[0] / hd
				l.HeadDim, l.KVHeads = hd, kvh
			}
			if l.Window == 0 {
				if g := cfg.Int("global_head_dim"); g != 0 && g != hd && l.HeadDim != 0 {
					return Model{}, fmt.Errorf("%s: heads %d wide, global_head_dim %d", prefix+l.Mixer.Path, hd, g)
				}
				if g := cfg.Int("num_global_key_value_heads"); g != 0 && g != kvh && l.HeadDim != 0 {
					return Model{}, fmt.Errorf("%s: %d cached heads, num_global_key_value_heads %d", prefix+l.Mixer.Path, kvh, g)
				}
			}
			// No v_proj: the values are the keys' projection, as
			// attention_k_eq_v says for every layer reading all keys.
			l.KeysAsValues = !has(l.Mixer.Path + ".v_proj.weight")
			if l.KeysAsValues != (keysAsValues && l.Window == 0) {
				return Model{}, fmt.Errorf("%s: v_proj present %v, attention_k_eq_v %v, its window %d", prefix+l.Mixer.Path, !l.KeysAsValues, keysAsValues, l.Window)
			}
		}
		qk, bias := has(l.Mixer.Path+".q_norm.weight"), has(l.Mixer.Path+".q_proj.bias")
		if qk && m.QKNormPlain {
			return Model{}, fmt.Errorf("%s: q and k norms with weights, and qk_scale_factor, read as norms with none", prefix+l.Mixer.Path)
		}
		if l.Mixer.Kind == GatedAttention && !qk && !m.QKNormPlain {
			return Model{}, fmt.Errorf("%s: gated attention with no q and k norms, and no key saying they have no weight", prefix+l.Mixer.Path)
		}
		if fused {
			bias = has(l.Mixer.Path + ".qkv_proj.bias")
		}
		if !seen {
			m.QKNorm, m.QKVBias, seen = qk, bias, true
		}
		if qk != m.QKNorm || bias != m.QKVBias || qk != has(l.Mixer.Path+".k_norm.weight") ||
			!fused && bias != (has(l.Mixer.Path+".k_proj.bias") && (l.KeysAsValues || has(l.Mixer.Path+".v_proj.bias"))) {
			return Model{}, fmt.Errorf("%s: q and k norms or q, k and v biases differ from the other layers'", prefix+l.Mixer.Path)
		}
		// A norm over each head, or over the whole projection (OLMo 2's
		// and OLMoE's): the weights' widths say which.
		if qk {
			q, k := shapes[prefix+l.Mixer.Path+".q_norm.weight"], shapes[prefix+l.Mixer.Path+".k_norm.weight"]
			whole := len(q) == 1 && len(k) == 1 && q[0] == heads*hd && k[0] == kvh*hd && heads > 1
			if !whole && (len(q) != 1 || q[0] != hd || len(k) != 1 || k[0] != hd) {
				return Model{}, fmt.Errorf("%s: q and k norms of shapes %v and %v, neither a head's [%d] nor the projections'", prefix+l.Mixer.Path, q, k, hd)
			}
			if qkSeen && whole != m.QKNormWhole {
				return Model{}, fmt.Errorf("%s: q and k norms over the whole projection in some layers only", prefix+l.Mixer.Path)
			}
			m.QKNormWhole, qkSeen = whole, true
		}
	}
	if err := m.mla(cfg, shapes); err != nil {
		return Model{}, err
	}
	if ts, ok := cfg["mlp_layer_types"].([]any); ok {
		if len(ts) != len(m.Layers) {
			return Model{}, fmt.Errorf("mlp_layer_types has %d layers, the stack %d", len(ts), len(m.Layers))
		}
		for i, t := range ts {
			if sparse := m.Layers[i].FFN.Kind == RoutedExperts; t != map[bool]string{true: "sparse", false: "dense"}[sparse] {
				return Model{}, fmt.Errorf("mlp_layer_types[%d] %v, the layer's tensors a %s", i, t, m.Layers[i].FFN.Kind)
			}
		}
	}
	if err := m.experts(cfg, shapes); err != nil {
		return Model{}, err
	}
	if err := m.streams(cfg, shapes, base); err != nil {
		return Model{}, err
	}
	if err := m.hyper(cfg, shapes, base); err != nil {
		return Model{}, err
	}
	if err := m.rank(cfg, shapes, base); err != nil {
		return Model{}, err
	}
	// Every tensor in the stack must belong to a block; the head is beside it.
	var stack []string
	for n := range shapes {
		if strings.HasPrefix(n, root) || strings.HasPrefix(n, prefix+"lm_head.") {
			stack = append(stack, n)
		}
	}
	missing, unclaimed := m.Check(stack)
	if len(missing) > 0 || len(unclaimed) > 0 {
		return Model{}, fmt.Errorf("blocks the library does not have: missing %v, unclaimed %v", first(missing), first(unclaimed))
	}
	return m, nil
}

// activation is the MLPs' activation from the config: hidden_activation
// when it is there (Gemma's, which hidden_act does not describe), else
// hidden_act; SiLU when neither is.
func activation(cfg Config) (string, error) {
	if a := cfg.String("mamba_hidden_act"); a != "" && a != "silu" && a != "swish" {
		return "", fmt.Errorf("mamba_hidden_act %q: a block the library does not have", a)
	}
	a := cfg.String("mlp_hidden_act") // Nemotron-H's: the MLPs' and experts'
	if a == "" {
		a = cfg.String("hidden_activation")
	}
	if a == "" {
		a = cfg.String("hidden_act")
	}
	return activationOf(a)
}

// fp8Block is the side of a block of the checkpoint's fp8 weights one f32
// scale covers, from quantization_config: quant_method "fp8", fmt "e4m3",
// weight_block_size [n, n]. 0 for a checkpoint that is not fp8. Another
// format is refused, not read as e4m3, and so is a block size the config
// does not give: the side is the checkpoint's to state.
func fp8Block(cfg Config) (int, error) {
	q, _ := cfg["quantization_config"].(map[string]any)
	if q == nil {
		if cfg.String("quant_method") == "" {
			return 0, nil
		}
		q = cfg // flattened into the root
	}
	quant, _ := q["quant_method"].(string)
	if quant != "fp8" {
		return 0, nil
	}
	if f, ok := q["fmt"].(string); ok && f != "" && f != "e4m3" {
		return 0, fmt.Errorf("quantization_config fmt %q: only e4m3 fp8 weights are read", f)
	}
	ws, ok := q["weight_block_size"].([]any)
	if !ok {
		return 0, fmt.Errorf("quantization_config: quant_method fp8 with no weight_block_size: the side of a block scale is the config's to give")
	}
	if len(ws) != 2 {
		return 0, fmt.Errorf("weight_block_size %v: only square blocks are read", ws)
	}
	h, _ := ws[0].(float64)
	w, _ := ws[1].(float64)
	if h <= 0 || h != w {
		return 0, fmt.Errorf("weight_block_size %v: only square blocks are read", ws)
	}
	return int(h), nil
}

// activationOf is the activation a name gives.
func activationOf(a string) (string, error) {
	switch a {
	case "", "silu", "swish":
		return "silu", nil
	case "gelu_pytorch_tanh", "gelu_new", "gelu_fast":
		return "gelu_tanh", nil
	case "relu2": // relu, squared
		return "relu2", nil
	case "xielu": // Apertus's, its parameters the MLP's act_fn tensors
		return "xielu", nil
	}
	return "", fmt.Errorf("activation %q: a block the library does not have", a)
}

// typePartial is the share of a head RoPE rotates in a layer of the
// window's type when rope_parameters names it by layer type (LFM3's
// full_attention: 0.5), 0 for none or the whole head. A share with a RoPE
// type of its own (proportional, yarn, ...) is that type's, not this.
func typePartial(cfg Config, windowed bool, headDim int) (float64, error) {
	rp, _ := cfg["rope_parameters"].(map[string]any)
	key := "full_attention"
	if windowed {
		key = "sliding_attention"
	}
	p, _ := rp[key].(map[string]any)
	f, ok := p["partial_rotary_factor"].(float64)
	if !ok || f >= 1 {
		return 0, nil
	}
	if t := ropeType(p); t != "" && t != "default" {
		return 0, nil
	}
	if d := int(math.Round(float64(headDim) * f)); f <= 0 || d%2 != 0 || d == 0 {
		return 0, fmt.Errorf("rope_parameters.%s.partial_rotary_factor %v rotates %d of a head's %d dimensions: not pairs", key, f, d, headDim)
	}
	if g, ok := cfg["partial_rotary_factor"].(float64); ok && g != f {
		return 0, fmt.Errorf("partial_rotary_factor %v, rope_parameters.%s's %v", g, key, f)
	}
	return f, nil
}

// layerWindows is each layer's sliding window from the config, 0 for a
// layer that reads every key: layer_types when it is there
// ("sliding_attention" or "full_attention"), else sliding_window_pattern
// (layer i windowed unless i+1 is a multiple of it, or its letters: L a
// windowed layer, G a global one), else every layer
// windowed by sliding_window unless use_sliding_window is false.
func layerWindows(cfg Config, layers int) ([]int, error) {
	out := make([]int, layers)
	w := cfg.Int("sliding_window")
	if w <= 0 || w >= cfg.Int("max_position_embeddings") && cfg.Int("max_position_embeddings") > 0 {
		return out, nil // none, or one no context reaches (Phi-3.5's 262,144)
	}
	if types, ok := cfg["layer_types"].([]any); ok {
		if len(types) != layers {
			return nil, fmt.Errorf("layer_types has %d entries for %d layers", len(types), layers)
		}
		for i, t := range types {
			switch t {
			case "sliding_attention":
				out[i] = w
			case "full_attention":
			default:
				// Another mixer (LFM3's conv): its tensors say which, and
				// Infer checks that it is not attention.
			}
		}
		return out, nil
	}
	if p := cfg.Int("sliding_window_pattern"); p > 0 {
		for i := range out {
			if (i+1)%p != 0 {
				out[i] = w
			}
		}
		return out, nil
	}
	// The pattern in letters, L a windowed (local) layer and G a global one
	// (EXAONE 4's "LLLG", transformers' Exaone4Config), repeating.
	if p, ok := cfg["sliding_window_pattern"].(string); ok && p != "" {
		if strings.Trim(p, "LG") != "" {
			return nil, fmt.Errorf("sliding_window_pattern %q: letters other than L and G", p)
		}
		for i := range out {
			if p[i%len(p)] == 'L' {
				out[i] = w
			}
		}
		return out, nil
	}
	if u, ok := cfg["use_sliding_window"].(bool); ok && !u {
		return out, nil
	}
	for i := range out {
		out[i] = w
	}
	return out, nil
}

// plainQKScale is the scale of q·k qk_scale_factor f gives: over head_dim in
// the first checkpoints' own config (43.78 for heads of 128), over its root
// in transformers' (3.87, Muse Glimmer 1.5's; its modeling code scales q by f
// and q·k by 1/sqrt(head_dim)). 0.342 both.
func plainQKScale(cfg Config, f float64, headDim int) float64 {
	if _, own := cfg["output_soft_cap_temp"]; own {
		return f / float64(headDim)
	}
	return f / math.Sqrt(float64(headDim))
}

// layersWithoutRope is each layer's NoRope from the config:
// no_rope_layers when it is there (1 a layer that rotates, 0 one that does
// not: SmolLM3's), else no_rope_layer_interval n (layer i rotates unless
// i+1 is a multiple of n), else layer_rope_theta (a base a layer, 0 for one
// that does not rotate: Muse Glimmer 1.5's; its forward rotates the others by
// the model's base, so another base is refused), else none.
func layersWithoutRope(cfg Config, layers int) ([]bool, error) {
	out := make([]bool, layers)
	switch p := cfg["position_embedding_type"]; p {
	case nil, "rope", "rope_gptj": // GPT-J's pairs: the self-check finds the layout
	case "nope": // no layer rotates (Granite 4.0-H's)
		for i := range out {
			out[i] = true
		}
		return out, nil
	default:
		return nil, fmt.Errorf("position_embedding_type %v: a block the library does not have", p)
	}
	// No RoPE base in the config, nor in its class's defaults (hfconfig):
	// nothing to rotate by (Nemotron-H 4B's attention).
	if _, base := cfg["rope_theta"]; !base && cfg["rope_scaling"] == nil && cfg["rope_parameters"] == nil {
		for i := range out {
			out[i] = true
		}
		return out, nil
	}
	if ls, ok := cfg["no_rope_layers"].([]any); ok {
		if len(ls) != layers {
			return nil, fmt.Errorf("no_rope_layers has %d entries for %d layers", len(ls), layers)
		}
		for i, v := range ls {
			switch v {
			case float64(0):
				out[i] = true
			case float64(1):
			default:
				return nil, fmt.Errorf("no_rope_layers[%d] %v: 0 or 1", i, v)
			}
		}
		return out, nil
	}
	if n := cfg.Int("no_rope_layer_interval"); n > 0 {
		for i := range out {
			out[i] = (i+1)%n == 0
		}
		return out, nil
	}
	if ls, ok := cfg["layer_rope_theta"].([]any); ok {
		if len(ls) != layers {
			return nil, fmt.Errorf("layer_rope_theta has %d entries for %d layers", len(ls), layers)
		}
		base, ok := cfg["rope_theta"].(float64)
		if rp, _ := cfg["rope_parameters"].(map[string]any); !ok {
			base, _ = rp["rope_theta"].(float64)
		}
		for i, v := range ls {
			if out[i] = v == float64(0); !out[i] && v != base {
				return nil, fmt.Errorf("layer_rope_theta[%d] %v: 0 or the model's rope_theta %v", i, v, base)
			}
		}
	}
	return out, nil
}

// longRope is longrope's per-pair factors and its attention factor
// (Phi-3's rope_scaling): the short_factor, which transformers reads up to
// original_max_position_embeddings tokens, and the factor on the rotated
// q and k, rope_scaling's attention_factor or
// sqrt(1 + ln(max_position_embeddings/original)/ln(original)). Past the
// original length transformers and vLLM read a whole sequence with
// long_factor instead, keys cached under the short ones; here every
// position takes the short factors. nil when rope_scaling is not longrope.
func longRope(cfg Config, headDim int) ([]float64, float64, error) {
	rs, _ := cfg["rope_scaling"].(map[string]any)
	if ropeType(rs) == "yarn" {
		return yarn(cfg, rs, headDim)
	}
	if ropeType(rs) != "longrope" {
		return nil, 0, nil
	}
	// A partial rotation (Phi-4-mini's 0.75) has a factor a rotated pair,
	// and the attention factor multiplies only the rotated dimensions.
	rotated := headDim
	if p, ok := cfg["partial_rotary_factor"].(float64); ok && p > 0 && p < 1 {
		rotated = int(math.Round(float64(headDim) * p))
	}
	short, _ := rs["short_factor"].([]any)
	if len(short) != rotated/2 {
		return nil, 0, fmt.Errorf("longrope's short_factor has %d entries, a head rotates %d pairs", len(short), rotated/2)
	}
	fs := make([]float64, len(short))
	for i, v := range short {
		f, ok := v.(float64)
		if !ok || f <= 0 {
			return nil, 0, fmt.Errorf("longrope's short_factor[%d] %v", i, v)
		}
		fs[i] = f
	}
	orig := cfg.Int("original_max_position_embeddings")
	if o, ok := rs["original_max_position_embeddings"].(float64); ok {
		orig = int(o)
	}
	mscale := 1.0
	if a, ok := rs["attention_factor"].(float64); ok {
		mscale = a
	} else if maxPos := cfg.Int("max_position_embeddings"); orig > 0 && maxPos > orig {
		mscale = math.Sqrt(1 + math.Log(float64(maxPos)/float64(orig))/math.Log(float64(orig)))
	}
	return fs, mscale, nil
}

// ntkAlpha is RoPE's base under rope_scaling "dynamic" with an alpha
// (Hunyuan's NTK-alpha): rope_theta times alpha^(d/(d-2)), d the rotated
// dimensions; 0 for the config's base. A dynamic scaling with no alpha
// changes nothing within max_position_embeddings, at any factor.
func ntkAlpha(cfg Config, headDim int) (float64, error) {
	rs, _ := cfg["rope_scaling"].(map[string]any)
	if ropeType(rs) != "dynamic" {
		return 0, nil
	}
	a, _ := rs["alpha"].(float64)
	if a == 0 {
		// transformers scales the base only past max_position_embeddings,
		// which the engine serves no further (ContextLength): plain RoPE at
		// any factor (InternLM3's 6).
		return 0, nil
	}
	base, _ := cfg["rope_theta"].(float64)
	if base == 0 {
		base = 10000
	}
	d := float64(headDim)
	if p, ok := cfg["partial_rotary_factor"].(float64); ok && p > 0 {
		d = math.Round(d * p)
	}
	return base * math.Pow(a, d/(d-2)), nil
}

// hybridPattern checks layer i against Nemotron-H's hybrid_override_pattern:
// M a Mamba-2 mixer, * attention, - an MLP, E routed experts, each a layer
// of its own.
func hybridPattern(p string, i int, l Layer) error {
	if i >= len(p) {
		return fmt.Errorf("hybrid_override_pattern %q has no layer %d", p, i)
	}
	want := map[byte]func() bool{
		'M': func() bool { return l.Mixer.Kind == Mamba2 && l.FFN.Kind == "" },
		'*': func() bool { return l.Mixer.Kind.Attends() && l.FFN.Kind == "" },
		'-': func() bool {
			return l.Mixer.Kind == "" && (l.FFN.Kind == MLP || l.FFN.Kind == PlainMLP || l.FFN.Kind == FusedMLP)
		},
		'E': func() bool { return l.Mixer.Kind == "" && l.FFN.Kind == RoutedExperts },
	}[p[i]]
	if want == nil || !want() {
		return fmt.Errorf("hybrid_override_pattern says %q, the tensors a %s and a %s", p[i], l.Mixer.Kind, l.FFN.Kind)
	}
	return nil
}

func missingSlot(l Layer) string {
	switch {
	case l.InputNorm.Kind == "":
		return "input norm"
	case l.Mixer.Kind == "":
		return "mixer (attention or recurrence)"
	case l.PostNorm.Kind == "":
		return "norm after the mixer"
	}
	return "feed-forward block"
}

func first(s []string) []string { return s[:min(len(s), 6)] }

// mamba reads a Mamba-2 layer's sizes at path from its tensors, the
// groups from the config (mamba_n_groups, n_groups; 1 when neither), and
// checks them against the config's other sizes and the other layers'.
func (m *Model) mamba(cfg Config, shapes map[string][]int, path string) error {
	pick := func(keys ...string) int {
		for _, k := range keys {
			if v := cfg.Int(k); v != 0 {
				return v
			}
		}
		return 0
	}
	g := pick("mamba_n_groups", "n_groups", "mamba_num_groups")
	if g == 0 {
		g = 1
	}
	for _, k := range []string{"mamba_n_groups", "n_groups", "mamba_num_groups"} {
		if v := pick(k); v != 0 && v != g {
			return fmt.Errorf("%s: %s %d, another key says %d groups", path, k, v, g)
		}
	}
	a, w, n := shapes[path+".A_log"], shapes[path+".conv1d.weight"], shapes[path+".norm.weight"]
	if len(a) != 1 || len(w) != 3 || w[1] != 1 && w[2] != 1 || len(n) != 1 || n[0]%a[0] != 0 || (w[0]-n[0])%(2*g) != 0 {
		return fmt.Errorf("%s: A_log %v, conv1d %v, norm %v: not Mamba-2's sizes", path, a, w, n)
	}
	d := Dims{MambaHeads: a[0], MambaHeadDim: n[0] / a[0], MambaGroups: g, MambaState: (w[0] - n[0]) / (2 * g), MambaKernel: w[1] * w[2]}
	for _, c := range []struct {
		got  int
		keys []string
	}{
		{d.MambaHeads, []string{"mamba_n_heads", "mamba_num_heads"}},
		{d.MambaHeadDim, []string{"mamba_d_head", "mamba_head_dim"}},
		{d.MambaState, []string{"mamba_d_state", "ssm_state_size", "mamba_state_dim"}},
		{d.MambaKernel, []string{"mamba_d_conv", "conv_kernel"}},
	} {
		for _, k := range c.keys {
			if v := pick(k); v != 0 && v != c.got {
				return fmt.Errorf("%s: %s %d, the tensors give %d", path, k, v, c.got)
			}
		}
	}
	if m.Dims.MambaHeads != 0 && (m.Dims.MambaHeads != d.MambaHeads || m.Dims.MambaHeadDim != d.MambaHeadDim || m.Dims.MambaState != d.MambaState || m.Dims.MambaKernel != d.MambaKernel) {
		return fmt.Errorf("%s: Mamba-2 sizes differ from another layer's", path)
	}
	m.Dims.MambaHeads, m.Dims.MambaHeadDim, m.Dims.MambaGroups, m.Dims.MambaState, m.Dims.MambaKernel = d.MambaHeads, d.MambaHeadDim, d.MambaGroups, d.MambaState, d.MambaKernel
	return nil
}

// experts reads the routed experts' sizes: their number from the stacked
// tensors (checked against num_experts, num_local_experts or
// n_routed_experts), how many a token takes (num_experts_per_tok, needed),
// and whether their weights are renormalized (norm_topk_prob; nil when the
// config does not say).
func (m *Model) experts(cfg Config, shapes map[string][]int) error {
	for _, l := range m.Layers {
		if l.Side.Kind != "" {
			n := 0
			for _, p := range []string{"gate_proj", "up_proj", "down_proj"} {
				sh, ok := shapes[m.Prefix+l.Side.Path+".switch_glu."+p+".weight"]
				if p == "gate_proj" && !ok {
					continue
				}
				if len(sh) != 3 || n != 0 && sh[0] != n {
					return fmt.Errorf("%s.switch_glu.%s: shape %v, stacked experts are [experts, out, in]", m.Prefix+l.Side.Path, p, sh)
				}
				n = sh[0]
			}
			if r := shapes[m.Prefix+l.Router.Path+".proj.weight"]; len(r) != 2 || r[0] != n {
				return fmt.Errorf("%s.proj: shape %v for %d experts", m.Prefix+l.Router.Path, r, n)
			}
			if r, ok := shapes[m.Prefix+l.Router.Path+".per_expert_scale"]; ok && (len(r) != 1 || r[0] != n) {
				return fmt.Errorf("%s.per_expert_scale: shape %v for %d experts", m.Prefix+l.Router.Path, r, n)
			}
			if m.Experts != 0 && m.Experts != n {
				return fmt.Errorf("%s: %d experts, another layer has %d", m.Prefix+l.Side.Path, n, m.Experts)
			}
			m.Experts = n
			continue
		}
		if l.FFN.Kind != RoutedExperts {
			continue
		}
		n := 0
		for _, p := range []string{"gate_proj", "up_proj", "down_proj"} {
			sh, ok := shapes[m.Prefix+l.FFN.Path+".switch_mlp."+p+".weight"]
			if p == "gate_proj" && !ok {
				continue // ungated experts
			}
			if len(sh) != 3 || n != 0 && sh[0] != n {
				return fmt.Errorf("%s.switch_mlp.%s: shape %v, stacked experts are [experts, out, in]", m.Prefix+l.FFN.Path, p, sh)
			}
			n = sh[0]
		}
		if r := shapes[m.Prefix+l.FFN.Path+".gate.weight"]; len(r) != 2 || r[0] != n {
			return fmt.Errorf("%s.gate: shape %v for %d experts", m.Prefix+l.FFN.Path, r, n)
		}
		if m.Experts != 0 && m.Experts != n {
			return fmt.Errorf("%s: %d experts, another layer has %d", m.Prefix+l.FFN.Path, n, m.Experts)
		}
		m.Experts = n
	}
	if m.Experts == 0 {
		return nil
	}
	for _, k := range []string{"num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"} {
		if v := cfg.Int(k); v != 0 && v != m.Experts {
			return fmt.Errorf("%s %d, the tensors stack %d experts", k, v, m.Experts)
		}
	}
	m.ExpertsPerToken = cfg.Int("num_experts_per_tok")
	for _, key := range []string{"moe_k", "top_k_experts"} { // ERNIE 4.5's spelling, Gemma 4's
		if k := cfg.Int(key); k != 0 {
			if m.ExpertsPerToken != 0 && m.ExpertsPerToken != k {
				return fmt.Errorf("%s %d, num_experts_per_tok %d", key, k, m.ExpertsPerToken)
			}
			m.ExpertsPerToken = k
		}
	}
	if m.ExpertsPerToken <= 0 || m.ExpertsPerToken > m.Experts {
		return fmt.Errorf("num_experts_per_tok %d for %d experts", m.ExpertsPerToken, m.Experts)
	}
	m.NormTopk = true
	norm, err := agreed(cfg, "norm_topk_prob", "route_norm") // AFMoE's spelling
	if err != nil {
		return err
	}
	if v, ok := norm.(bool); ok {
		m.NormTopk = v
	}
	// Scores: sigmoids where a selection bias picks the experts (it is
	// learned against them), else a softmax; scoring_func or moe_gate_act
	// says so when the config has it, and ERNIE 4.5's selection bias
	// (moe_use_aux_free) picks over a softmax, mlx-lm's moe_gate_act's
	// default.
	biased := false
	for _, l := range m.Layers {
		if l.FFN.Kind == RoutedExperts {
			_, b := shapes[m.Prefix+l.FFN.Path+".gate.e_score_correction_bias"]
			biased = biased || b
		}
	}
	// AFMoE's spelling, Ling's, ERNIE 4.5's.
	fv, err := agreed(cfg, "scoring_func", "score_func", "score_function", "moe_gate_act")
	if err != nil {
		return err
	}
	f, _ := fv.(string)
	if _, ernie := cfg["moe_use_aux_free"]; ernie && f == "" {
		f = "softmax"
	}
	switch f {
	case "":
		m.ExpertSigmoid = biased
	case "sigmoid", "softmax":
		m.ExpertSigmoid = f == "sigmoid"
	case "sqrtsoftplus":
		m.ExpertSqrtSoftplus = true
	default:
		return fmt.Errorf("scoring_func %q: a block the library does not have", f)
	}
	ub, err := agreed(cfg, "use_expert_bias", "moe_router_enable_expert_bias") // Ling's spelling
	if err != nil {
		return err
	}
	if u, ok := ub.(bool); ok && u != biased {
		return fmt.Errorf("use_expert_bias %v, the checkpoint's selection bias %v", u, biased)
	}
	sc, err := agreed(cfg, "routed_scaling_factor", "route_scale") // AFMoE's spelling
	if err != nil {
		return err
	}
	if s, ok := sc.(float64); ok && s != 1 {
		m.ExpertScale = s
	}
	if v := cfg.Int("experts_per_token"); v != 0 && v != m.ExpertsPerToken { // gpt-oss's other spelling
		return fmt.Errorf("experts_per_token %d, num_experts_per_tok %d", v, m.ExpertsPerToken)
	}
	if l, ok := cfg["swiglu_limit"].(float64); ok && l > 0 {
		m.SwiGLULimit = l
	}
	return expertGroups(cfg, m)
}

// expertGroups reads group-limited routing (n_group, topk_group; Ling's
// num_expert_groups, num_limited_groups) as transformers' DeepSeek V3
// routes (topk_method noaux_tc, or none given, over sigmoid scores):
// greedy routing ignores the groups, and a softmax's groups (DeepSeek
// V2's group_limited_greedy, each group scored by its highest) are not
// read.
func expertGroups(cfg Config, m *Model) error {
	gv, err := agreed(cfg, "n_group", "num_expert_groups")
	if err != nil {
		return err
	}
	tv, err := agreed(cfg, "topk_group", "num_limited_groups")
	if err != nil {
		return err
	}
	g, _ := gv.(float64)
	t, _ := tv.(float64)
	if g <= 1 || cfg["topk_method"] == "greedy" {
		return nil
	}
	if !m.ExpertSigmoid {
		return fmt.Errorf("n_group %v over a softmax's scores: a block the library does not have", g)
	}
	if t < 1 || t > g || m.Experts%int(g) != 0 || m.Experts/int(g) < 2 || m.ExpertsPerToken > int(t)*m.Experts/int(g) {
		return fmt.Errorf("n_group %v, topk_group %v for %d experts, %d a token", g, t, m.Experts, m.ExpertsPerToken)
	}
	if t < g {
		m.ExpertGroups, m.ExpertTopGroups = int(g), int(t)
	}
	return nil
}

// agreed is the value the config gives a setting under any of its
// spellings, nil for none; two spellings that differ are an error.
func agreed(cfg Config, keys ...string) (any, error) {
	var v any
	var by string
	for _, k := range keys {
		x, ok := cfg[k]
		if !ok || x == nil {
			continue
		}
		if v != nil && v != x {
			return nil, fmt.Errorf("%s %v, %s %v", by, v, k, x)
		}
		v, by = x, k
	}
	return v, nil
}

// yarn is YaRN's RoPE as transformers computes it: each pair's frequency
// between the original (extrapolated) and divided by factor
// (interpolated), by a ramp over the pairs between the corrections for
// beta_fast and beta_slow rotations in the original window; given as the
// divisor of each pair's frequency, and the attention factor that
// multiplies the rotated q and k.
func yarn(cfg Config, rs map[string]any, headDim int) ([]float64, float64, error) {
	num := func(k string, def float64) float64 {
		if v, ok := rs[k].(float64); ok {
			return v
		}
		return def
	}
	base, _ := cfg["rope_theta"].(float64)
	if base == 0 {
		base = 10000
	}
	dim := float64(headDim)
	if p, ok := cfg["partial_rotary_factor"].(float64); ok && p > 0 {
		dim = math.Round(dim * p)
	}
	factor := num("factor", 0)
	if factor <= 0 {
		return nil, 0, fmt.Errorf("yarn RoPE without a factor")
	}
	orig := float64(cfg.Int("max_position_embeddings"))
	if o, ok := rs["original_max_position_embeddings"].(float64); ok && o > 0 {
		// DeepSeek V3's and others': the two windows' ratio is the factor.
		orig = o
		if m := float64(cfg.Int("max_position_embeddings")); m > 0 {
			factor = m / o
		}
	}
	if i := float64(cfg.Int("initial_context_length")); i > 0 && i != orig { // gpt-oss's
		return nil, 0, fmt.Errorf("initial_context_length %v, yarn's original window %v", i, orig)
	}
	// llama_4_scaling_beta: Llama 4's query scale, 1 + beta*log(1 +
	// floor(position/orig)), is 1 inside the original window, the window
	// the engine serves such a model (ContextLength).
	mscale := func(s, m float64) float64 {
		if s <= 1 {
			return 1
		}
		return 0.1*m*math.Log(s) + 1
	}
	att, ok := rs["attention_factor"].(float64)
	if !ok {
		if m, ma := num("mscale", 0), num("mscale_all_dim", 0); m != 0 && ma != 0 {
			att = mscale(factor, m) / mscale(factor, ma)
		} else {
			att = mscale(factor, 1)
		}
	}
	corr := func(rot float64) float64 {
		return dim * math.Log(orig/(rot*2*math.Pi)) / (2 * math.Log(base))
	}
	low, high := corr(num("beta_fast", 32)), corr(num("beta_slow", 1))
	if t, ok := rs["truncate"].(bool); !ok || t {
		low, high = math.Floor(low), math.Ceil(high)
	}
	low, high = math.Max(low, 0), math.Min(high, dim-1)
	if low == high {
		high += 0.001
	}
	fs := make([]float64, int(dim)/2)
	for i := range fs {
		ramp := math.Min(math.Max((float64(i)-low)/(high-low), 0), 1)
		extra := 1 - ramp // the share of the original frequency
		fs[i] = 1 / ((1-extra)/factor + extra)
	}
	return fs, att, nil
}

// mla reads a latent attention's widths (MLAttention) from the config and
// checks its layers' tensors: queries through a rank or q_proj, keys and
// values through embed_q and unembed_out or kv_b_proj, in every layer the
// same; the rotated part of a head its own RoPE fraction.
func (m *Model) mla(cfg Config, shapes map[string][]int) error {
	has := func(n string) bool { _, ok := shapes[m.Prefix+n]; return ok }
	for _, l := range m.Layers {
		if l.Mixer.Kind != MLAttention {
			continue
		}
		p := l.Mixer.Path + "."
		d := MLADims{QRank: cfg.Int("q_lora_rank"), KVRank: cfg.Int("kv_lora_rank"),
			Nope: cfg.Int("qk_nope_head_dim"), Rope: cfg.Int("qk_rope_head_dim"), V: cfg.Int("v_head_dim")}
		if d.KVRank <= 0 || d.Nope <= 0 || d.Rope <= 0 || d.V <= 0 {
			return fmt.Errorf("%s: a latent attention with no kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim or v_head_dim in the config", m.Prefix+l.Mixer.Path)
		}
		if d.V > d.Nope+d.Rope {
			return fmt.Errorf("%s: values %d wide, keys %d: the cache holds a head's value in its key's width", m.Prefix+l.Mixer.Path, d.V, d.Nope+d.Rope)
		}
		ranked := has(p+"q_a_proj.weight") && has(p+"q_a_layernorm.weight") && has(p+"q_b_proj.weight")
		if ranked == has(p+"q_proj.weight") || ranked != (d.QRank > 0) {
			return fmt.Errorf("%s: q_lora_rank %d, and queries through q_a_proj %v, q_proj %v", m.Prefix+l.Mixer.Path, d.QRank, ranked, has(p+"q_proj.weight"))
		}
		split := has(p+"embed_q.weight") && has(p+"unembed_out.weight")
		if split == has(p+"kv_b_proj.weight") {
			return fmt.Errorf("%s: keys and values through embed_q and unembed_out, or kv_b_proj: not both, not neither", m.Prefix+l.Mixer.Path)
		}
		if m.MLA != nil && *m.MLA != d {
			return fmt.Errorf("%s: a latent attention of other widths than another layer's", m.Prefix+l.Mixer.Path)
		}
		m.MLA = &d
	}
	if m.MLA == nil {
		return nil
	}
	if f, ok := cfg["partial_rotary_factor"].(float64); ok && f != 1 {
		return fmt.Errorf("partial_rotary_factor %v beside a latent attention's qk_rope_head_dim", f)
	}
	if m.Dims.KVHeads != cfg.Int("num_attention_heads") {
		return fmt.Errorf("a latent attention of %d key heads for %d query heads", m.Dims.KVHeads, cfg.Int("num_attention_heads"))
	}
	m.RotaryFraction = float64(m.MLA.Rope) / float64(m.MLA.Nope+m.MLA.Rope)
	return nil
}
