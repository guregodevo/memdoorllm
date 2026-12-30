// Package deepseek41 reads DeepSeek V4.1 Flash from a GGUF: llama.cpp's
// "deepseek41" architecture. docs/deepseek-v41-flash.md describes the
// model's forward pass; this package has its sizes, its tensors and, in
// plain Go on the host, the part of the pass Host says it runs.
package deepseek41

import (
	"fmt"
	"sort"
)

// Arch is the GGUF's general.architecture, and its keys' prefix.
const Arch = "deepseek41"

// Config is the model's sizes, from a GGUF's metadata.
type Config struct {
	Layers, Hidden, Vocab int
	Context               int
	NormEps               float64

	// Streams are the parallel copies of the hidden state the layers'
	// hyper-connections read and write; a mix is Sinkhorn passes of
	// row and column normalizing, HCEps added before them.
	Streams, Sinkhorn int
	HCEps             float64

	// Attention: Heads queries of HeadDim, the last Rope of each rotated;
	// one key a token, which is its value; queries through QRank; the
	// output in OutGroups groups of heads, each through OutRank.
	Heads, HeadDim, Rope       int
	QRank, OutGroups, OutRank  int
	Window                     int
	RopeBase, CompressRopeBase float64
	YarnFactor                 float64
	YarnContext                int
	YarnBetaFast, YarnBetaSlow float64

	// Ratio is each layer's compression: 0 for the window alone, else the
	// tokens a compressed row is made of. KVSource are the layers that make
	// compressed rows, IndexSource those that pick the rows a query reads;
	// a layer reads the nearest of each at or before it.
	Ratio                 []int
	KVSource, IndexSource []int
	// The indexer: IndexHeads queries of IndexDim, TopK rows a query.
	IndexHeads, IndexDim, TopK int
	// CandSource picks CandBlocks blocks of CandBlock rows; the index
	// layers after it score inside them. -1 for none.
	CandSource, CandBlocks, CandBlock int

	// Experts a layer, ExpertsUsed a token, ExpertFF wide, one shared.
	Experts, ExpertsUsed, ExpertFF int
	ExpertScale                    float64
	ExpertNorm                     bool
	ClampExpert, ClampShared       []float64

	// The lookup (engram): at each of LookupLayers, the last NGram tokens
	// hashed to PerNGram rows for each n-gram of 2..NGram tokens, a row
	// LookupDim wide. A layer's head h reads rows Offsets[h] to
	// Offsets[h]+Primes[h] of the table; Multipliers are NGram a layer.
	// TokenMap folds a token to the id the hash reads, Pad the id before a
	// conversation's first token.
	LookupLayers                []int
	NGram, PerNGram, LookupDim  int
	Primes, Offsets, Multiplier []uint64
	TokenMap                    []int32
	Pad                         int32
}

// LookupHeads is the rows a lookup layer reads a token.
func (c Config) LookupHeads() int { return (c.NGram - 1) * c.PerNGram }

// TableRows is the lookup table's rows.
func (c Config) TableRows() int {
	n := uint64(0)
	for i, p := range c.Primes {
		n = max(n, c.Offsets[i]+p)
	}
	return int(n)
}

// ReadConfig reads the sizes from a GGUF's metadata and checks they agree.
func ReadConfig(meta map[string]any) (Config, error) {
	if a, _ := meta["general.architecture"].(string); a != Arch {
		return Config{}, fmt.Errorf("deepseek41: general.architecture %q, not %q", a, Arch)
	}
	r := &reader{meta: meta}
	c := Config{
		Layers:  r.int("block_count"),
		Hidden:  r.int("embedding_length"),
		Context: r.int("context_length"),
		NormEps: r.float("attention.layer_norm_rms_epsilon"),

		Streams:  r.int("hyper_connection.count"),
		Sinkhorn: r.int("hyper_connection.sinkhorn_iterations"),
		HCEps:    r.float("hyper_connection.epsilon"),

		Heads:            r.int("attention.head_count"),
		HeadDim:          r.int("attention.key_length"),
		Rope:             r.int("rope.dimension_count"),
		QRank:            r.int("attention.q_lora_rank"),
		OutGroups:        r.int("attention.output_group_count"),
		OutRank:          r.int("attention.output_lora_rank"),
		Window:           r.int("attention.sliding_window"),
		RopeBase:         r.float("rope.freq_base"),
		CompressRopeBase: r.float("attention.compress_rope_freq_base"),
		YarnFactor:       r.float("rope.scaling.factor"),
		YarnContext:      r.int("rope.scaling.original_context_length"),
		YarnBetaFast:     r.float("rope.scaling.yarn_beta_fast"),
		YarnBetaSlow:     r.float("rope.scaling.yarn_beta_slow"),

		Ratio:       r.ints("attention.compress_ratios"),
		KVSource:    r.ints("attention.kv_source_layers"),
		IndexSource: r.ints("attention.indexer.source_layers"),
		IndexHeads:  r.int("attention.indexer.head_count"),
		IndexDim:    r.int("attention.indexer.key_length"),
		TopK:        r.int("attention.indexer.top_k"),
		CandSource:  -1,

		Experts:     r.int("expert_count"),
		ExpertsUsed: r.int("expert_used_count"),
		ExpertFF:    r.int("expert_feed_forward_length"),
		ExpertScale: r.float("expert_weights_scale"),
		ExpertNorm:  r.bool("expert_weights_norm"),
		ClampExpert: r.floats("swiglu_clamp_exp"),
		ClampShared: r.floats("swiglu_clamp_shexp"),
	}
	// A model with no lookup has none of its keys.
	if _, ok := meta[Arch+".ple.layers"]; ok {
		c.LookupLayers = r.ints("ple.layers")
		c.NGram = r.int("ple.ngram_size")
		c.PerNGram = r.int("ple.heads_per_ngram")
		c.LookupDim = r.int("embedding_length_per_layer_input")
		c.Primes = r.uints("ple.head_vocab_sizes")
		c.Offsets = r.uints("ple.head_offsets")
		c.Multiplier = r.uints("ple.layer_multipliers")
		c.Pad = int32(r.int("engram.pad_token_id"))
		for _, t := range r.ints("engram.token_map") {
			c.TokenMap = append(c.TokenMap, int32(t))
		}
	}
	// The real build has no vocab_size: its tokenizer's list is the
	// vocabulary.
	if toks, ok := meta["tokenizer.ggml.tokens"].([]any); ok {
		c.Vocab = len(toks)
	} else {
		c.Vocab = r.int("vocab_size")
	}
	if _, ok := meta[Arch+".attention.indexer.candidate_source_layer"]; ok {
		if c.CandSource = r.int("attention.indexer.candidate_source_layer"); c.CandSource >= 0 {
			c.CandBlocks = r.int("attention.indexer.candidate_top_k_blocks")
			c.CandBlock = r.int("attention.indexer.candidate_block_size")
		}
	}
	if r.err != nil {
		return Config{}, r.err
	}
	// What this package reads the model as; a file that says otherwise is
	// another model.
	for key, want := range map[string]int{
		"attention.head_count_kv": 1, "expert_gating_func": gatingSqrtSoftplus,
		"expert_shared_count": 1, "hash_layer_count": 0,
		"attention.value_length": c.HeadDim, "embedding_length_out": c.Hidden * c.Streams,
	} {
		if got := r.int(key); r.err != nil || got != want {
			return Config{}, fmt.Errorf("deepseek41: %s is %d, this package reads %d (%v)", key, got, want, r.err)
		}
	}
	if s, _ := meta[Arch+".rope.scaling.type"].(string); s != "yarn" {
		return Config{}, fmt.Errorf("deepseek41: rope.scaling.type %q, this package reads yarn", s)
	}
	return c, c.check()
}

// gatingSqrtSoftplus is llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS.
const gatingSqrtSoftplus = 4

func (c Config) check() error {
	bad := func(format string, a ...any) error { return fmt.Errorf("deepseek41: "+format, a...) }
	L := c.Layers
	switch {
	case L <= 0 || c.Hidden <= 0 || c.Streams < 2 || c.Heads <= 0 || c.HeadDim <= 0:
		return bad("%d layers, hidden %d, %d streams, %d heads of %d", L, c.Hidden, c.Streams, c.Heads, c.HeadDim)
	case c.Rope <= 0 || c.Rope > c.HeadDim || c.Rope%2 != 0:
		return bad("%d rotated values of a head of %d", c.Rope, c.HeadDim)
	case c.OutGroups <= 0 || c.Heads%c.OutGroups != 0:
		return bad("%d heads in %d output groups", c.Heads, c.OutGroups)
	case len(c.Ratio) < L || len(c.ClampExpert) < L || len(c.ClampShared) < L:
		return bad("%d compress ratios and %d, %d clamps for %d layers", len(c.Ratio), len(c.ClampExpert), len(c.ClampShared), L)
	case c.ExpertsUsed <= 0 || c.ExpertsUsed > c.Experts:
		return bad("%d of %d experts a token", c.ExpertsUsed, c.Experts)
	case c.IndexDim < c.Rope:
		return bad("an index key of %d, %d rotated", c.IndexDim, c.Rope)
	}
	for i, ratio := range c.Ratio[:L] {
		if ratio < 0 || ratio > 2 {
			return bad("layer %d's compress ratio %d: 0, 1 or 2", i, ratio)
		}
		if ratio == 0 {
			continue
		}
		kv, idx := c.KVSourceOf(i), c.IndexSourceOf(i)
		switch {
		case kv < 0 || idx < 0:
			return bad("layer %d reads compressed rows and none is made or picked at or before it", i)
		case c.Ratio[kv] != ratio || c.Ratio[idx] != ratio:
			return bad("layer %d of ratio %d reads layer %d's rows (ratio %d) picked by layer %d (ratio %d)", i, ratio, kv, c.Ratio[kv], idx, c.Ratio[idx])
		case idx < kv:
			return bad("layer %d reads layer %d's rows with layer %d's choice, made before them", i, kv, idx)
		}
	}
	for _, s := range [][]int{c.KVSource, c.IndexSource, c.LookupLayers} {
		if !sort.IntsAreSorted(s) {
			return bad("layers %v not in order", s)
		}
		for _, l := range s {
			if l < 0 || l >= L {
				return bad("layer %d of %d", l, L)
			}
		}
	}
	for _, l := range append(append([]int(nil), c.KVSource...), c.IndexSource...) {
		if c.Ratio[l] == 0 {
			return bad("layer %d makes or picks compressed rows and its ratio is 0", l)
		}
	}
	if cs := c.CandSource; cs >= 0 {
		if cs >= L || c.IndexSourceOf(cs) != cs || c.CandBlocks <= 0 || c.CandBlock <= 0 {
			return bad("candidate blocks from layer %d: %d of %d rows", cs, c.CandBlocks, c.CandBlock)
		}
	}
	heads := c.LookupHeads() * len(c.LookupLayers)
	switch {
	case len(c.LookupLayers) == 0:
	case c.NGram < 2 || c.PerNGram <= 0 || c.LookupDim <= 0:
		return bad("a lookup of %d-grams, %d heads each, %d wide", c.NGram, c.PerNGram, c.LookupDim)
	case len(c.Primes) != heads || len(c.Offsets) != heads || len(c.Multiplier) != c.NGram*len(c.LookupLayers):
		return bad("%d lookup heads: %d sizes, %d offsets; %d multipliers for %d layers of %d-grams", heads, len(c.Primes), len(c.Offsets), len(c.Multiplier), len(c.LookupLayers), c.NGram)
	}
	for _, p := range c.Primes {
		if p == 0 {
			return bad("a lookup head of no rows")
		}
	}
	return nil
}

// KVSourceOf is the layer whose compressed rows layer i reads, -1 for none.
func (c Config) KVSourceOf(i int) int { return lastAtOrBefore(c.KVSource, i) }

// IndexSourceOf is the layer whose choice of rows layer i reads, -1 for none.
func (c Config) IndexSourceOf(i int) int { return lastAtOrBefore(c.IndexSource, i) }

func lastAtOrBefore(layers []int, i int) int {
	at := -1
	for _, l := range layers {
		if l <= i {
			at = l
		}
	}
	return at
}

func has(layers []int, i int) bool {
	for _, l := range layers {
		if l == i {
			return true
		}
	}
	return false
}

// reader reads the architecture's keys, keeping the first error.
type reader struct {
	meta map[string]any
	err  error
}

func (r *reader) get(key string) any {
	v, ok := r.meta[Arch+"."+key]
	if !ok && r.err == nil {
		r.err = fmt.Errorf("deepseek41: no %s.%s in the metadata", Arch, key)
	}
	return v
}

func (r *reader) wrong(key string, v any) {
	if r.err == nil {
		r.err = fmt.Errorf("deepseek41: %s.%s is a %T", Arch, key, v)
	}
}

func number(v any) (float64, bool) {
	switch x := v.(type) {
	case uint8:
		return float64(x), true
	case int8:
		return float64(x), true
	case uint16:
		return float64(x), true
	case int16:
		return float64(x), true
	case uint32:
		return float64(x), true
	case int32:
		return float64(x), true
	case uint64:
		return float64(x), true
	case int64:
		return float64(x), true
	case float32:
		return float64(x), true
	case float64:
		return x, true
	}
	return 0, false
}

func (r *reader) float(key string) float64 {
	v := r.get(key)
	f, ok := number(v)
	if !ok && v != nil {
		r.wrong(key, v)
	}
	return f
}

func (r *reader) int(key string) int { return int(r.float(key)) }

func (r *reader) bool(key string) bool {
	v := r.get(key)
	b, ok := v.(bool)
	if !ok && v != nil {
		r.wrong(key, v)
	}
	return b
}

func (r *reader) list(key string) []any {
	v := r.get(key)
	l, ok := v.([]any)
	if !ok && v != nil {
		r.wrong(key, v)
	}
	return l
}

func (r *reader) floats(key string) []float64 {
	var out []float64
	for _, v := range r.list(key) {
		f, ok := number(v)
		if !ok {
			r.wrong(key, v)
		}
		out = append(out, f)
	}
	return out
}

func (r *reader) ints(key string) []int {
	var out []int
	for _, f := range r.floats(key) {
		out = append(out, int(f))
	}
	return out
}

// uints reads 64-bit values whole: the multipliers pass a float64's 53 bits.
func (r *reader) uints(key string) []uint64 {
	var out []uint64
	for _, v := range r.list(key) {
		switch x := v.(type) {
		case uint64:
			out = append(out, x)
		case int64:
			out = append(out, uint64(x))
		case uint32:
			out = append(out, uint64(x))
		case int32:
			out = append(out, uint64(x))
		default:
			r.wrong(key, v)
		}
	}
	return out
}
