package blocks

import (
	"fmt"
)

// DeepSeek V4.1 Flash's blocks, described from its config's keys and its
// tensors (docs/deepseek-v41-flash.md has the arithmetic). The names are the
// publisher's, under the layout the rest of the library reads:
// layers.N.self_attn, .mlp, .attn_hyper_connection, .mlp_hyper_connection,
// .engram.
const (
	// RankAttention: softmax attention whose queries come through a rank
	// (wq_a, q_norm, wq_b), with one key a token shared by the heads that
	// is its value too (wkv, kv_norm), the last Rank.Rope values of a head
	// rotated; each head's softmax has a learned sink (attn_sink); the
	// output's rotation is undone by the query's position, and the heads
	// go in Rank.OutGroups groups, each through its own rank (wo_a), then
	// one projection (wo_b). It reads its window (Layer.Window) and, where
	// Layer.Ratio is not 0, the compressed rows a RowIndexer picks.
	RankAttention Kind = "rank_attention"
	// Compressor makes a RankAttention layer's compressed rows
	// (self_attn.compressor): the layer's input through wkv, Ratio tokens'
	// added by the softmax of wgate's scores when Ratio is 2, normed
	// (norm), rotated by the position of its first token. A conversation
	// keeps the rows, and a token whose row is not complete.
	Compressor Kind = "compressor"
	// RowIndexer picks the compressed rows a query reads
	// (self_attn.indexer): Rows.IndexHeads queries from the attention's
	// ranked query (wq_b), each row's score the sum over them of
	// relu(query · the row's index key) times a weight a head
	// (weights_proj), the Rows.TopK highest. A layer that makes rows also
	// makes each one's index key (wk, k_norm).
	RowIndexer Kind = "row_indexer"
	// SinkhornHyperConnection reads a model's parallel streams
	// (Model.HC) as one for a block and writes the block's output back
	// (DeepSeek V4's): from the streams laid end to end, normed, fn gives
	// (2+HC)·HC numbers, scaled and shifted (scale, base): HC weights that
	// read, HC that write the output, and an HC × HC mix of the streams
	// brought to sums of 1 by Model.HCSinkhorn passes. The weights a block
	// reads through are the ones the block before computed.
	SinkhornHyperConnection Kind = "sinkhorn_hyper_connection"
	// Engram adds a lookup of the last tokens to the streams before its
	// layer (Model.Engram): the n-grams' hashed rows of Model.EngramTable,
	// read on the host, through wkv to a key a stream and one value; each
	// stream adds the value times the sigmoid of its normed match with its
	// key (gate).
	Engram Kind = "engram"
)

func init() {
	tensors[RankAttention] = []string{"wq_a.weight", "q_norm.weight", "wq_b.weight", "wkv.weight", "kv_norm.weight", "wo_a.weight", "wo_b.weight", "attn_sink"}
	tensors[Compressor] = []string{"wkv.weight", "norm.weight"}
	optional[Compressor] = []string{"wgate.weight"}
	tensors[RowIndexer] = []string{"wq_b.weight", "weights_proj.weight"}
	optional[RowIndexer] = []string{"wk.weight", "k_norm.weight"}
	tensors[SinkhornHyperConnection] = []string{"fn", "base", "scale"}
	tensors[Engram] = []string{"wkv.weight", "gate"}
	for _, k := range []string{
		"hc_mult", "hc_sinkhorn_iters", "hc_eps", "o_groups", "o_lora_rank",
		"compress_ratios", "compress_rope_theta", "compress_rope_scaling", "kv_source_layer_ids", "index_source_layer_ids",
		"index_n_heads", "index_head_dim", "index_topk",
		"candidate_source_layer_id", "candidate_topk_blocks", "candidate_block_size",
		"engram_layer_ids", "engram_max_ngram_size", "engram_n_heads", "engram_head_dim", "engram_pad_token_id",
		"engram_head_vocab_sizes", "engram_head_offsets", "engram_multipliers", "engram_token_map",
		"swiglu_limit_shared",
	} {
		configKeys[k] = nil
	}
	// Layers routed by a token's hash (DeepSeek V4's): none is read.
	configKeys["num_hash_layers"] = func(v any) bool { return v == nil || v == 0.0 }
}

// RankDims are a RankAttention's sizes: the query's rank, the output's
// groups and each one's rank, and the values of a head RoPE rotates (its
// last).
type RankDims struct {
	QRank, OutGroups, OutRank, Rope int
}

// RowDims are the compressed rows' sizes: TopK rows a query reads, picked by
// IndexHeads queries of IndexDim. Layer CandFrom picks CandBlocks blocks of
// CandBlock rows and the layers picking after it score inside them; -1 for
// none. A layer with rows rotates by RopeBase, its frequencies stretched as
// YaRN does (Factor over a context of Context tokens, BetaFast, BetaSlow);
// a layer without, by the model's base and no stretch.
type RowDims struct {
	TopK, IndexHeads, IndexDim      int
	CandFrom, CandBlocks, CandBlock int
	RopeBase                        float64
	YarnFactor                      float64
	YarnContext                     int
	YarnBetaFast, YarnBetaSlow      float64
}

// SlotWidths are the widths of the two caches a layer that makes compressed
// rows keeps, a slot a token (0, 0 for any other layer): its rows, a head
// wide, and their index keys. With two tokens a row the first token's slot
// holds its values and the scores that weigh them until the second comes,
// so the index keys' slot is a head wide too.
func (m Model) SlotWidths(i int) (rows, keys int) {
	l := m.Layers[i]
	if m.Rows == nil || l.Ratio == 0 || l.RowsFrom != i {
		return 0, 0
	}
	if l.Ratio > 1 {
		return m.Dims.HeadDim, m.Dims.HeadDim
	}
	return m.Dims.HeadDim, m.Rows.IndexDim
}

// EngramDims are the lookup's sizes: n-grams of 2..N tokens, PerN heads
// each, a row Width wide. A lookup layer's head reads rows Offsets to
// Offsets+Sizes of the table; its hash multiplies by Multipliers, N a
// layer. TokenMap folds a token to the id the hash reads, Pad the id before
// a conversation's first token.
type EngramDims struct {
	N, PerN, Width             int
	Sizes, Offsets, Multiplier []uint64
	TokenMap                   []int32
	Pad                        int32
}

// rank reads DeepSeek V4.1's blocks, by the config's keys and the tensors,
// for any model that has them. base is the stack's root ("model.").
func (m *Model) rank(cfg Config, shapes map[string][]int, base string) error {
	n := 0
	for _, l := range m.Layers {
		if l.Mixer.Kind == RankAttention {
			n++
		}
	}
	L := len(m.Layers)
	if n == 0 {
		for i, l := range m.Layers {
			if l.MixerHC.Kind == SinkhornHyperConnection || l.Engram.Kind != "" {
				return fmt.Errorf("layer %d: a Sinkhorn hyper-connection or an engram around a %s: they are read around a rank attention", i, l.Mixer.Kind)
			}
		}
		return nil
	}
	if n != L {
		return fmt.Errorf("rank attention in %d of %d layers: every layer or none", n, L)
	}
	shape := func(path string) []int { return shapes[m.Prefix+path] }
	is := func(path string, want ...int) error {
		got := shape(path)
		if len(got) != len(want) {
			return fmt.Errorf("%s: shape %v, the config's sizes give %v", m.Prefix+path, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				return fmt.Errorf("%s: shape %v, the config's sizes give %v", m.Prefix+path, got, want)
			}
		}
		return nil
	}
	first := func(errs ...error) error {
		for _, e := range errs {
			if e != nil {
				return e
			}
		}
		return nil
	}
	ints := func(key string) ([]int, error) {
		v, ok := cfg[key].([]any)
		if !ok && cfg[key] != nil {
			return nil, fmt.Errorf("%s is %v: a list of numbers", key, cfg[key])
		}
		out := make([]int, len(v))
		for i, x := range v {
			f, ok := x.(float64)
			if !ok || f != float64(int(f)) {
				return nil, fmt.Errorf("%s[%d] is %v: a whole number", key, i, x)
			}
			out[i] = int(f)
		}
		return out, nil
	}
	uints := func(key string) ([]uint64, error) {
		v, err := ints(key)
		out := make([]uint64, len(v))
		for i, x := range v {
			if x < 0 {
				return nil, fmt.Errorf("%s[%d] is %d", key, i, x)
			}
			out[i] = uint64(x)
		}
		return out, err
	}

	D, heads, H := cfg.Int("hidden_size"), cfg.Int("num_attention_heads"), m.Dims.HeadDim
	S := cfg.Int("hc_mult")
	r := RankDims{QRank: cfg.Int("q_lora_rank"), OutGroups: cfg.Int("o_groups"), OutRank: cfg.Int("o_lora_rank"), Rope: cfg.Int("qk_rope_head_dim")}
	switch {
	case D <= 0 || heads <= 0 || H <= 0:
		return fmt.Errorf("rank attention with hidden_size %d, %d heads of %d", D, heads, H)
	case m.Dims.KVHeads != 1:
		return fmt.Errorf("rank attention with num_key_value_heads %d: one key a token, shared by the heads", m.Dims.KVHeads)
	case r.QRank <= 0 || r.OutRank <= 0 || r.OutGroups <= 0 || heads%r.OutGroups != 0:
		return fmt.Errorf("rank attention with q_lora_rank %d, o_lora_rank %d, %d heads in o_groups %d", r.QRank, r.OutRank, heads, r.OutGroups)
	case r.Rope <= 0 || r.Rope > H || r.Rope%2 != 0:
		return fmt.Errorf("qk_rope_head_dim %d of a head of %d: pairs within the head", r.Rope, H)
	case S < 2 || cfg.Int("hc_sinkhorn_iters") <= 0:
		return fmt.Errorf("hc_mult %d, hc_sinkhorn_iters %d: two streams or more, a pass or more", S, cfg.Int("hc_sinkhorn_iters"))
	case m.Norm.Kind == "" || m.HCMixer.Kind != "":
		return fmt.Errorf("rank attention's streams end in a norm (%snorm), with no mixer after the layers", base)
	case m.MLA != nil || m.HC != 0:
		return fmt.Errorf("rank attention beside a latent attention or Qwen4's streams")
	}
	m.Rank, m.HC, m.HCSinkhorn, m.Dims.HCWidth = &r, S, cfg.Int("hc_sinkhorn_iters"), S*D
	m.HCEps, _ = cfg["hc_eps"].(float64)
	m.RotaryFraction = float64(r.Rope) / float64(H)

	// The rows: which layers have them, make them and pick them.
	ratios, err := ints("compress_ratios")
	if err != nil {
		return err
	}
	kvSrc, err := ints("kv_source_layer_ids")
	if err != nil {
		return err
	}
	idxSrc, err := ints("index_source_layer_ids")
	if err != nil {
		return err
	}
	if len(ratios) < L {
		return fmt.Errorf("compress_ratios has %d entries for %d layers", len(ratios), L)
	}
	in := func(list []int, i int) bool {
		for _, v := range list {
			if v == i {
				return true
			}
		}
		return false
	}
	for _, v := range append(append([]int(nil), kvSrc...), idxSrc...) {
		if v < 0 || v >= L {
			return fmt.Errorf("kv_source_layer_ids %v, index_source_layer_ids %v: layer %d of %d", kvSrc, idxSrc, v, L)
		}
	}
	rows := RowDims{TopK: cfg.Int("index_topk"), IndexHeads: cfg.Int("index_n_heads"), IndexDim: cfg.Int("index_head_dim"), CandFrom: -1}
	lastKV, lastIdx, anyRows := -1, -1, false
	for i := range m.Layers {
		l := &m.Layers[i]
		p := l.Mixer.Path
		l.Ratio, l.RowsFrom, l.PickFrom = ratios[i], -1, -1
		makes, picks := in(kvSrc, i), in(idxSrc, i)
		if makes {
			lastKV = i
		}
		if picks {
			lastIdx = i
		}
		switch {
		case l.Ratio < 0 || l.Ratio > 2:
			return fmt.Errorf("compress_ratios[%d] is %d: 0, 1 or 2", i, l.Ratio)
		case l.Window <= 0:
			return fmt.Errorf("%s: a rank attention with no sliding_window", m.Prefix+p)
		case l.Ratio == 0 && (makes || picks):
			return fmt.Errorf("layer %d makes or picks compressed rows and compress_ratios[%d] is 0", i, i)
		case makes != (l.Compressor.Kind != ""):
			return fmt.Errorf("%s: kv_source_layer_ids %v, a compressor in the layer %v", m.Prefix+p, kvSrc, l.Compressor.Kind != "")
		case picks != (l.Indexer.Kind != ""):
			return fmt.Errorf("%s: index_source_layer_ids %v, an indexer in the layer %v", m.Prefix+p, idxSrc, l.Indexer.Kind != "")
		case l.MixerHC.Kind != SinkhornHyperConnection || l.FFNHC.Kind != SinkhornHyperConnection:
			return fmt.Errorf("layer %d: a rank attention without a Sinkhorn hyper-connection around each block", i)
		case l.FFN.Kind != RoutedExperts:
			return fmt.Errorf("layer %d: a rank attention with a %s after it: routed experts", i, l.FFN.Kind)
		}
		if err := first(
			is(p+".wq_a.weight", r.QRank, D), is(p+".q_norm.weight", r.QRank), is(p+".wq_b.weight", heads*H, r.QRank),
			is(p+".wkv.weight", H, D), is(p+".kv_norm.weight", H), is(p+".attn_sink", heads),
			// each group's heads to its rank, the groups' rows one after another
			is(p+".wo_a.weight", r.OutGroups*r.OutRank, heads*H/r.OutGroups), is(p+".wo_b.weight", D, r.OutGroups*r.OutRank),
		); err != nil {
			return err
		}
		for _, hc := range []string{l.MixerHC.Path, l.FFNHC.Path} {
			if err := first(is(hc+".fn", (2+S)*S, S*D), is(hc+".base", (2+S)*S), is(hc+".scale", 3)); err != nil {
				return err
			}
		}
		if l.Ratio == 0 {
			continue
		}
		anyRows = true
		switch {
		case lastKV < 0 || lastIdx < lastKV:
			return fmt.Errorf("layer %d reads compressed rows, made by layer %d and picked by layer %d: both at or before it, the choice not before the rows", i, lastKV, lastIdx)
		case ratios[lastKV] != l.Ratio || ratios[lastIdx] != l.Ratio:
			return fmt.Errorf("layer %d of ratio %d reads layer %d's rows (ratio %d) picked by layer %d (ratio %d)", i, l.Ratio, lastKV, ratios[lastKV], lastIdx, ratios[lastIdx])
		case rows.TopK <= 0 || rows.IndexHeads <= 0 || rows.IndexDim < r.Rope:
			return fmt.Errorf("compressed rows with index_topk %d, index_n_heads %d, index_head_dim %d", rows.TopK, rows.IndexHeads, rows.IndexDim)
		}
		l.RowsFrom, l.PickFrom = lastKV, lastIdx
		if makes {
			c, x := l.Compressor.Path, l.Indexer.Path
			_, gated := shapes[m.Prefix+c+".wgate.weight"]
			if gated != (l.Ratio > 1) {
				return fmt.Errorf("%s: a gate %v for rows of %d tokens: a gate weighs two", m.Prefix+c, gated, l.Ratio)
			}
			if err := first(is(c+".wkv.weight", H, D), is(c+".norm.weight", H), is(x+".wk.weight", rows.IndexDim, H), is(x+".k_norm.weight", rows.IndexDim)); err != nil {
				return err
			}
			if gated {
				if err := is(c+".wgate.weight", H, D); err != nil {
					return err
				}
			}
		}
		if picks {
			x := l.Indexer.Path
			if _, key := shapes[m.Prefix+x+".wk.weight"]; key != makes {
				return fmt.Errorf("%s: an index key's projection %v in a layer that makes rows %v", m.Prefix+x, key, makes)
			}
			if err := first(is(x+".wq_b.weight", rows.IndexHeads*rows.IndexDim, r.QRank), is(x+".weights_proj.weight", rows.IndexHeads, D)); err != nil {
				return err
			}
		}
	}
	if anyRows {
		rows.RopeBase, _ = cfg["compress_rope_theta"].(float64)
		y, _ := cfg["compress_rope_scaling"].(map[string]any)
		if t, _ := y["type"].(string); t != "yarn" {
			return fmt.Errorf("compress_rope_scaling %v: the rows' layers stretch RoPE as YaRN does", cfg["compress_rope_scaling"])
		}
		rows.YarnFactor, _ = y["factor"].(float64)
		rows.YarnBetaFast, _ = y["beta_fast"].(float64)
		rows.YarnBetaSlow, _ = y["beta_slow"].(float64)
		if f, ok := y["original_max_position_embeddings"].(float64); ok {
			rows.YarnContext = int(f)
		}
		if rows.RopeBase <= 0 || rows.YarnFactor <= 0 || rows.YarnContext <= 0 {
			return fmt.Errorf("compressed rows with compress_rope_theta %v and compress_rope_scaling %v", rows.RopeBase, y)
		}
		if c, ok := cfg["candidate_source_layer_id"].(float64); ok && c >= 0 {
			rows.CandFrom, rows.CandBlocks, rows.CandBlock = int(c), cfg.Int("candidate_topk_blocks"), cfg.Int("candidate_block_size")
			if rows.CandFrom >= L || m.Layers[rows.CandFrom].PickFrom != rows.CandFrom || rows.CandBlocks <= 0 || rows.CandBlock <= 0 {
				return fmt.Errorf("candidate blocks from layer %d, %d of %d rows: a layer that picks rows, blocks and rows above 0", rows.CandFrom, rows.CandBlocks, rows.CandBlock)
			}
			for i := rows.CandFrom + 1; i < L; i++ {
				if m.Layers[i].PickFrom == i && m.Layers[i].Ratio != m.Layers[rows.CandFrom].Ratio {
					return fmt.Errorf("layer %d picks inside layer %d's candidate blocks with another ratio", i, rows.CandFrom)
				}
			}
		}
		m.Rows, m.Dims.IndexerDim = &rows, rows.IndexDim
	}

	// The experts: this model's clamp, one shared expert with no gate.
	m.SwiGLUClamp, m.SwiGLULimit = m.SwiGLULimit, 0
	m.SwiGLUClampShared = m.SwiGLUClamp
	if f, ok := cfg["swiglu_limit_shared"].(float64); ok {
		m.SwiGLUClampShared = f
	}
	if !m.ExpertSqrtSoftplus {
		return fmt.Errorf("rank attention's experts with scoring_func %v: sqrtsoftplus", cfg["scoring_func"])
	}
	if s := cfg.Int("n_shared_experts"); s != 1 {
		return fmt.Errorf("n_shared_experts %d: one", s)
	}
	F := cfg.Int("moe_intermediate_size")
	for _, l := range m.Layers {
		p := l.FFN.Path
		if err := first(
			is(p+".gate.weight", m.Experts, D), is(p+".gate.e_score_correction_bias", m.Experts),
			is(p+".switch_mlp.gate_proj.weight", m.Experts, F, D), is(p+".switch_mlp.up_proj.weight", m.Experts, F, D),
			is(p+".switch_mlp.down_proj.weight", m.Experts, D, F),
			is(p+".shared_experts.gate_proj.weight", F, D), is(p+".shared_experts.up_proj.weight", F, D),
			is(p+".shared_experts.down_proj.weight", D, F),
		); err != nil {
			return err
		}
	}

	// The lookup.
	at, err := ints("engram_layer_ids")
	if err != nil {
		return err
	}
	var have []int
	for i, l := range m.Layers {
		if l.Engram.Kind != "" {
			have = append(have, i)
		}
	}
	if fmt.Sprint(at) != fmt.Sprint(have) && (len(at) > 0 || len(have) > 0) {
		return fmt.Errorf("engram_layer_ids %v, engrams before layers %v", at, have)
	}
	table := base + "engram_table"
	if _, ok := shapes[m.Prefix+table+".weight"]; ok != (len(at) > 0) {
		return fmt.Errorf("%s.weight present %v, engrams before layers %v", m.Prefix+table, ok, at)
	}
	if len(at) == 0 {
		return nil
	}
	e := EngramDims{N: cfg.Int("engram_max_ngram_size"), PerN: cfg.Int("engram_n_heads"), Width: cfg.Int("engram_head_dim"), Pad: int32(cfg.Int("engram_pad_token_id"))}
	if e.N < 2 || e.PerN <= 0 || e.Width <= 0 {
		return fmt.Errorf("engrams of 2 to %d tokens, %d heads each, %d wide", e.N, e.PerN, e.Width)
	}
	if e.Sizes, err = uints("engram_head_vocab_sizes"); err != nil {
		return err
	}
	if e.Offsets, err = uints("engram_head_offsets"); err != nil {
		return err
	}
	if e.Multiplier, err = uints("engram_multipliers"); err != nil {
		return err
	}
	tm, err := ints("engram_token_map")
	if err != nil {
		return err
	}
	for _, t := range tm {
		e.TokenMap = append(e.TokenMap, int32(t))
	}
	headsALayer := (e.N - 1) * e.PerN
	switch {
	case len(e.Sizes) != headsALayer*len(at) || len(e.Offsets) != len(e.Sizes) || len(e.Multiplier) != e.N*len(at):
		return fmt.Errorf("%d engram layers of %d heads: %d sizes, %d offsets, %d multipliers", len(at), headsALayer, len(e.Sizes), len(e.Offsets), len(e.Multiplier))
	case len(e.TokenMap) != cfg.Int("vocab_size") || int(e.Pad) >= len(e.TokenMap):
		return fmt.Errorf("engram_token_map has %d tokens, the vocabulary %d; engram_pad_token_id %d", len(e.TokenMap), cfg.Int("vocab_size"), e.Pad)
	}
	rowsOfTable := uint64(0)
	for i, s := range e.Sizes {
		if s < 2 {
			return fmt.Errorf("engram head %d has %d rows", i, s)
		}
		rowsOfTable = max(rowsOfTable, e.Offsets[i]+s)
	}
	if err := is(table+".weight", int(rowsOfTable), e.Width); err != nil {
		return err
	}
	for _, i := range at {
		p := m.Layers[i].Engram.Path
		if err := first(is(p+".wkv.weight", D*(S+1), headsALayer*e.Width), is(p+".gate", S, D)); err != nil {
			return err
		}
	}
	m.Engram, m.EngramTable = &e, Block{Kind: Embedding, Path: table}
	return nil
}
