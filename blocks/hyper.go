package blocks

import (
	"fmt"
)

// hyper reads what runs around the layers' blocks in Qwen4's stack, by the
// config's keys and the tensors, for any model that has them: the parallel
// streams and their hyper-connections (hc_count, hc_lowrank), the n-gram
// embeddings (ngram_size, heads_per_ngram, ple_*), the attention's
// indexers (indexer_*) and the delta net's output gate (output_gate_type).
// base is the stack's root ("model.").
func (m *Model) hyper(cfg Config, shapes map[string][]int, base string) error {
	shape := func(path string) []int { return shapes[m.Prefix+path] }
	rows := func(path string) int { // a projection's output width
		if sh := shape(path + ".weight"); len(sh) >= 2 {
			return sh[0]
		}
		return 0
	}
	hidden := cfg.Int("hidden_size")

	// The streams.
	hc, low := cfg.Int("hc_count"), cfg.Int("hc_lowrank")
	layersHC := 0
	for _, l := range m.Layers {
		if l.MixerHC.Kind == HyperConnection {
			layersHC++
		}
	}
	mixer := base + "hyper_connection_mixer"
	_, hasMixer := shapes[m.Prefix+mixer+".hc_norm.weight"]
	switch {
	case layersHC == 0 && !hasMixer && hc == 0:
	case layersHC != len(m.Layers) || !hasMixer:
		return fmt.Errorf("hyper-connections in %d of %d layers, a mixer after them %v: every layer between them and one mixer after", layersHC, len(m.Layers), hasMixer)
	case hc < 2 || low <= 0:
		return fmt.Errorf("hyper-connections with hc_count %d and hc_lowrank %d", hc, low)
	case m.Norm.Kind != "":
		return fmt.Errorf("a final norm %s and a hyper-connection mixer %s: one is the last", m.Norm.Path, mixer)
	default:
		m.HC, m.HCLowRank, m.Dims.HCWidth = hc, low, hc*hidden
		m.HCMixer = Block{Kind: HyperConnection, Path: mixer}
		check := func(p string, down int) error {
			if n := shape(p + ".hc_norm.weight"); len(n) != 1 || n[0] != hc*hidden {
				return fmt.Errorf("%s.hc_norm.weight: shape %v, the streams are %d × %d", m.Prefix+p, n, hc, hidden)
			}
			if r := rows(p + ".input_mix_weight_down"); r != down {
				return fmt.Errorf("%s.input_mix_weight_down: %d rows, want %d (hc_lowrank %d, and a layer's %d inject weights)", m.Prefix+p, r, down, low, hc)
			}
			if r := rows(p + ".input_mix_weight_up"); r != hc*hidden {
				return fmt.Errorf("%s.input_mix_weight_up: %d rows, the streams are %d", m.Prefix+p, r, hc*hidden)
			}
			return nil
		}
		for _, l := range m.Layers {
			for _, p := range []string{l.MixerHC.Path, l.FFNHC.Path} {
				if err := check(p, low+hc); err != nil {
					return err
				}
			}
		}
		if err := check(mixer, low); err != nil {
			return err
		}
	}

	// The n-gram embeddings: ple_layer_ids counts the layers from 1.
	var at []int
	for i, l := range m.Layers {
		if l.NGram.Kind != "" {
			at = append(at, i+1)
		}
	}
	ids, _ := cfg["ple_layer_ids"].([]any)
	if len(ids) != len(at) {
		return fmt.Errorf("ple_layer_ids %v, n-gram embeddings before layers %v (counted from 1)", ids, at)
	}
	for i, v := range ids {
		if f, ok := v.(float64); !ok || int(f) != at[i] {
			return fmt.Errorf("ple_layer_ids %v, n-gram embeddings before layers %v (counted from 1)", ids, at)
		}
	}
	if len(at) > 0 {
		if m.HC == 0 {
			return fmt.Errorf("n-gram embeddings with no streams: their gate reads each of the hyper-connections' streams")
		}
		d := &NGramDims{N: cfg.Int("ngram_size"), PerN: cfg.Int("heads_per_ngram"), Width: cfg.Int("ple_embed_dim"), Kernel: 4, Seed: 1234}
		if k := cfg.Int("ple_conv_kernel_size"); k != 0 {
			d.Kernel = k
		}
		if s, ok := cfg["seed"].(float64); ok {
			d.Seed = int64(s)
		}
		if d.N < 2 || d.PerN <= 0 || d.Width <= 0 || d.Width%((d.N-1)*d.PerN) != 0 {
			return fmt.Errorf("n-grams of 2 to %d tokens, %d tables each, %d values a token: not a whole width a table", d.N, d.PerN, d.Width)
		}
		eos, ok := firstToken(cfg["eos_token_id"])
		if !ok {
			return fmt.Errorf("no eos_token_id: an n-gram reads it before a conversation's first token")
		}
		d.EOS = eos
		for _, i := range at {
			p := m.Layers[i-1].NGram.Path
			var tables []int
			for t := 0; t < (d.N-1)*d.PerN; t++ {
				sh := shape(fmt.Sprintf("%s.ple_embedding.ngram_embedding.%d.weight", p, t))
				if len(sh) != 2 {
					return fmt.Errorf("%s: no table %d of the %d n-gram tables", m.Prefix+p, t, (d.N-1)*d.PerN)
				}
				tables = append(tables, sh[0])
			}
			if d.Tables != nil && fmt.Sprint(tables) != fmt.Sprint(d.Tables) {
				return fmt.Errorf("%s: tables of %v rows, another layer's %v", m.Prefix+p, tables, d.Tables)
			}
			d.Tables = tables
			if sh := shape(p + ".conv1d.weight"); len(sh) != 3 || sh[0] != m.HC*hidden || sh[1] != d.Kernel || sh[2] != 1 {
				return fmt.Errorf("%s.conv1d.weight: shape %v, want [%d %d 1]", m.Prefix+p, sh, m.HC*hidden, d.Kernel)
			}
		}
		m.NGram, m.Dims.NGramTail = d, (d.Kernel-1)*d.N
	}

	// The indexers: one in every attention layer, or none.
	idx, attn := 0, 0
	for _, l := range m.Layers {
		if l.Mixer.Kind.Attends() {
			attn++
		}
		if l.Indexer.Kind == Indexer {
			idx++
		}
	}
	keys := cfg.Int("indexer_n_heads") != 0 || cfg.Int("indexer_head_dim") != 0
	if idx > 0 || keys {
		if idx != attn {
			return fmt.Errorf("indexers in %d of %d attention layers (indexer keys in the config %v)", idx, attn, keys)
		}
		d := &IndexerDims{Heads: cfg.Int("indexer_n_heads"), Dim: cfg.Int("indexer_head_dim"), Budget: cfg.Int("indexer_budget"), Ratio: cfg.Int("indexer_compress_ratio")}
		if d.Heads <= 0 || d.Dim <= 0 || d.Budget <= 0 || d.Ratio <= 0 || d.Budget%d.Ratio != 0 {
			return fmt.Errorf("an indexer of %d heads of %d, a budget of %d tokens in blocks of %d", d.Heads, d.Dim, d.Budget, d.Ratio)
		}
		if kv := cfg.Int("indexer_kv_heads"); kv != 1 {
			return fmt.Errorf("indexer_kv_heads %d: an indexer reads one key head", kv)
		}
		for _, l := range m.Layers {
			if l.Indexer.Kind != Indexer {
				continue
			}
			if r := rows(l.Indexer.Path + ".index_qk_proj"); r != (d.Heads+1)*d.Dim {
				return fmt.Errorf("%s.index_qk_proj: %d rows, %d queries and a key of %d are %d", m.Prefix+l.Indexer.Path, r, d.Heads, d.Dim, (d.Heads+1)*d.Dim)
			}
		}
		m.Indexer, m.Dims.IndexerDim = d, d.Dim
	}

	switch g := cfg.String("output_gate_type"); g {
	case "sigmoid":
		m.DeltaGate = g
	case "", "silu", "swish":
	default:
		return fmt.Errorf("output_gate_type %q: the delta net's gate is a sigmoid or a SiLU", g)
	}
	return nil
}

// firstToken is a token id, or a list's first.
func firstToken(v any) (int32, bool) {
	switch t := v.(type) {
	case float64:
		return int32(t), true
	case []any:
		if len(t) > 0 {
			if f, ok := t[0].(float64); ok {
				return int32(f), true
			}
		}
	}
	return 0, false
}
