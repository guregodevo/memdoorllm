package blocks

import (
	"fmt"
)

// streams reads what runs beside the layers' blocks in Gemma 3n's stack, by
// the config's keys and the tensors, for any model that has them: the
// per-layer inputs (hidden_size_per_layer_input), the parallel streams
// (altup_num_inputs), the layers reading other layers' keys and values
// (num_kv_shared_layers) and the sparse MLP gates
// (activation_sparsity_pattern). base is the stack's root ("model.").
func (m *Model) streams(cfg Config, shapes map[string][]int, base string) error {
	has := func(path string) bool { _, ok := shapes[m.Prefix+path]; return ok }
	rows := func(path string) int { // a projection's output width
		if sh := shapes[m.Prefix+path+".weight"]; len(sh) == 2 {
			return sh[0]
		}
		return 0
	}
	hidden, L := cfg.Int("hidden_size"), len(m.Layers)
	heads, headDim := cfg.Int("num_attention_heads"), cfg.Int("head_dim")
	if headDim == 0 && heads > 0 {
		headDim = hidden / heads
	}

	gates := 0
	for _, l := range m.Layers {
		if l.PerLayer.Kind != "" {
			gates++
		}
	}
	if w := cfg.Int("hidden_size_per_layer_input"); w > 0 {
		p := &PerLayerInputs{
			Embed: Block{Kind: Embedding, Path: base + "embed_tokens_per_layer"},
			Proj:  Block{Kind: Linear, Path: base + "per_layer_model_projection"},
			Norm:  Block{Kind: RMSNorm, Path: base + "per_layer_projection_norm"},
			Width: w, Vocab: cfg.Int("vocab_size_per_layer_input"),
		}
		if p.Vocab == 0 {
			p.Vocab = cfg.Int("vocab_size")
		}
		for _, b := range []Block{p.Embed, p.Proj, p.Norm} {
			if !has(b.Path + ".weight") {
				return fmt.Errorf("hidden_size_per_layer_input %d, and no %s%s.weight", w, m.Prefix, b.Path)
			}
		}
		if r := rows(p.Proj.Path); r != L*w {
			return fmt.Errorf("%s%s: %d outputs, %d layers of %d", m.Prefix, p.Proj.Path, r, L, w)
		}
		if sh := shapes[m.Prefix+p.Embed.Path+".weight"]; len(sh) != 2 || sh[0] != p.Vocab {
			return fmt.Errorf("%s%s.weight: shape %v, vocab_size_per_layer_input %d", m.Prefix, p.Embed.Path, sh, p.Vocab)
		}
		if sh := shapes[m.Prefix+p.Norm.Path+".weight"]; len(sh) != 1 || sh[0] != w {
			return fmt.Errorf("%s%s.weight: shape %v, a layer's input is %d wide", m.Prefix, p.Norm.Path, sh, w)
		}
		if gates != L {
			return fmt.Errorf("hidden_size_per_layer_input %d, and %d of %d layers have a per-layer input's gate", w, gates, L)
		}
		for _, l := range m.Layers {
			if r := rows(l.PerLayer.Path + ".per_layer_input_gate"); r != w {
				return fmt.Errorf("%s%s.per_layer_input_gate: %d outputs, the per-layer input %d wide", m.Prefix, l.PerLayer.Path, r, w)
			}
		}
		m.PerLayer = p
	} else if gates > 0 {
		return fmt.Errorf("%d layers have a per-layer input's gate, and hidden_size_per_layer_input is %d", gates, w)
	}

	mixers := 0
	for _, l := range m.Layers {
		if l.AltUp.Kind != "" {
			mixers++
		}
	}
	if n := cfg.Int("altup_num_inputs"); n > 1 {
		if a := cfg.Int("altup_active_idx"); a != 0 {
			return fmt.Errorf("altup_active_idx %d: the layers run on the first stream", a)
		}
		if mixers != L {
			return fmt.Errorf("altup_num_inputs %d, and %d of %d layers mix the streams", n, mixers, L)
		}
		for i := 0; i < n-1; i++ {
			for _, b := range []*[]Block{&m.AltUpProj, &m.AltUpUnembed} {
				name := map[bool]string{true: "altup_projections", false: "altup_unembed_projections"}[b == &m.AltUpProj]
				p := fmt.Sprintf("%s%s.%d", base, name, i)
				if r := rows(p); r != hidden {
					return fmt.Errorf("altup_num_inputs %d: %s%s.weight of %d outputs, hidden %d", n, m.Prefix, p, r, hidden)
				}
				*b = append(*b, Block{Kind: Linear, Path: p})
			}
		}
		for _, l := range m.Layers {
			if r := rows(l.AltUp.Path + ".prediction_coefs"); r != n*n {
				return fmt.Errorf("%s%s.prediction_coefs: %d outputs, %d streams' %d", m.Prefix, l.AltUp.Path, r, n, n*n)
			}
			if r := rows(l.AltUp.Path + ".correction_coefs"); r != n {
				return fmt.Errorf("%s%s.correction_coefs: %d outputs, %d streams", m.Prefix, l.AltUp.Path, r, n)
			}
		}
		m.AltUpStreams = n
		m.AltUpClip, _ = cfg["altup_coef_clip"].(float64)
		m.AltUpScale = true // transformers' default
		if s, ok := cfg["altup_correct_scale"].(bool); ok {
			m.AltUpScale = s
		}
	} else if mixers > 0 {
		return fmt.Errorf("%d layers mix parallel streams, and altup_num_inputs is %d", mixers, n)
	}
	if r := cfg.Int("laurel_rank"); r > 0 {
		for _, l := range m.Layers {
			if l.Laurel.Kind != "" && rows(l.Laurel.Path+".linear_left") != r {
				return fmt.Errorf("%s%s.linear_left: %d outputs, laurel_rank %d", m.Prefix, l.Laurel.Path, rows(l.Laurel.Path+".linear_left"), r)
			}
		}
	}

	// The shared layers read the last layer before them of their type: its
	// layer_types name, or else its window.
	if n := cfg.Int("num_kv_shared_layers"); n > 0 {
		first := L - n
		if first < 1 {
			return fmt.Errorf("num_kv_shared_layers %d of %d layers", n, L)
		}
		types, _ := cfg["layer_types"].([]any)
		kind := func(i int) any {
			if len(types) == L {
				return types[i]
			}
			return m.Layers[i].Window
		}
		for i := first; i < L; i++ {
			l := &m.Layers[i]
			src := -1
			for j := first - 1; j >= 0 && src < 0; j-- {
				if kind(j) == kind(i) {
					src = j
				}
			}
			if src < 0 {
				return fmt.Errorf("layer %d shares the keys and values of no layer before it of its type %v", i, kind(i))
			}
			s := m.Layers[src]
			if l.Mixer.Kind == SharedAttention {
				// No keys of its own: its heads' width from its queries,
				// its cached heads and values as its source's.
				if q := shapes[m.Prefix+l.Mixer.Path+".q_proj.weight"]; len(q) == 2 && heads > 0 && q[0] != heads*headDim {
					l.HeadDim = q[0] / heads
				}
				l.KVHeads, l.KeysAsValues = s.KVHeads, s.KeysAsValues
				l.Mixer.Kind = Attention // checked as one below
			}
			if !l.Mixer.Kind.Attends() || l.Mixer.Kind != s.Mixer.Kind || l.Window != s.Window || l.HeadDim != s.HeadDim || l.KVHeads != s.KVHeads ||
				l.RopeBase != s.RopeBase || l.NoRope != s.NoRope || l.RopeProportional != s.RopeProportional || l.RopePartial != s.RopePartial || l.KeysAsValues != s.KeysAsValues {
				return fmt.Errorf("layer %d reads layer %d's keys and values, and their attentions differ", i, src)
			}
			if l.Mixer.Kind != Attention {
				return fmt.Errorf("layer %d reads layer %d's keys and values: a %s, not plain attention", i, src, l.Mixer.Kind)
			}
			l.KVShared, l.KVFrom = true, src
			l.Mixer.Kind = SharedAttention
		}
	}

	if ps, ok := cfg["activation_sparsity_pattern"].([]any); ok {
		if len(ps) != L {
			return fmt.Errorf("activation_sparsity_pattern has %d layers, the stack %d", len(ps), L)
		}
		for i, v := range ps {
			p, ok := v.(float64)
			if !ok || p < 0 || p >= 1 {
				return fmt.Errorf("activation_sparsity_pattern[%d] %v: a share in [0, 1)", i, v)
			}
			if p > 0 && m.Layers[i].FFN.Kind != MLP && m.Layers[i].FFN.Kind != FusedMLP {
				return fmt.Errorf("activation_sparsity_pattern[%d] %v, and the layer's feed-forward block is a %s", i, p, m.Layers[i].FFN.Kind)
			}
			m.Layers[i].ActSparsity = p
		}
	}
	return nil
}
