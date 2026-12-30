package deepseek41

import (
	"fmt"
	"sort"
)

// Tensors is every tensor the model reads, by its GGUF name, with its shape
// as the GGUF gives it: a projection's is [in, out], a stack of experts'
// [in, out, experts].
func (c Config) Tensors() map[string][]int {
	D, S, H := c.Hidden, c.Streams, c.HeadDim
	mix := (2 + S) * S
	t := map[string][]int{
		"token_embd.weight":           {D, c.Vocab},
		"output_norm.weight":          {D},
		"output.weight":               {D, c.Vocab},
		"per_layer_token_embd.weight": {c.LookupDim, c.TableRows()},
	}
	if len(c.LookupLayers) == 0 {
		delete(t, "per_layer_token_embd.weight")
	}
	for i := 0; i < c.Layers; i++ {
		b := fmt.Sprintf("blk.%d.", i)
		for name, shape := range map[string][]int{
			"attn_norm.weight":      {D},
			"attn_sinks.weight":     {c.Heads},
			"attn_q_a.weight":       {D, c.QRank},
			"attn_q_a_norm.weight":  {c.QRank},
			"attn_q_b.weight":       {c.QRank, c.Heads * H},
			"attn_kv.weight":        {D, H},
			"attn_kv_a_norm.weight": {H},
			// each group's heads to its rank, the groups' rows one after another
			"attn_output_a.weight": {c.Heads * H / c.OutGroups, c.OutRank * c.OutGroups},
			"attn_output_b.weight": {c.OutRank * c.OutGroups, D},

			"hc_attn_fn.weight":    {D * S, mix},
			"hc_attn_base.weight":  {mix},
			"hc_attn_scale.weight": {3},
			"hc_ffn_fn.weight":     {D * S, mix},
			"hc_ffn_base.weight":   {mix},
			"hc_ffn_scale.weight":  {3},

			"ffn_norm.weight":       {D},
			"ffn_gate_inp.weight":   {D, c.Experts},
			"exp_probs_b.bias":      {c.Experts},
			"ffn_gate_exps.weight":  {D, c.ExpertFF, c.Experts},
			"ffn_up_exps.weight":    {D, c.ExpertFF, c.Experts},
			"ffn_down_exps.weight":  {c.ExpertFF, D, c.Experts},
			"ffn_gate_shexp.weight": {D, c.ExpertFF},
			"ffn_up_shexp.weight":   {D, c.ExpertFF},
			"ffn_down_shexp.weight": {c.ExpertFF, D},
		} {
			t[b+name] = shape
		}
		if has(c.KVSource, i) {
			t[b+"attn_compressor_kv.weight"] = []int{D, H}
			t[b+"attn_compressor_norm.weight"] = []int{H}
			if c.Ratio[i] > 1 {
				t[b+"attn_compressor_gate.weight"] = []int{D, H}
			}
			t[b+"indexer.attn_k.weight"] = []int{H, c.IndexDim}
			t[b+"indexer.k_norm.weight"] = []int{c.IndexDim}
		}
		if has(c.IndexSource, i) {
			t[b+"indexer.attn_q_b.weight"] = []int{c.QRank, c.IndexHeads * c.IndexDim}
			t[b+"indexer.proj.weight"] = []int{D, c.IndexHeads}
		}
		if has(c.LookupLayers, i) {
			t[b+"engram_kv.weight"] = []int{c.LookupHeads() * c.LookupDim, D * (S + 1)}
			t[b+"engram_gate.weight"] = []int{D, S}
		}
	}
	return t
}

// Unread are tensors a build carries that the text model's pass does not
// read: the router's bias for image tokens.
func (c Config) Unread() map[string][]int {
	t := map[string][]int{}
	for i := 0; i < c.Layers; i++ {
		t[fmt.Sprintf("blk.%d.exp_probs_b_vl.bias", i)] = []int{c.Experts}
	}
	return t
}

// Check compares a file's tensors, name to shape, with the model's: missing
// are the model's the file lacks, wrong those of another shape, unclaimed
// the file's the model does not know.
func (c Config) Check(shapes map[string][]int) (missing, wrong, unclaimed []string) {
	want, unread := c.Tensors(), c.Unread()
	for name, shape := range want {
		got, ok := shapes[name]
		switch {
		case !ok:
			missing = append(missing, name)
		case !same(got, shape):
			wrong = append(wrong, fmt.Sprintf("%s %v, the sizes give %v", name, got, shape))
		}
	}
	for name, got := range shapes {
		if _, ok := want[name]; ok {
			continue
		}
		if shape, ok := unread[name]; ok && same(got, shape) {
			continue
		}
		unclaimed = append(unclaimed, name)
	}
	sort.Strings(missing)
	sort.Strings(wrong)
	sort.Strings(unclaimed)
	return missing, wrong, unclaimed
}

func same(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
