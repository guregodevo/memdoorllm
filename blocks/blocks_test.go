package blocks

import (
	"slices"
	"testing"
)

func tiny() Model {
	d := Dims{KVHeads: 2, HeadDim: 8, KVBytes: 2, LinKHeads: 2, LinVHeads: 4, LinKDim: 8, LinVDim: 8, ConvKernel: 4}
	m := Model{Type: "t", Prefix: "lm.", Embed: Block{Embedding, "model.embed_tokens"}, Norm: Block{RMSNorm, "model.norm"}, Dims: d}
	for i, k := range []Kind{GatedDeltaNet, GatedAttention} {
		p := "model.layers." + string(rune('0'+i))
		mixer := Block{k, p + ".linear_attn"}
		if k == GatedAttention {
			mixer.Path = p + ".self_attn"
		}
		m.Layers = append(m.Layers, Layer{InputNorm: Block{RMSNorm, p + ".input_layernorm"}, Mixer: mixer, PostNorm: Block{RMSNorm, p + ".post_attention_layernorm"}, FFN: Block{MLP, p + ".mlp"}})
	}
	return m
}

// Bytes a token come from the attention layers alone, bytes a
// conversation from the delta nets alone.
func TestEachBlockDeclaresWhatAConversationHolds(t *testing.T) {
	m := tiny()
	if got, want := m.TokenBytes(), int64(2*2*8*2); got != want {
		t.Errorf("bytes a token %d, want %d", got, want)
	}
	conv := int64(2*2*8 + 4*8)
	if got, want := m.StateBytes(), (4-1)*conv*4+int64(4*8*8*4); got != want {
		t.Errorf("bytes a conversation %d, want %d", got, want)
	}
}

// The check finds a tensor the description expects and the checkpoint
// lacks, and one the checkpoint has and no block claims.
func TestTheCheckComparesTheDescriptionWithTheCheckpoint(t *testing.T) {
	m := tiny()
	var names []string
	for _, b := range m.Blocks() {
		for _, n := range tensors[b.Kind] {
			names = append(names, m.Prefix+b.Path+"."+n)
		}
	}
	if missing, unclaimed := m.Check(names); len(missing)+len(unclaimed) != 0 {
		t.Fatalf("the description's own names: missing %v, unclaimed %v", missing, unclaimed)
	}
	drop := m.Prefix + "model.layers.1.self_attn.q_norm.weight"
	extra := m.Prefix + "model.layers.0.mlp.gate_proj.scales" // a quantized projection's: claimed
	stray := m.Prefix + "model.layers.0.mystery.weight"
	other := "vision_tower.blocks.0.weight"
	var some []string
	for _, n := range names {
		if n != drop {
			some = append(some, n)
		}
	}
	some = append(some, extra, stray, other, m.Prefix+"mtp.layers.0.weight")
	missing, unclaimed := m.Check(some, "mtp.")
	if !slices.Equal(missing, []string{drop}) || !slices.Equal(unclaimed, []string{stray}) {
		t.Fatalf("missing %v, unclaimed %v", missing, unclaimed)
	}
}
