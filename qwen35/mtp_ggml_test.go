//go:build ggml

package qwen35

import (
	"fmt"
	"math/rand"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// writeDraft writes dir/mtp.safetensors for the tiny Qwen4 in src: its
// layer tmpl's tensors as mtp.layers.0, its mixer as the draft's, norms of
// ones and random projections.
func writeDraft(t *testing.T, src, dir string, tmpl int) {
	t.Helper()
	st, err := safetensors.OpenModel(src)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]safetensors.Entry{}
	from := fmt.Sprintf("model.layers.%d.", tmpl)
	for _, n := range st.Names() {
		var to string
		switch {
		case strings.HasPrefix(n, from):
			to = "mtp.layers.0." + strings.TrimPrefix(n, from)
		case strings.HasPrefix(n, "model.hyper_connection_mixer."):
			to = "mtp." + strings.TrimPrefix(n, "model.")
		default:
			continue
		}
		dt, shape, raw, err := st.Get(n)
		if err != nil {
			t.Fatal(err)
		}
		out[to] = safetensors.Entry{Dtype: dt, Shape: shape, Raw: raw}
	}
	rng := rand.New(rand.NewSource(7))
	floats := func(n int, f func() float32) []byte {
		v := make([]float32, n)
		for i := range v {
			v[i] = f()
		}
		raw, err := safetensors.EncodeFloats("F32", v)
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	one := func() float32 { return 1 }
	small := func() float32 { return float32(rng.NormFloat64() * 0.1) }
	const d, hc = 64, 4
	out["mtp.pre_fc_norm_embedding.weight"] = safetensors.Entry{Dtype: "F32", Shape: []int{d}, Raw: floats(d, one)}
	out["mtp.pre_fc_norm_hidden.weight"] = safetensors.Entry{Dtype: "F32", Shape: []int{hc * d}, Raw: floats(hc*d, one)}
	out["mtp.fc_embedding.weight"] = safetensors.Entry{Dtype: "F32", Shape: []int{d, d}, Raw: floats(d*d, small)}
	out["mtp.fc_hidden.weight"] = safetensors.Entry{Dtype: "F32", Shape: []int{d, d}, Raw: floats(d*d, small)}
	if err := safetensors.Write(filepath.Join(dir, DraftFile), out, nil); err != nil {
		t.Fatal(err)
	}
}

// oracle proposes the tokens a plain reply goes on with: every draft is
// right, so every run is read and kept whole.
type oracle struct {
	reply []int32
	at    func() int
	k     int
}

func (o oracle) Propose(_ engine.Backend, tok int32, _ []qwen.LayerCache) []int32 {
	i := o.at()
	if i >= len(o.reply) || o.reply[i] != tok {
		return nil
	}
	return o.reply[i+1 : min(len(o.reply), i+1+o.k)]
}

// A CONVERSATION SPECULATING WITH THE DRAFT LAYER GIVES ITS OWN TOKENS.
//
// The tiny Qwen4 decodes 40 tokens greedy alone; with its draft layer
// (LoadDraft, Speculate: a layer of the stack's kind on random
// projections, whose drafts are mostly wrong) and with an oracle whose
// drafts are all right, 1 and 3 a proposal, the reply is the same tokens:
// a rejected draft's run is cut back, its delta nets to their marks, and
// an accepted one's logits are the step's own (AGENTS.md rule 1).
func TestQwen4ASpeculatingConversationGivesItsOwnTokens(t *testing.T) {
	src := filepath.Join("testdata", "qwen4", "tiny-f32")
	b := ggml.New()
	defer b.Close()
	st, err := safetensors.OpenModel(src)
	if err != nil {
		t.Fatal(err)
	}
	m, err := loadQwen4(b, st, src)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	tmpl := slices.IndexFunc(m.Blocks, func(l *Block) bool { return l.indexed != nil })
	dir := t.TempDir()
	writeDraft(t, src, dir, tmpl)
	prompt := []int32{3, 17, 42, 9, 77, 5, 101, 64, 12, 33, 90, 7}
	const n = 40
	plain := m.NewSession().Generate(b, prompt, n, qwen.SampleParams{})
	for _, k := range []int{1, 3} {
		if ok, err := m.LoadDraft(b, dir, k); err != nil || !ok {
			t.Fatalf("LoadDraft: %v, %v", ok, err)
		}
		b.PinAll()
		s := m.NewSession()
		m.Speculate(s)
		got := s.Generate(b, prompt, n, qwen.SampleParams{})
		t.Logf("draft layer, %d a proposal: %d drafted, %d accepted", k, s.Drafted, s.Accepted)
		if !slices.Equal(got, plain) {
			t.Errorf("draft layer, %d a proposal: %v, alone %v", k, got, plain)
		}
		o := m.NewSession()
		m.Speculate(o)
		o.Speculator = oracle{reply: plain, k: k, at: func() int { return o.Caches[0].Len() - len(prompt) }}
		got = o.Generate(b, prompt, n, qwen.SampleParams{})
		t.Logf("oracle, %d a proposal: %d drafted, %d accepted", k, o.Drafted, o.Accepted)
		if !slices.Equal(got, plain) {
			t.Errorf("oracle, %d a proposal: %v, alone %v", k, got, plain)
		}
		if o.Accepted == 0 {
			t.Errorf("oracle, %d a proposal: no draft accepted", k)
		}
	}
}
