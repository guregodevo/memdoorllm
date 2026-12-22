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
// an accepted one's logits are the step's own (AGENTS.md rule 1), but for
// the rounding of a run read in one forward: a reply may part from the
// plain one at a near tie (rule 16), never elsewhere.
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
	var plainL [][]float32
	ps := m.NewSession()
	ps.OnLogits = func(f []float32) { plainL = append(plainL, slices.Clone(f)) }
	plain := ps.Generate(b, prompt, n, qwen.SampleParams{})
	// same: got is plain, or parts from it at a near tie (AGENTS.md rule
	// 16): a run of several tokens is read in one forward, whose rounding
	// (the delta nets' chunked scan) is not the steps'. At the first token
	// they part, the plain step's best two logits must stand closer than
	// the two runs' logits there differ.
	same := func(label string, got []int32, gotL [][]float32) {
		j := 0
		for j < len(got) && j < len(plain) && got[j] == plain[j] {
			j++
		}
		if j == len(plain) && len(got) == len(plain) {
			return
		}
		off := len(plain) - len(plainL)
		if j >= len(got) || j-off < 0 || j-off >= len(gotL) {
			t.Errorf("%s: %v, alone %v", label, got, plain)
			return
		}
		a, g := plainL[j-off], gotL[j-off]
		diff, _ := maxDiff(g, a)
		best := slices.Index(a, slices.Max(a))
		gap := a[best] - a[got[j]]
		if float64(gap) > diff {
			t.Errorf("%s parts at token %d: %d, alone %d, %.3g apart where the runs' logits differ by %.3g", label, j, got[j], plain[j], gap, diff)
			return
		}
		t.Logf("%s parts at token %d at a near tie: alone the best two %.3g apart, the runs' logits %.3g", label, j, gap, diff)
	}
	for _, k := range []int{1, 3} {
		if ok, err := m.LoadDraft(b, dir, k); err != nil || !ok {
			t.Fatalf("LoadDraft: %v, %v", ok, err)
		}
		b.PinAll()
		var gotL [][]float32
		s := m.NewSession()
		m.Speculate(s)
		s.OnLogits = func(f []float32) { gotL = append(gotL, slices.Clone(f)) }
		got := s.Generate(b, prompt, n, qwen.SampleParams{})
		t.Logf("draft layer, %d a proposal: %d drafted, %d accepted", k, s.Drafted, s.Accepted)
		same(fmt.Sprintf("draft layer, %d a proposal", k), got, gotL)
		var oL [][]float32
		o := m.NewSession()
		m.Speculate(o)
		o.Speculator = oracle{reply: plain, k: k, at: func() int { return o.Caches[0].Len() - len(prompt) }}
		o.OnLogits = func(f []float32) { oL = append(oL, slices.Clone(f)) }
		got = o.Generate(b, prompt, n, qwen.SampleParams{})
		t.Logf("oracle, %d a proposal: %d drafted, %d accepted", k, o.Drafted, o.Accepted)
		same(fmt.Sprintf("oracle, %d a proposal", k), got, oL)
		if o.Accepted == 0 {
			t.Errorf("oracle, %d a proposal: no draft accepted", k)
		}
	}
}
