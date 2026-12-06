//go:build ggml

package qwen35

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// MEMDOORLLM_GGML_EMBED_ROWS=1: A PROMPT'S TOKENS LOOKED UP ON THE DEVICE GIVE
// THE NEXT TOKEN THE HOST'S ROWS GAVE, on ggml, and the size of the table's
// Q4_1 repack it keeps beside the packed table.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run LookedUpOnTheDevice -v
func TestAPromptsTokensLookedUpOnTheDeviceGiveTheNextToken(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	sizes := []int{20, 300, 1100}
	prompt := func(n int) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(1000 + (i*37)%5000)
		}
		return ids
	}
	// The host's rows first: the lookup on the device frees the packed table.
	run := func(on bool) (logits map[int][]float32, reply []int32) {
		defer ggml.SetEmbedRows(ggml.SetEmbedRows(on))
		logits = map[int][]float32{}
		for _, n := range sizes {
			logits[n] = m.NewSession().Prefill(b, prompt(n), nil)
		}
		return logits, m.NewSession().Generate(b, prompt(300), 12, qwen.SampleParams{})
	}
	offLogits, offReply := run(false)
	onLogits, onReply := run(true)
	for _, n := range sizes {
		off, on := offLogits[n], onLogits[n]
		kl, worst := embedRowsKL(off, on), 0.0
		for i := range off {
			worst = math.Max(worst, math.Abs(float64(on[i]-off[i])))
		}
		top, offTop := embedRowsTop(on), embedRowsTop(off)
		if kl > 1e-4 || top != offTop {
			t.Fatalf("%d tokens: KL %.3g, logits apart by up to %.3g, top %d (%d from the host's rows)", n, kl, worst, top, offTop)
		}
		t.Logf("%d tokens: KL %.3g, logits apart by up to %.3g, top %d", n, kl, worst, top)
	}
	if fmt.Sprint(onReply) != fmt.Sprint(offReply) {
		t.Fatalf("the reply's steps with the rows on the device %v, from the host's %v", onReply, offReply)
	}
	sh := m.Embed.Weight.Shape()
	t.Logf("the reply %v the same; the table %v, tied to the output: %v; its Q4_1 repack %.0f MiB, the packed table freed", onReply, sh, m.Cfg.TieWordEmbeddings, float64(sh[0]*sh[1]*8/32*20)/(1<<20))
}

func embedRowsKL(p, q []float32) float64 {
	soft := func(v []float32) []float64 {
		mx := math.Inf(-1)
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		out, sum := make([]float64, len(v)), 0.0
		for i, x := range v {
			out[i] = math.Exp(float64(x) - mx)
			sum += out[i]
		}
		for i := range out {
			out[i] /= sum
		}
		return out
	}
	pp, qq := soft(p), soft(q)
	kl := 0.0
	for i := range pp {
		if pp[i] > 0 && qq[i] > 0 {
			kl += pp[i] * math.Log(pp[i]/qq[i])
		}
	}
	return kl
}

func embedRowsTop(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
