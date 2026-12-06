//go:build ggml

package inkling2

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// INKLING 2 MINI'S OPT-IN FAST PATHS MOVE THE NEXT TOKEN BY THIS MUCH.
//
// The published model on ggml: prompts of 300 and 1,100 tokens prefilled
// with no flag, then with MEMDOORLLM_GGML_FLATCONV=1, MEMDOORLLM_GGML_SHORTDOTS=1 and
// both (read at each call: the same weights), then on weights loaded with
// MEMDOORLLM_GGML_MXFP8=q8_0, alone and with the other two. Each against no flag:
// the next token's KL and whether its top token stays. A quality figure for
// each flag's row in docs/flags.md; FLATCONV is meant to be the same bits.
//
//	MEMDOORLLM_INKLING_E2E=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./inkling2 -run OptInFastPaths -v
func TestInklingsOptInFastPathsMoveTheNextToken(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_INKLING_E2E") != "1" {
		t.Skip("set MEMDOORLLM_INKLING_E2E=1 to run (loads Inkling 2 Mini)")
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--*--Inkling-2-Mini*4bit*", "snapshots", "*"))
	if len(dirs) == 0 {
		t.Skip("Inkling 2 Mini 4-bit not installed")
	}
	cfg, err := LoadConfig(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	prompts := map[int][]int32{}
	for _, n := range []int{300, 1100} {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(1000 + (i*37)%5000)
		}
		prompts[n] = ids
	}
	type arm struct {
		name, mxfp8        string
		flatConv, shortDot bool
	}
	arms := []arm{{name: "no flag"}, {name: "FLATCONV", flatConv: true}, {name: "SHORTDOTS", shortDot: true},
		{name: "FLATCONV + SHORTDOTS", flatConv: true, shortDot: true},
		{name: "MXFP8=q8_0", mxfp8: "q8_0"}, {name: "all three", mxfp8: "q8_0", flatConv: true, shortDot: true}}
	set := func(k string, on bool) {
		if on {
			t.Setenv(k, "1")
		} else {
			t.Setenv(k, "")
		}
	}
	got := map[string]map[int][]float32{}
	for _, mode := range []string{"", "q8_0"} {
		t.Setenv("MEMDOORLLM_GGML_MXFP8", mode)
		b := ggml.New()
		st, err := safetensors.OpenModel(dirs[0])
		if err != nil {
			t.Fatal(err)
		}
		m, err := LoadModel(b, st, cfg)
		if err != nil {
			t.Fatal(err)
		}
		b.PinAll()
		for _, a := range arms {
			if a.mxfp8 != mode {
				continue
			}
			set("MEMDOORLLM_GGML_FLATCONV", a.flatConv)
			set("MEMDOORLLM_GGML_SHORTDOTS", a.shortDot)
			got[a.name] = map[int][]float32{}
			for n, ids := range prompts {
				got[a.name][n] = m.NewSession().Prefill(b, ids, nil)
			}
		}
		b.Close()
	}
	base := got["no flag"]
	for _, a := range arms[1:] {
		for _, n := range []int{300, 1100} {
			p, q := base[n], got[a.name][n]
			kl, same := inklingKL(p, q), 0
			for i := range p {
				if p[i] == q[i] {
					same++
				}
			}
			top, baseTop := inklingTop(q), inklingTop(p)
			t.Logf("%s, %d tokens: KL %.3g, top %d (%d with no flag, gap %.3g), %d of %d logits the same bits", a.name, n, kl, top, baseTop, p[baseTop]-p[top], same, len(p))
			if math.IsNaN(kl) || kl > 0.05 {
				t.Errorf("%s, %d tokens: KL %.3g", a.name, n, kl)
			}
		}
	}
}

func inklingKL(p, q []float32) float64 {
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

func inklingTop(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
