//go:build darwin && arm64 && cgo

package qwen4

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/mlxc"
	"github.com/guregodevo/memdoorllm/safetensors"
)

func tiny(t *testing.T, name string) (*mlxc.Backend, *Model, *safetensors.File) {
	t.Helper()
	b := mlxc.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, name)
	b.PinAll()
	return b, m, want
}

// EVERY LAYER GIVES WHAT THE REFERENCE GIVES.
//
// The tiny models have every part of the published one: the streams and
// their hyper-connections, delta net and full attention layers, the n-gram
// embedding before layer 1, routed experts with a shared one, and an
// indexer whose budget (16 tokens) the 48 tokens pass, so that the full
// attention layers read picked blocks.
//
// The f32 model checks the arithmetic, layer by layer and on the logits.
// The bf16 one checks the dtype each step runs in, on the embedding and
// the first two layers (the n-gram embedding's is the second): its rounding
// differs from the reference's by 0.5% of the values a layer (the gates and
// the scores computed in f32 here, in bf16 there) and by 4% at one token of
// layer 1, which the delta nets then carry to the tokens after it (6% at
// layer 2, 10% by layer 7, measured).
// The f32 model is held to 3e-4: the gate's signed root is a division here
// and a product in the reference, 2.0e-4 after the last mixer.
func TestEveryLayerMatchesTheReference(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tol    float64 // of the largest expected value
		layers int     // how many are compared, 0 for all and the logits
		dtype  engine.DType
	}{{"f32", 3e-4, 0, engine.F32}, {"bf16", 5e-2, 2, engine.BF16}} {
		t.Run(tc.name, func(t *testing.T) {
			b, m, want := tiny(t, tc.name)
			ids := wantInts(t, want, "tokens")
			check := func(name string, got engine.Tensor) {
				t.Helper()
				g, w := b.Floats(got), wantFloats(t, want, name)
				if len(g) != len(w) {
					t.Fatalf("%s: %d values, the reference has %d", name, len(g), len(w))
				}
				if d, s := maxDiff(g, w); d > tc.tol*s || math.IsNaN(d) {
					t.Errorf("%s: off by %.3g (largest value %.3g)", name, d, s)
				}
			}
			h := m.streams(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), func(i int, h engine.Tensor) {
				if got := b.DTypeOf(h); got != tc.dtype {
					t.Errorf("after layer %d the streams are dtype %v, the model's is %v", i, got, tc.dtype)
				}
				switch {
				case i < 0:
					check("embed", h)
				case tc.layers == 0 || i < tc.layers:
					check(fmt.Sprintf("layer.%02d", i), h)
				}
			})
			mixed, _ := m.Mixer.Forward(b, h)
			logits := m.head(b, mixed)
			if tc.layers == 0 {
				check("mixed", mixed)
				check("logits", logits)
			}
			for _, v := range b.Floats(logits) {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("a logit is %v", v)
				}
			}
		})
	}
}

// TOKENS READ IN STEPS GIVE THE LOGITS OF ONE PASS.
//
// Chunks of 6, 7 and 5, then one token at a time: the caches carry the
// keys and values, the indexer's raw keys and its blocks (a chunk ends
// inside a block), the delta nets' tails and states, and the n-gram
// embedding's tokens and convolution rows. The budget is passed inside the
// third chunk.
func TestStepsGiveTheLogitsOfOnePass(t *testing.T) {
	b, m, want := tiny(t, "f32")
	ids := wantInts(t, want, "tokens")
	full := wantFloats(t, want, "logits")
	vocab := m.Cfg.Base.Vocab
	_, scale := maxDiff(full, full)

	caches := m.newCaches()
	chunks := []int{6, 7, 5}
	for pos, c := 0, 0; pos < len(ids); c++ {
		n := 1
		if c < len(chunks) {
			n = chunks[c]
		}
		chunk := ids[pos : pos+n]
		got := b.Floats(m.forwardAllT(b, b.FromInt32(chunk, n), n, pos, caches))
		if d, _ := maxDiff(got, full[pos*vocab:(pos+n)*vocab]); d > 2e-4*scale {
			t.Errorf("tokens %d..%d: off by %.3g from one pass (largest value %.3g)", pos, pos+n-1, d, scale)
		}
		pos += n
	}
}

// A GREEDY REPLY ON THE CACHES IS THE REFERENCE'S.
func TestGreedyMatchesTheReference(t *testing.T) {
	b, m, want := tiny(t, "f32")
	ids := wantInts(t, want, "tokens")
	greedy := wantInts(t, want, "greedy")
	steps := wantFloats(t, want, "greedy_logits")
	vocab := m.Cfg.Base.Vocab
	const prompt = 8

	caches := m.newCaches()
	logits := b.Floats(m.forwardCachedT(b, b.FromInt32(ids[:prompt], prompt), prompt, 0, caches))
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	tok := argmax(logits)
	for i, w := range greedy {
		if tok != w {
			t.Fatalf("token %d is %d, the reference's is %d", i, tok, w)
		}
		logits = b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, prompt+i, caches))
		ws := steps[i*vocab : (i+1)*vocab]
		if d, s := maxDiff(logits, ws); d > 5e-4*s {
			t.Errorf("step %d: logits off by %.3g (largest value %.3g)", i, d, s)
		}
		tok = argmax(logits)
	}
}

// THE ROUTER'S CHOICE MADE ON THE DEVICE GIVES THE LOGITS OF THE HOST'S.
//
// With every expert on the device (MEMDOORLLM_MOE_RESIDENT=1) the MoE takes
// the top k logits, their weights and the experts' products as operations
// (qwen.MoEBlock.ForwardOnDevice); MEMDOORLLM_MOE_HOST_ROUTE=1 reads the
// logits back and chooses on the host, as with the experts on disk. Both
// must give the reference's logits.
func TestTheRoutersChoiceOnTheDeviceGivesTheLogitsOfTheHosts(t *testing.T) {
	t.Setenv("MEMDOORLLM_MOE_RESIDENT", "1")
	logits := func(host string) ([]float32, []float32) {
		t.Setenv("MEMDOORLLM_MOE_HOST_ROUTE", host)
		b := mlxc.New()
		defer b.Close()
		m, want := loadTiny(t, b, "f32")
		if !m.Experts.IsResident() {
			t.Fatal("the experts are not resident")
		}
		ids := wantInts(t, want, "tokens")
		return b.Floats(m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches())), wantFloats(t, want, "logits")
	}
	host, want := logits("1")
	device, _ := logits("")
	_, scale := maxDiff(want, want)
	for name, got := range map[string][]float32{"on the host": host, "on the device": device} {
		if d, _ := maxDiff(got, want); d > 3e-4*scale {
			t.Errorf("chosen %s: off by %.3g from the reference (largest value %.3g)", name, d, scale)
		}
	}
	if d, _ := maxDiff(device, host); d > 1e-4*scale {
		t.Errorf("the device's choice is off by %.3g from the host's (largest value %.3g)", d, scale)
	}
}
