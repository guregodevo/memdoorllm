//go:build ggml

package inkling2

import (
	"math"
	"runtime"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
)

// 8-BIT FLOAT EXPERTS AS Q8_0 TAKE HALF THE MEMORY AND KEEP THE LOGITS.
//
// The tiny model's last layer has mxfp8 experts, as the published model's
// last four. ggml has no 8-bit float type: they are f16 by default, twice
// their bytes in the file, and Q8_0 with MEMDOORLLM_GGML_MXFP8=q8_0, which
// rounds each value to 1/127 of its group's largest. The repacked weights
// shrink by what the stack's f16 took over Q8_0's, and a full forward's
// logits stay within 2% of the largest of the f16 experts' (1.2%
// measured; both are 65% of it from the reference's, the tiny model's
// random weights flipping its expert choices, TestGGMLMatchesTheReference).
func TestGGMLMxfp8ExpertsAsQ8_0(t *testing.T) {
	var ref []float32
	run := func(mode string) ([]float32, int64) {
		t.Setenv("MEMDOORLLM_GGML_MXFP8", mode)
		b := ggml.New()
		defer b.Close()
		m, want := loadTiny(t, b, "f32", false)
		b.PinAll()
		ids := wantTokens(t, want)
		ref = wantFloats(t, want, "logits")
		logits := b.Floats(m.logits(m.hidden(b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), nil)))
		held := b.Resident().By["weights, repacked"]
		// Unread after the forward, the model's tensors could be collected
		// and their buffers freed before the count (GOMAXPROCS=2, as on CI).
		runtime.KeepAlive(m)
		return logits, held
	}
	f16, f16Bytes := run("")
	q8, q8Bytes := run("q8_0")
	// Layer 7's two stacks: 4 experts of 128x64 and 64x64, f16 2 bytes a
	// weight against Q8_0's 34 a block of 32.
	n := int64(4 * (128*64 + 64*64))
	if saved, want := f16Bytes-q8Bytes, n*2-n/32*34; saved != want {
		t.Errorf("Q8_0 saved %d bytes of the repacked weights, want %d", saved, want)
	}
	diff, scale := maxDiff(q8, f16)
	if diff > 2e-2*scale || math.IsNaN(diff) {
		t.Errorf("the logits with Q8_0 experts are off by %.3g from f16's (largest %.3g)", diff, scale)
	}
	dF, sF := maxDiff(f16, ref)
	dQ, _ := maxDiff(q8, ref)
	t.Logf("Q8_0 experts: %d bytes fewer; logits off by %.3g of the largest from f16's; from the reference's, f16 %.3g, Q8_0 %.3g (%d logits, %d)", f16Bytes-q8Bytes, diff/scale, dF/sF, dQ/sF, len(f16), len(ref))
}
