//go:build ggml

package qwen35

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A MODEL SPLIT BY LAYERS OVER TWO DEVICES GIVES THE REPLY OF ONE DEVICE.
//
// The tiny Qwen4 on a backend of two devices (MEMDOORLLM_GGML_DEVICES=2, #448):
// its first layers, their weights and caches on the first, the rest on the
// second, the four streams copied across at the boundary. The greedy reply
// to 8 tokens, 24 more, past the indexer's budget, must be the reply of one
// device. On two GPUs of one kind the kernels are the same ones, so the
// tokens are held equal, and the streams must have crossed; on the CPU the
// two devices read the same memory, and what is tested is that the
// recording moves from one to the other and back each step. On a machine
// with one GPU the second device is not found and the test says so.
func TestASplitModelGivesTheReplyOfOneDevice(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "0") // one device as the split decodes: each step computed as it comes
	// The JIT kernels run on one device only (JITAvailable): both arms take
	// ggml's, or the one-device reply is another kernel's (2x RTX 3090,
	// 2026-12-20: the JIT's one-device tokens differed, ggml's were equal).
	t.Setenv("MEMDOORLLM_GGML_JIT", "0")
	reply := func(devices string) ([]int32, int, int) {
		t.Setenv("MEMDOORLLM_GGML_DEVICES", devices)
		b := ggml.New()
		defer b.Close()
		m, want := loadTiny(t, b, "f32")
		b.PinAll()
		ids := wantInts(t, want, "tokens")[:8]
		out := m.NewSession().Generate(b, ids, 24, qwen.SampleParams{})
		return out, b.Devices(), b.Crossed()
	}
	one, _, _ := reply("")
	two, n, crossed := reply("2")
	t.Logf("one device %v\ntwo devices %v (%d devices, %d results copied across)", one, two, n, crossed)
	if n < 2 {
		t.Skip("one device here: nothing was split")
	}
	if fmt.Sprint(one) != fmt.Sprint(two) {
		t.Errorf("the split reply differs:\n got %v\nwant %v", two, one)
	}
	var b engine.Backend = ggml.New()
	cuda := b.(interface{ IsCUDA() bool }).IsCUDA()
	b.(interface{ Close() }).Close()
	if cuda && crossed == 0 {
		t.Errorf("nothing crossed from one GPU to the other")
	}
}
