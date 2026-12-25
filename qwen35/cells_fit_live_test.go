//go:build ggml

package qwen35

import (
	"os"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// THE STORE LEAVES A PROMPT'S CHUNK THE ROOM IT TAKES, on a published
// checkpoint: the store is sized from a chunk's graph measured at two
// lengths, then a prompt as long as the store is read, and the chunks along
// it are held to what the measure told of them.
//
//	MEMDOORLLM_QWEN4_MODEL=DIR go test -tags ggml ./qwen35 -run LiveTheStoreLeaves -v
func TestLiveTheStoreLeavesAChunkItsRoom(t *testing.T) {
	dir := os.Getenv("MEMDOORLLM_QWEN4_MODEL")
	if dir == "" {
		t.Skip("MEMDOORLLM_QWEN4_MODEL not set")
	}
	t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
	// The paths a server reads a prompt by: without them its attention holds
	// a score a key, and the chunk is another graph.
	for _, k := range []string{"MEMDOORLLM_GGML_SPARSE_DECODE", "MEMDOORLLM_GGML_PROMPT_PICKS", "MEMDOORLLM_GGML_FLASH_PROMPT"} {
		ggml.SetFastPath(k, true, 0)
		defer ggml.SetFastPath(k, false, 0)
	}
	was := engine.MoveRows
	engine.MoveRows = true
	defer func() { engine.MoveRows = was }()
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	defer b.Close()
	m, err := loadQwen4(b, st, dir)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	if !m.SetPooledKeys(b, true) {
		t.Fatal("the backend cannot keep the blocks' keys")
	}
	var dm engine.DeviceMemory = b
	const states = 315 << 20
	p := m.PlanCells(b)
	if p == nil {
		t.Fatal("the chunk was not measured")
	}
	free, r := dm.DeviceFree(), p.big
	n := p.Fit(states, false)
	t.Logf("a chunk of %d takes %.0f MiB and %.0f bytes a token of context: %d tokens beside it", smallChunk, p.small.base/(1<<20), p.small.slope, p.Fit(states, true))
	t.Logf("%d MiB free: a store of %d tokens; a chunk takes %.0f MiB and %.0f bytes a token of context", free>>20, n, r.base/(1<<20), r.slope)
	if n == 0 || !m.SetCells(b, n) {
		t.Fatal("no store")
	}
	t.Logf("%d MiB free beside the store", dm.DeviceFree()>>20)
	ids := make([]int32, n-engine.CellBlock)
	for i := range ids {
		ids[i] = int32((100 + i*7) % min(m.Cfg.Vocab, 5000))
	}
	s := m.NewSession()
	s.PrefillChunk = cellsChunk
	for _, at := range []int{8192, 16384, 32768, len(ids) / cellsChunk * cellsChunk} {
		if at > len(ids) {
			break
		}
		s.Prefill(b, ids[:at-cellsChunk], nil)
		b.LaidOut(true)
		s.Prefill(b, ids[:at], nil)
		took, told := float64(b.LaidOut(false)), r.base+r.slope*float64(at)
		t.Logf("the chunk that ends at %d tokens took %.0f MiB, %.0f told; %d MiB free after", at, took/(1<<20), told/(1<<20), dm.DeviceFree()>>20)
		if took > told*4/3 {
			t.Errorf("more than the room kept for it")
		}
	}
}
