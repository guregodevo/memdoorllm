//go:build ggml

package ggml

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// THE EMBEDDING LOOKED UP ON THE DEVICE GIVES THE HOST'S ROWS
// (MEMDOORLLM_GGML_EMBED_ROWS=1).
//
// A 4-bit affine table in groups of 64, bf16 scales and biases as the MLX
// checkpoints store them, rows taken at 40 ids with repeats: ggml_get_rows on
// its Q4_1 repack against the rows read and dequantized on the host. The
// same d*q + m; the device may fuse it into one rounding where the host
// rounds twice.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run LookedUpOnTheDevice -v
func TestTheEmbeddingLookedUpOnTheDeviceGivesTheHostsRows(t *testing.T) {
	b := New()
	defer b.Close()
	if b.cpu {
		t.Skip("the lookup on the device is for a GPU")
	}
	const V, in, group = 300, 512, 64
	P, G := in/8, in/group
	r := rand.New(rand.NewSource(7))
	words := make([]byte, 4*V*P)
	r.Read(words)
	bf16 := func(n int, lo, hi float64) []byte {
		out := make([]byte, 2*n)
		for i := 0; i < n; i++ {
			v := float32(lo + (hi-lo)*r.Float64())
			binary.LittleEndian.PutUint16(out[2*i:], uint16(math.Float32bits(v)>>16))
		}
		return out
	}
	w := b.FromRaw(engine.U32, words, V, P)
	s := b.FromRaw(engine.BF16, bf16(V*G, 0.005, 0.03), V, G)
	bi := b.FromRaw(engine.BF16, bf16(V*G, -0.2, -0.01), V, G)
	ids := make([]int32, 40)
	for i := range ids {
		ids[i] = int32(r.Intn(V))
	}
	ids[3], ids[17], ids[39] = ids[0], 0, V-1
	idT := b.FromInt32(ids, len(ids))
	host := b.Floats(b.Dequantize(b.TakeAxis(w, idT, 0), b.TakeAxis(s, idT, 0), b.TakeAxis(bi, idT, 0), group, 4))
	defer SetEmbedRows(SetEmbedRows(true))
	dev := b.Floats(b.EmbedRows(w, s, bi, idT, group, 4))
	// The packed table is freed: the rows are read from the repack even with
	// the flag off.
	SetEmbedRows(false)
	again := b.Floats(b.EmbedRows(w, s, bi, b.FromInt32(ids, len(ids)), group, 4))
	if !as(w).dropped {
		t.Fatal("the packed table is still held beside its repack")
	}
	if len(dev) != len(host) {
		t.Fatalf("%d values on the device, %d on the host", len(dev), len(host))
	}
	worst, same := 0.0, 0
	for i := range host {
		if again[i] != dev[i] {
			t.Fatalf("the rows read again from the repack differ at %d", i)
		}
		d := math.Abs(float64(dev[i] - host[i]))
		worst = math.Max(worst, d/math.Max(1e-3, math.Abs(float64(host[i]))))
		if dev[i] == host[i] {
			same++
		}
	}
	if worst > 1e-6 {
		t.Fatalf("the device's rows differ from the host's by up to %.3g relative", worst)
	}
	t.Logf("%d of %d values the same bits, the rest within %.3g relative", same, len(host), worst)
}
