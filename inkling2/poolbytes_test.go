package inkling2

import "testing"

// THE POOLS' BYTES ARE INKLING 2 MINI'S MEASURED ONES: 160 MiB of rings a
// row (40 sliding visits of a 1,024-token window) and 32 KiB a token a row
// (8 full visits of 8 key heads of 128, f16), the room past the longest
// reply rounded as poolRows rounds it. Under ring fit a ring of a reply
// that ends before the window has room for it and one, by ringPad: 64
// slots, 10 MiB, for a reply of 40 tokens.
func TestThePoolsBytesAreTheRingsAndTheFullVisitsRoom(t *testing.T) {
	cfg := Config{Layers: 24, KVHeads: 8, HeadDim: 128, SWAKVHeads: 8, SWAHeadDim: 128, Window: 1024,
		CoreStart: 6, CoreEnd: 18, Passes: 3, Local: map[int]bool{}}
	m := &Model{Cfg: cfg}
	for i := 0; i < cfg.Layers; i++ {
		sliding := i%6 != 5
		cfg.Local[i] = sliding
		m.Layers = append(m.Layers, &Layer{Sliding: sliding})
	}
	t.Setenv("MEMDOORLLM_POOL_SPARE", "512")
	const ring, token = 160 << 20, 32 << 10
	for _, c := range []struct {
		fit                 string
		rows, longest, room int
		ring                int64
	}{
		{"0", 1, 1, 768, ring},
		{"0", 20, 16684, 17408, ring},
		{"0", 40, 1612, 2304, ring},
		{"0", 64, 600, 1280, ring},
		{"1", 1, 40, 768, 10 << 20},
		{"1", 64, 600, 1280, 95 << 20},
		{"1", 40, 1612, 2304, ring},
	} {
		t.Setenv("MEMDOORLLM_INKLING_RING_FIT", c.fit)
		want := int64(c.rows) * (c.ring + int64(c.room)*token)
		if got := m.PoolBytes(c.rows, c.longest); got != want {
			t.Errorf("ring fit %s, %d rows of up to %d tokens: %d bytes, want %d", c.fit, c.rows, c.longest, got, want)
		}
	}
}
