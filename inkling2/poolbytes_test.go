package inkling2

import "testing"

// THE POOLS' BYTES ARE INKLING 2 MINI'S MEASURED ONES: 160 MiB of rings a
// row (40 sliding visits of a 1,024-token window) and 32 KiB a token a row
// (8 full visits of 8 key heads of 128, f16), the room past the longest
// reply rounded as poolRows rounds it.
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
	for _, c := range []struct{ rows, longest, room int }{
		{1, 1, 768},
		{20, 16684, 17408},
		{40, 1612, 2304},
	} {
		want := int64(c.rows) * (ring + int64(c.room)*token)
		if got := m.PoolBytes(c.rows, c.longest); got != want {
			t.Errorf("%d rows of up to %d tokens: %d bytes, want %d", c.rows, c.longest, got, want)
		}
	}
}
