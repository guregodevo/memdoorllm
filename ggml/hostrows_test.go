//go:build ggml

package ggml

import "testing"

// ROWS KEPT ON THE HOST ARE THE ROWS READ.
//
// MEMDOORLLM_GGML_HOST_ROWS=1 keeps an embedding row read to the host on the
// weight: the rows dequantized a second time, from the host, are the rows
// read from the device.
func TestRowsKeptOnTheHostAreTheRowsRead(t *testing.T) {
	g := New()
	defer g.Close()
	const rows, words, groups = 6, 4, 2
	w := as(g.FromInt32([]int32{
		0x12345678, -0x1234568, 0x0f0f0f0f, 0x7f00ff00,
		0x11111111, 0x22222222, 0x33333333, 0x44444444,
		-1, 0, 0x01020304, 0x0a0b0c0d,
		0x55555555, 0x66666666, 0x77777777, -0x77777778,
		0x13579bdf, 0x2468ace0, 0x0, 0x1,
		0x7fffffff, 0x10000000, 0x01000000, 0x00100000,
	}, rows, words))
	sc := as(g.FromFloats(rnd(rows*groups, 3), rows, groups))
	bi := as(g.FromFloats(rnd(rows*groups, 5), rows, groups))
	ids := []int32{4, 1, 4, 0, 5, 1}
	t.Setenv("MEMDOORLLM_GGML_HOST_ROWS", "0")
	read := dequantRows(w, sc, bi, ids, 16, 4)
	t.Setenv("MEMDOORLLM_GGML_HOST_ROWS", "1")
	first := dequantRows(w, sc, bi, ids, 16, 4)
	if len(w.hostRows) != 4 {
		t.Fatalf("%d rows kept, want 4", len(w.hostRows))
	}
	kept := dequantRows(w, sc, bi, ids, 16, 4)
	for i := range read {
		if first[i] != read[i] || kept[i] != read[i] {
			t.Fatalf("value %d: read %g, first %g, kept %g", i, read[i], first[i], kept[i])
		}
	}
}
