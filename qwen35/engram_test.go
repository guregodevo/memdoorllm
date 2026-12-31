package qwen35

import (
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/gguf"
)

func lookupTable(tb testing.TB) (engramTable, *blocks.EngramDims) {
	tb.Helper()
	d, _, st, err := blocks.OpenGGUF("../deepseek41/testdata/lookup/model.gguf")
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { st.Close() })
	t, err := openEngramTable(st, d.Prefix+d.EngramTable.Path+".weight")
	if err != nil {
		tb.Fatal(err)
	}
	return t, d.Engram
}

// A row read where it lies is the row package gguf decodes of the file: the
// table's rows by their number, each of them, none read as another's.
func TestTheLookupsRowsAreTheFiles(t *testing.T) {
	table, dims := lookupTable(t)
	set, err := gguf.OpenSet("../deepseek41/testdata/lookup/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	all := make([]int, table.rows)
	for i := range all {
		all[i] = i
	}
	want, width, err := set.Rows("per_layer_token_embd.weight", all)
	if err != nil || width != table.width || width != dims.Width {
		t.Fatalf("rows %d wide, the table's %d, the lookup's %d: %v", width, table.width, dims.Width, err)
	}
	got := make([]float32, width)
	for r := range all {
		if err := table.row(r, got); err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if v != want[r*width+i] {
				t.Fatalf("row %d value %d: %g, the file's %g", r, i, v, want[r*width+i])
			}
		}
	}
	if err := table.row(table.rows, got); err == nil {
		t.Error("a row past the table's last was read")
	}
}

// BenchmarkLookupRows is the host's work for one token of the real model:
// its two lookup layers read 24 rows each, 256 values in Q5_K, hashed and
// decoded. (A row not in memory yet is a read of the disk besides, which a
// file of kilobytes does not show.)
func BenchmarkLookupRows(b *testing.B) {
	table, dims := lookupTable(b)
	const layers, heads = 2, 24 // the real model's
	rows := make([]int, (dims.N-1)*dims.PerN)
	out := make([]float32, table.width)
	before := []int32{3, 7, 11}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for l := 0; l < layers; l++ {
			engramRows(dims, l, int32(i%40), before, rows)
			for h := 0; h < heads; h++ {
				if err := table.row(rows[h%len(rows)], out); err != nil {
					b.Fatal(err)
				}
			}
		}
	}
}
