package gguf

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// q5kTable is rows × 256 values as Q5_K blocks (the golden blocks, repeated
// with each row's first quant byte changed so that no two rows are the same),
// and what they decode to.
func q5kTable(t *testing.T, rows int) (raw []byte, vals []float32) {
	t.Helper()
	blocks := GoldenBlocks()[TensorQ5_K]
	for r := 0; r < rows; r++ {
		b := append([]byte(nil), blocks[r%goldenBlocks*176:][:176]...)
		b[48] = byte(r)
		raw = append(raw, b...)
	}
	vals, err := Dequantize(TensorQ5_K, raw)
	if err != nil {
		t.Fatal(err)
	}
	return raw, vals
}

// TestRowsReadsOnlyTheRowsAsked: rows of a quantized table, in any order and
// twice, are the rows of the whole tensor decoded; the first, the last and one
// past the last are the edges.
func TestRowsReadsOnlyTheRowsAsked(t *testing.T) {
	const rows = 37
	raw, all := q5kTable(t, rows)
	path := filepath.Join(t.TempDir(), "table.gguf")
	writeGGUF(t, path, nil, []synTensor{
		{"pad", TensorF32, []int{3}, f32Bytes(1, 2, 3)},
		{"table", TensorQ5_K, []int{256, rows}, raw},
		{"narrow", TensorF32, []int{2, 3}, f32Bytes(1, 2, 3, 4, 5, 6)},
		{"cube", TensorF32, []int{1, 1, 2}, f32Bytes(1, 2)},
		{"half", TensorQ8_0, []int{48, 2}, make([]byte, 3*34)},
	}, 32)
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	ask := []int{36, 0, 5, 5, 20}
	got, width, err := g.Rows("table", ask)
	if err != nil || width != 256 || len(got) != len(ask)*256 {
		t.Fatalf("Rows: %d values of width %d, %v", len(got), width, err)
	}
	for i, r := range ask {
		for j := 0; j < 256; j++ {
			if math.Float32bits(got[i*256+j]) != math.Float32bits(all[r*256+j]) {
				t.Fatalf("row %d value %d: %g, the whole tensor has %g", r, j, got[i*256+j], all[r*256+j])
			}
		}
	}
	if got[0] == got[256] && got[1] == got[257] && got[2] == got[258] {
		t.Error("rows 36 and 0 read the same: the test's rows do not differ")
	}
	if v, w, err := g.Rows("narrow", []int{2, 0}); err != nil || w != 2 || fmt.Sprint(v) != "[5 6 1 2]" {
		t.Errorf("rows of an f32 tensor: %v width %d, %v", v, w, err)
	}
	if size, err := g.Size("table"); err != nil || size != rows*176 {
		t.Errorf("Size(table) = %d, %v; want %d", size, err, rows*176)
	}
	for name, want := range map[string]string{"table": "row 37 of 37", "cube": "3 dimensions", "half": "not whole Q8_0 blocks", "none": "not found"} {
		if _, _, err := g.Rows(name, []int{37}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Rows(%s, 37) error = %v, want %q", name, err, want)
		}
	}
	if _, _, err := g.Rows("table", []int{-1}); err == nil {
		t.Error("row -1 was read")
	}
}

// writeSplit writes a model as llama.cpp splits one: shard 1 with the
// metadata and no tensor, the tensors in the shards after it.
func writeSplit(t *testing.T, dir string, shards [][]synTensor, declared uint64) string {
	t.Helper()
	n := len(shards) + 1
	name := func(i int) string { return filepath.Join(dir, fmt.Sprintf("m-%05d-of-%05d.gguf", i, n)) }
	writeGGUF(t, name(1), [][2]any{{"general.name", "m"}, {"split.no", uint32(0)}, {"split.count", uint32(n)},
		{"split.tensors.count", declared}}, nil, 32)
	for i, ts := range shards {
		writeGGUF(t, name(i+2), [][2]any{{"split.no", uint32(i + 1)}, {"split.count", uint32(n)}}, ts, 32)
	}
	return name(1)
}

// TestOpenSetReadsAShardedModelAsOne: every tensor is found in its shard,
// whichever shard the path names, and the metadata is the first shard's.
func TestOpenSetReadsAShardedModelAsOne(t *testing.T) {
	raw, all := q5kTable(t, 4)
	first := writeSplit(t, t.TempDir(), [][]synTensor{
		{{"a", TensorF32, []int{2}, f32Bytes(1, 2)}, {"b", TensorF32, []int{1}, f32Bytes(3)}},
		{{"table", TensorQ5_K, []int{256, 4}, raw}},
	}, 3)
	for _, path := range []string{first, strings.Replace(first, "00001-of", "00003-of", 1)} {
		s, err := OpenSet(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprint(s.TensorNames()); got != "[a b table]" {
			t.Errorf("tensors %s", got)
		}
		if s.Metadata()["general.name"] != "m" {
			t.Errorf("metadata %v", s.Metadata())
		}
		if v, _, err := s.F32("b"); err != nil || fmt.Sprint(v) != "[3]" {
			t.Errorf("b = %v, %v", v, err)
		}
		if v, _, err := s.Rows("table", []int{3}); err != nil || v[7] != all[3*256+7] {
			t.Errorf("a row of the last shard: %v", err)
		}
		if name, typ, shape, err := s.Info("table"); err != nil || name != "Q5_K" || typ != TensorQ5_K || fmt.Sprint(shape) != "[256 4]" {
			t.Errorf("Info(table) = %s %v, %v", name, shape, err)
		}
		if size, err := s.Size("table"); err != nil || size != 4*176 {
			t.Errorf("Size(table) = %d, %v", size, err)
		}
		if !s.Has("a") || s.Has("c") {
			t.Error("Has")
		}
		if _, _, _, err := s.Raw("c"); err == nil {
			t.Error("a tensor in no shard was read")
		}
		s.Close()
	}
}

// TestOpenSetOfOneFile: a model in one file is a set of one, whatever its name.
func TestOpenSetOfOneFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "one.gguf")
	writeGGUF(t, path, [][2]any{{"general.name", "one"}}, []synTensor{{"a", TensorF32, []int{1}, f32Bytes(7)}}, 32)
	s, err := OpenSet(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if v, _, err := s.F32("a"); err != nil || fmt.Sprint(v) != "[7]" {
		t.Errorf("a = %v, %v", v, err)
	}
}

// TestOpenSetRefusesAnIncompleteSplit: a missing shard, a shard under another's
// name, a tensor in two shards and a short tensor count each fail by name; a
// model short of a shard must not load short of its layers.
func TestOpenSetRefusesAnIncompleteSplit(t *testing.T) {
	a := synTensor{"a", TensorF32, []int{1}, f32Bytes(1)}
	b := synTensor{"b", TensorF32, []int{1}, f32Bytes(2)}
	cases := []struct {
		name    string
		shards  [][]synTensor
		count   uint64
		rename  [2]string
		wantErr string
	}{
		{"a shard missing", [][]synTensor{{a}, {b}}, 2, [2]string{"00003-of-00003", "gone"}, "no such file"},
		{"a shard under another's name", [][]synTensor{{a}, {b}}, 2, [2]string{"swap", ""}, "its metadata says shard"},
		{"a tensor twice", [][]synTensor{{a}, {a}}, 2, [2]string{}, "earlier shard"},
		{"a tensor short", [][]synTensor{{a}, {b}}, 3, [2]string{}, "declares 3 tensors"},
	}
	for _, c := range cases {
		dir := t.TempDir()
		first := writeSplit(t, dir, c.shards, c.count)
		switch c.rename[0] {
		case "swap":
			two, three := strings.Replace(first, "00001-of", "00002-of", 1), strings.Replace(first, "00001-of", "00003-of", 1)
			mustRename(t, two, two+".tmp")
			mustRename(t, three, two)
			mustRename(t, two+".tmp", three)
		case "":
		default:
			p := strings.Replace(first, "00001-of-00003", c.rename[0], 1)
			mustRename(t, p, p+"."+c.rename[1])
		}
		if s, err := OpenSet(first); err == nil || !strings.Contains(err.Error(), c.wantErr) {
			t.Errorf("%s: error = %v, want %q", c.name, err, c.wantErr)
			if s != nil {
				s.Close()
			}
		}
	}
}

func mustRename(t *testing.T, from, to string) {
	t.Helper()
	if err := os.Rename(from, to); err != nil {
		t.Fatal(err)
	}
}
