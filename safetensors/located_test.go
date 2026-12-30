package safetensors

import (
	"os"
	"path/filepath"
	"testing"
)

// Tensors that lie in another file are read as a safetensors file's are,
// and one the file does not hold, or of a size its shape does not give, is
// refused.
func TestFromLocatedReadsWhereTheBytesLie(t *testing.T) {
	path := filepath.Join(t.TempDir(), "blob")
	if err := os.WriteFile(path, []byte("....abcdefgh0123456789AB"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := FromLocated([]Located{
		{Name: "a", Dtype: "I16", Shape: []int{2, 2}, Path: path, Offset: 4, Size: 8},
		{Name: "q", Dtype: "GGUF/Q4_K", Shape: []int{3, 64}, Path: path, Offset: 12, Size: 12},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if d, sh, raw, err := f.Get("a"); err != nil || d != "I16" || len(sh) != 2 || string(raw) != "abcdefgh" {
		t.Errorf("a: %s %v %q %v", d, sh, raw, err)
	}
	row := make([]byte, 4)
	if err := f.ReadStackedRow("q", 2, row); err != nil || string(row) != "89AB" {
		t.Errorf("q's last row: %q %v", row, err)
	}
	if format, name, ok := Foreign("GGUF/Q4_K"); !ok || format != "GGUF" || name != "Q4_K" {
		t.Errorf("Foreign: %s %s %v", format, name, ok)
	}
	if _, _, ok := Foreign("F32"); ok {
		t.Error("F32 read as a foreign dtype")
	}
	for what, ts := range map[string][]Located{
		"past the file's end":            {{Name: "a", Dtype: "GGUF/Q4_K", Shape: []int{1}, Path: path, Offset: 20, Size: 5}},
		"a size its shape does not give": {{Name: "a", Dtype: "F32", Shape: []int{3}, Path: path, Offset: 0, Size: 8}},
		"an unknown dtype":               {{Name: "a", Dtype: "Q4_K", Shape: []int{1}, Path: path, Offset: 0, Size: 4}},
		"a name twice":                   {{Name: "a", Dtype: "U8", Shape: []int{1}, Path: path, Size: 1}, {Name: "a", Dtype: "U8", Shape: []int{1}, Path: path, Size: 1}},
		"a file not there":               {{Name: "a", Dtype: "U8", Shape: []int{1}, Path: path + "x", Size: 1}},
	} {
		if g, err := FromLocated(ts); err == nil {
			g.Close()
			t.Errorf("%s: opened", what)
		}
	}
}
