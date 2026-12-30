package safetensors

import (
	"fmt"
	"os"
	"strings"
)

// Located is a tensor whose bytes lie in a file that is not a safetensors
// file (a GGUF): its name, dtype and shape as a File gives them (the shape
// row-major), and where the bytes are.
type Located struct {
	Name, Dtype  string
	Shape        []int
	Path         string
	Offset, Size int64
}

// ForeignDtype is the dtype of a tensor stored in a type safetensors has
// not: prefix and the type's name in its own format ("GGUF/IQ2_XXS"). Its
// bytes are read as they are stored (Get, Map; a row with ReadStackedRow,
// where the format stores each row by itself), and nothing here decodes
// them.
func ForeignDtype(prefix, name string) string { return prefix + "/" + name }

// Foreign is a foreign dtype's format and type name ("GGUF", "IQ2_XXS").
func Foreign(dtype string) (format, name string, ok bool) {
	format, name, ok = strings.Cut(dtype, "/")
	return format, name, ok && format != "" && name != ""
}

// FromLocated is a File over tensors that lie in other files: every reader
// of a checkpoint reads them through it as it reads a safetensors file's.
// Each file is opened once and checked to hold the bytes its tensors name.
func FromLocated(tensors []Located) (*File, error) {
	f := &File{index: map[string]entry{}}
	shards := map[string]int{}
	sizes := map[string]int64{}
	for _, t := range tensors {
		if _, dup := f.index[t.Name]; dup {
			f.Close()
			return nil, fmt.Errorf("duplicate tensor %q", t.Name)
		}
		si, ok := shards[t.Path]
		if !ok {
			file, err := os.Open(t.Path)
			if err != nil {
				f.Close()
				return nil, err
			}
			si = len(f.shards)
			shards[t.Path] = si
			f.shards = append(f.shards, shard{f: file})
			st, err := file.Stat()
			if err != nil {
				f.Close()
				return nil, err
			}
			sizes[t.Path] = st.Size()
		}
		n := int64(1)
		for _, d := range t.Shape {
			n *= int64(d)
		}
		if w := int64(dtypeSize(t.Dtype)); w == 0 {
			if _, _, ok := Foreign(t.Dtype); !ok {
				f.Close()
				return nil, fmt.Errorf("tensor %q: dtype %q", t.Name, t.Dtype)
			}
		} else if n*w != t.Size {
			f.Close()
			return nil, fmt.Errorf("tensor %q: %s %v is %d bytes, not %d", t.Name, t.Dtype, t.Shape, n*w, t.Size)
		}
		if t.Offset < 0 || t.Size < 0 || t.Offset+t.Size > sizes[t.Path] {
			f.Close()
			return nil, fmt.Errorf("tensor %q: bytes %d to %d of %s, a file of %d", t.Name, t.Offset, t.Offset+t.Size, t.Path, sizes[t.Path])
		}
		f.index[t.Name] = entry{Dtype: t.Dtype, Shape: append([]int(nil), t.Shape...), DataOffsets: [2]int64{t.Offset, t.Offset + t.Size}, shard: si}
	}
	return f, nil
}
