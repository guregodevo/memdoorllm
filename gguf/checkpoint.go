package gguf

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// Where is the file that holds a tensor's bytes and where they lie in it.
func (g *File) Where(name string) (path string, offset, size int64, err error) {
	e, ok := g.index[name]
	if !ok {
		return "", 0, 0, fmt.Errorf("tensor %q not found", name)
	}
	if size, err = g.Size(name); err != nil {
		return "", 0, 0, err
	}
	return g.f.Name(), g.dataStart + e.Offset, size, nil
}

// Where is the file of the set that holds a tensor's bytes and where.
func (s *Set) Where(name string) (path string, offset, size int64, err error) {
	f, err := s.file(name)
	if err != nil {
		return "", 0, 0, err
	}
	return f.Where(name)
}

// Foreign is the format a checkpoint's dtype names a GGUF type under
// (safetensors.ForeignDtype): "GGUF/Q5_K".
const Foreign = "GGUF"

// dtypes are the GGUF types safetensors has too, by its name for them.
var dtypes = map[string]string{"F32": "F32", "F16": "F16", "BF16": "BF16", "F64": "F64", "I8": "I8", "I16": "I16", "I32": "I32", "I64": "I64"}

// Checkpoint is the set's tensors as a checkpoint the loaders read: each
// under its GGUF name (the description's Renames give the names it is read
// by), its shape row-major, its bytes where they lie in the set's files,
// none read. A float or integer type keeps safetensors' name for it; a
// quantized one is "GGUF/" and its type's name, its bytes the packed
// blocks. The set stays open beside it; close both.
func (s *Set) Checkpoint() (*safetensors.File, error) {
	var ts []safetensors.Located
	for _, name := range s.TensorNames() {
		typeName, _, shape, err := s.Info(name)
		if err != nil {
			return nil, err
		}
		path, off, size, err := s.Where(name)
		if err != nil {
			return nil, err
		}
		dtype, ok := dtypes[typeName]
		if !ok {
			dtype = safetensors.ForeignDtype(Foreign, typeName)
		}
		ts = append(ts, safetensors.Located{Name: name, Dtype: dtype, Shape: RowMajorShape(shape), Path: path, Offset: off, Size: size})
	}
	return safetensors.FromLocated(ts)
}

// TypeOf is the GGUF type a checkpoint's dtype names, for a tensor of a
// Checkpoint.
func TypeOf(dtype string) (TensorType, bool) {
	name := dtype
	if format, n, ok := safetensors.Foreign(dtype); ok {
		if format != Foreign {
			return 0, false
		}
		name = n
	}
	for t := TensorType(0); t <= 64; t++ {
		if TypeName(t) == name {
			return t, true
		}
	}
	return 0, false
}
