package gguf

import "fmt"

// Size is the bytes a tensor's data takes in the file.
func (g *File) Size(name string) (int64, error) {
	e, ok := g.index[name]
	if !ok {
		return 0, fmt.Errorf("tensor %q not found", name)
	}
	blk, ok := typeBlock(e.Type)
	if !ok {
		return 0, fmt.Errorf("tensor %q: %s is not a type this reader dequantizes", name, TypeName(e.Type))
	}
	n := int64(1)
	for _, d := range e.Shape {
		n *= int64(d)
	}
	return (n + int64(blk.values) - 1) / int64(blk.values) * int64(blk.bytes), nil
}

// Rows reads rows of a tensor of two dimensions and decodes them: len(rows)
// × width values, in the order asked, and the width. Nothing else of the
// tensor is read, so a table far larger than memory (a lookup table of
// hundreds of millions of rows, kept on disk) costs one read of a row's bytes
// for each row.
//
// A row is the tensor's first GGUF dimension (Info: the contiguous one), and
// must be a whole number of the type's blocks, which is how ggml quantizes a
// matrix: each row by itself.
func (g *File) Rows(name string, rows []int) ([]float32, int, error) {
	e, ok := g.index[name]
	if !ok {
		return nil, 0, fmt.Errorf("tensor %q not found", name)
	}
	blk, ok := typeBlock(e.Type)
	if !ok {
		return nil, 0, fmt.Errorf("tensor %q: %s is not a type this reader dequantizes", name, TypeName(e.Type))
	}
	if len(e.Shape) != 2 {
		return nil, 0, fmt.Errorf("tensor %q has %d dimensions: rows are read of a tensor of two", name, len(e.Shape))
	}
	width, count := e.Shape[0], e.Shape[1]
	if width%blk.values != 0 {
		return nil, 0, fmt.Errorf("tensor %q: a row of %d values is not whole %s blocks (%d)", name, width, TypeName(e.Type), blk.values)
	}
	rowBytes := width / blk.values * blk.bytes
	out := make([]float32, 0, len(rows)*width)
	buf := make([]byte, rowBytes)
	for _, r := range rows {
		if r < 0 || r >= count {
			return nil, 0, fmt.Errorf("tensor %q: row %d of %d", name, r, count)
		}
		if _, err := g.f.ReadAt(buf, g.dataStart+e.Offset+int64(r)*int64(rowBytes)); err != nil {
			return nil, 0, fmt.Errorf("read tensor %q row %d: %w", name, r, err)
		}
		vals, err := Dequantize(e.Type, buf)
		if err != nil {
			return nil, 0, fmt.Errorf("tensor %q: %w", name, err)
		}
		out = append(out, vals...)
	}
	return out, width, nil
}
