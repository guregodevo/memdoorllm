//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
)

// GGUFWeight is a weight as a GGUF file stores it, on the device as it is: a
// tensor of ggml's type typ (the number the file gives) holding the file's
// bytes, so its matmuls run on ggml's kernels for that type and nothing is
// decoded or packed again. shape is row-major, [out, in] or [experts, out,
// in]: a GGUF shape reversed (gguf.RowMajorShape). The weight is kept
// (pinned) until the backend closes.
//
// It refuses what ggml would abort on: a type ggml does not know, a row that
// is not whole blocks of the type, bytes that are not the tensor's size.
func (b *Backend) GGUFWeight(typ int, raw []byte, shape ...int) (engine.Tensor, error) {
	if typ < 0 || typ >= int(C.GGML_TYPE_COUNT) {
		return nil, fmt.Errorf("ggml has no type %d", typ)
	}
	t := C.enum_ggml_type(typ)
	blk, size := int(C.ggml_blck_size(t)), int(C.ggml_type_size(t))
	if blk <= 0 || size <= 0 {
		return nil, fmt.Errorf("ggml has no type %d", typ)
	}
	name := C.GoString(C.ggml_type_name(t))
	if len(shape) < 2 || len(shape) > 4 {
		return nil, fmt.Errorf("a %s weight of shape %v: 2 to 4 dimensions", name, shape)
	}
	in := shape[len(shape)-1]
	if in <= 0 || in%blk != 0 {
		return nil, fmt.Errorf("a %s weight of shape %v: a row of %d is not whole blocks of %d", name, shape, in, blk)
	}
	if want := numel(shape) / blk * size; len(raw) != want {
		return nil, fmt.Errorf("a %s weight of shape %v is %d bytes, not %d", name, shape, want, len(raw))
	}
	w := b.newWeight(t, append([]int(nil), shape...), raw, name+" weight")
	w.native = true
	return w, nil
}

// GatherWeightMatmul is the expert matmul over a stack GGUFWeight loaded,
// [experts, out, in]: x's rows for a token times each expert ids names for
// it, as GatherModeMatmul gives for a stack it packed.
func (b *Backend) GatherWeightMatmul(x, w, ids engine.Tensor) engine.Tensor {
	q := as(w)
	return b.gatherStack(x, q, q, nil, ids)
}
