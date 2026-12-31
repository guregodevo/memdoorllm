// Package qwen implements the Qwen2 model forward pass over engine.Backend,
// one rung at a time. Everything here is backend-agnostic — it never imports
// mlxc or calls C.
package qwen

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// stDType maps a safetensors dtype string to an engine.DType.
func stDType(s string) (engine.DType, error) {
	switch s {
	case "F32":
		return engine.F32, nil
	case "F16":
		return engine.F16, nil
	case "BF16":
		return engine.BF16, nil
	case "I32":
		return engine.I32, nil
	case "U32":
		return engine.U32, nil
	case "U8":
		return engine.U8, nil
	default:
		return 0, fmt.Errorf("unsupported safetensors dtype %q", s)
	}
}

// LoadTensor reads a named tensor from the safetensors file into the backend
// (exported for sibling architecture packages).
func LoadTensor(b engine.Backend, st *safetensors.File, name string) (engine.Tensor, error) {
	return loadTensor(b, st, name)
}

// LoadTensorRows is the rows of a named tensor (its first axis) in the
// order given, as one tensor [len(rows), …]: a projection's rows taken
// apart (a latent attention's kv_b_proj, keys' rows and values').
func LoadTensorRows(b engine.Backend, st *safetensors.File, name string, rows []int) (engine.Tensor, error) {
	dt, shape, raw, err := readWeight(st, name)
	if err != nil {
		return nil, err
	}
	_, _, foreign := safetensors.Foreign(dt)
	var edt engine.DType
	if !foreign {
		if edt, err = stDType(dt); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	if len(shape) == 0 || shape[0] == 0 {
		return nil, fmt.Errorf("%s: shape %v has no rows", name, shape)
	}
	row := len(raw) / shape[0]
	out := make([]byte, 0, row*len(rows))
	for _, r := range rows {
		if r < 0 || r >= shape[0] {
			return nil, fmt.Errorf("%s: row %d of %d", name, r, shape[0])
		}
		out = append(out, raw[r*row:(r+1)*row]...)
	}
	sh := append([]int{len(rows)}, shape[1:]...)
	if foreign { // each row whole blocks of its type, by itself
		return nativeWeight(b, name, dt, out, sh)
	}
	return b.FromRaw(edt, out, sh...), nil
}

// LoadTensorAs is a named tensor read in another shape of as many
// elements: a stack of heads' projections as one projection.
func LoadTensorAs(b engine.Backend, st *safetensors.File, name string, shape ...int) (engine.Tensor, error) {
	dt, sh, raw, err := readWeight(st, name)
	if err != nil {
		return nil, err
	}
	n, m := 1, 1
	for _, d := range sh {
		n *= d
	}
	for _, d := range shape {
		m *= d
	}
	if n != m {
		return nil, fmt.Errorf("%s: shape %v read as %v", name, sh, shape)
	}
	edt, err := stDType(dt)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return b.FromRaw(edt, raw, shape...), nil
}

// loadTensor reads a named tensor from the safetensors file into the backend.
func loadTensor(b engine.Backend, st *safetensors.File, name string) (engine.Tensor, error) {
	dt, shape, raw, err := readWeight(st, name)
	if err != nil {
		return nil, err
	}
	if _, _, foreign := safetensors.Foreign(dt); foreign {
		return nativeWeight(b, name, dt, raw, shape)
	}
	edt, err := stDType(dt)
	if err != nil {
		if dt == "F8_E4M3" && st.FP8BlockSize() > 0 {
			return nil, fmt.Errorf("%s: an fp8 tensor with no %s beside it", name, blockScaleName(name))
		}
		if dt == "F8_E4M3" { // an fp8 weight the description did not read a block size for
			return nil, fmt.Errorf("%s: fp8 weights need the checkpoint's weight_block_size (quantization_config), which its config does not give", name)
		}
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return b.FromRaw(edt, raw, shape...), nil
}

// nativeWeight is a weight a GGUF stores quantized (dtype "GGUF/Q5_K"), on
// the device as its bytes are (engine.NativeWeights).
func nativeWeight(b engine.Backend, name, dt string, raw []byte, shape []int) (engine.Tensor, error) {
	typ, ok := gguf.TypeOf(dt)
	if !ok {
		return nil, fmt.Errorf("%s: dtype %s is no GGUF type", name, dt)
	}
	nw, ok := b.(engine.NativeWeights)
	if !ok {
		return nil, fmt.Errorf("%s: a %s weight on a backend that holds none as it is stored", name, dt)
	}
	w, err := nw.GGUFWeight(int(typ), raw, shape...)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return w, nil
}

// readWeight is a tensor's bytes as the backend will hold them: an fp8
// weight with block scales the description names (SetFP8Block) is decoded
// to BF16 here, so every reader (a whole weight, some rows, one reshaping)
// sees one layout.
func readWeight(st *safetensors.File, name string) (string, []int, []byte, error) {
	if bs := st.FP8BlockSize(); bs > 0 && isFP8Weight(st, name) {
		shape, enc, err := fp8BF16(st, name, bs)
		return "BF16", shape, enc, err
	}
	return st.Get(name)
}

// QuantEmbedding is an affine-quantized embedding table (weight/scales/biases),
// or a plain one (Scales nil: a checkpoint that left it unquantized, as
// StableLM 2's MLX conversion does).
type QuantEmbedding struct {
	Weight, Scales, Biases engine.Tensor
	GroupSize, Bits        int
}

// LoadQuantEmbedding loads the three quantized tensors under prefix
// (e.g. "model.embed_tokens").
func LoadQuantEmbedding(b engine.Backend, st *safetensors.File, prefix string, groupSize, bits int) (*QuantEmbedding, error) {
	w, err := loadTensor(b, st, prefix+".weight")
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err != nil {
		return &QuantEmbedding{Weight: w}, nil // not quantized
	}
	s, err := loadTensor(b, st, prefix+".scales")
	if err != nil {
		return nil, err
	}
	bi, err := loadTensor(b, st, prefix+".biases")
	if err != nil {
		return nil, err
	}
	return &QuantEmbedding{Weight: w, Scales: s, Biases: bi, GroupSize: groupSize, Bits: bits}, nil
}

// LoadQuantEmbeddingRows is LoadQuantEmbedding with each of its tensors
// given rows rows, those past the checkpoint's copies of its row 0: a
// token past the table reads row 0 (Gemma 3n's per-layer inputs for the
// tokens past vocab_size_per_layer_input), and no lookup reads past it.
func LoadQuantEmbeddingRows(b engine.Backend, st *safetensors.File, prefix string, groupSize, bits, rows int) (*QuantEmbedding, error) {
	load := func(name string) (engine.Tensor, error) {
		dt, shape, raw, err := st.Get(name)
		if err != nil {
			return nil, err
		}
		edt, err := stDType(dt)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if len(shape) != 2 || shape[0] == 0 || shape[0] > rows {
			return nil, fmt.Errorf("%s: shape %v, a table of at most %d rows", name, shape, rows)
		}
		if shape[0] < rows {
			row := raw[:len(raw)/shape[0]]
			padded := make([]byte, 0, len(row)*rows)
			padded = append(padded, raw...)
			for i := shape[0]; i < rows; i++ {
				padded = append(padded, row...)
			}
			raw, shape = padded, []int{rows, shape[1]}
		}
		return b.FromRaw(edt, raw, shape...), nil
	}
	w, err := load(prefix + ".weight")
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err != nil {
		return &QuantEmbedding{Weight: w}, nil // not quantized
	}
	s, err := load(prefix + ".scales")
	if err != nil {
		return nil, err
	}
	bi, err := load(prefix + ".biases")
	if err != nil {
		return nil, err
	}
	return &QuantEmbedding{Weight: w, Scales: s, Biases: bi, GroupSize: groupSize, Bits: bits}, nil
}

// Forward gathers the quantized rows for ids and dequantizes them, yielding
// [len(ids), hidden] — matching mlx-lm's QuantizedEmbedding.
func (e *QuantEmbedding) Forward(b engine.Backend, ids engine.Tensor) engine.Tensor {
	if e.Scales == nil {
		return b.Cast(b.TakeAxis(e.Weight, ids, 0), engine.F32)
	}
	if er, ok := b.(engine.EmbedRower); ok {
		if out := er.EmbedRows(e.Weight, e.Scales, e.Biases, ids, e.GroupSize, e.Bits); out != nil {
			return out
		}
	}
	w := b.TakeAxis(e.Weight, ids, 0)
	s := b.TakeAxis(e.Scales, ids, 0)
	bi := b.TakeAxis(e.Biases, ids, 0)
	return b.Dequantize(w, s, bi, e.GroupSize, e.Bits)
}

// AsLinear uses the embedding table as the (tied) output projection:
// x @ Wᵀ -> logits over the vocabulary.
func (e *QuantEmbedding) AsLinear(b engine.Backend, x engine.Tensor) engine.Tensor {
	if e.Scales == nil {
		// An unquantized table [vocab, hidden] is the head's weight as it
		// lies: multiplied in place where the backend can (engine.DenseLinear).
		// Cast to f32 and transposed, each step copied the table three times
		// before reading it: Marlin-4B's bf16 checkpoint, a table of 1.27 GB,
		// spent 21 ms of a 40 ms step on it (RTX 3090, finding 478).
		if d, ok := b.(engine.DenseLinear); ok {
			return d.LinearW(x, e.Weight)
		}
		w := b.Cast(e.Weight, engine.F32)
		return b.MatMul(x, b.Transpose(w, 1, 0))
	}
	return b.QuantMatmul(x, e.Weight, e.Scales, e.Biases, true, e.GroupSize, e.Bits)
}

// TensorFrom puts a tensor read from a safetensors file into the backend.
func TensorFrom(b engine.Backend, e safetensors.Entry) (engine.Tensor, error) {
	edt, err := stDType(e.Dtype)
	if err != nil {
		return nil, err
	}
	return b.FromRaw(edt, e.Raw, e.Shape...), nil
}
