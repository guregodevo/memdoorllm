package qwen

import (
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// isFP8Weight is whether the tensor called name (a ....weight) holds fp8
// weights with a block scale each: an F8_E4M3 .weight beside its
// .weight_scale_inv (the block-scaled fp8 layout). The dtype of the tensor
// decides, so a checkpoint that keeps some weights wide reads those as they
// are.
func isFP8Weight(st *safetensors.File, name string) bool {
	dt, _, err := st.Info(name)
	if err != nil || dt != "F8_E4M3" {
		return false
	}
	_, _, err = st.Info(blockScaleName(name))
	return err == nil
}

// HasFP8 is whether base's weights are fp8 with block scales, base being a
// projection's name without .weight (engine.LoadFP8 takes the .weight name).
func HasFP8(st *safetensors.File, base string) bool {
	return isFP8Weight(st, base+".weight")
}

// blockScaleName is the name of the block scales beside a .weight tensor.
func blockScaleName(weight string) string {
	return strings.TrimSuffix(weight, ".weight") + ".weight_scale_inv"
}

// fp8BF16 decodes an fp8 weight with its block scales to bf16 bytes of the
// same shape: value = e4m3(byte) × its block's scale (one f32 a block of
// block×block weights; the last block of a row or column may be short).
// The block side comes from the description (blocks.Model.FP8Block:
// quantization_config.weight_block_size): 0 is refused, not assumed.
func fp8BF16(st *safetensors.File, weight string, block int) ([]int, []byte, error) {
	if block <= 0 {
		return nil, nil, fmt.Errorf("%s: fp8 weights need the checkpoint's weight_block_size (quantization_config), which its config does not give", weight)
	}
	dt, shape, raw, err := st.Get(weight)
	if err != nil {
		return nil, nil, err
	}
	if dt != "F8_E4M3" {
		return nil, nil, fmt.Errorf("%s: %s, not F8_E4M3", weight, dt)
	}
	sdt, _, sraw, err := st.Get(blockScaleName(weight))
	if err != nil {
		return nil, nil, err
	}
	scales, err := safetensors.DecodeFloats(sdt, sraw)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", blockScaleName(weight), err)
	}
	n := len(shape)
	if n < 2 {
		return nil, nil, fmt.Errorf("%s: shape %v, a weight of at least two dimensions", weight, shape)
	}
	lead, out, in := 1, shape[n-2], shape[n-1]
	for _, d := range shape[:n-2] {
		lead *= d
	}
	bsOut, bsIn := (out+block-1)/block, (in+block-1)/block
	if want := lead * bsOut * bsIn; len(scales) != want {
		return nil, nil, fmt.Errorf("%s: %d scales, %d lead items with %d×%d blocks (block %d) are %d",
			blockScaleName(weight), len(scales), lead, bsOut, bsIn, block, want)
	}
	if len(raw) != lead*out*in {
		return nil, nil, fmt.Errorf("%s: %d bytes of F8_E4M3 for shape %v", weight, len(raw), shape)
	}
	enc := make([]byte, 2*len(raw))
	// One row of one lead item at a time, over every core: a weight of two
	// dimensions (lead 1) is decoded on all of them too.
	rows := lead * out
	work := func(r int) {
		l, o := r/out, r%out
		srow, wrow := l*bsOut*bsIn+(o/block)*bsIn, r*in
		for i := 0; i < in; i++ {
			h := f32ToBF16bits(safetensors.E4M3(raw[wrow+i]) * scales[srow+i/block])
			enc[2*(wrow+i)], enc[2*(wrow+i)+1] = byte(h), byte(h>>8)
		}
	}
	workers := min(runtime.NumCPU(), rows)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for r := w * rows / workers; r < (w+1)*rows/workers; r++ {
				work(r)
			}
		}(w)
	}
	wg.Wait()
	return shape, enc, nil
}

// LoadFP8 reads an fp8 weight with its block scales (a ....weight name) and
// returns it dequantized as BF16, of the same shape.
func LoadFP8(b engine.Backend, st *safetensors.File, weight string, block int) (engine.Tensor, error) {
	shape, enc, err := fp8BF16(st, weight, block)
	if err != nil {
		return nil, err
	}
	return b.FromRaw(engine.BF16, enc, shape...), nil
}

// f32ToBF16bits is v as bf16, rounded to nearest even.
func f32ToBF16bits(v float32) uint16 {
	x := math.Float32bits(v)
	if v != v { // NaN: kept one, whatever its payload
		return uint16(x>>16) | 0x40
	}
	x += 0x7fff + (x>>16)&1
	return uint16(x >> 16)
}
