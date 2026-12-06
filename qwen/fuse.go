package qwen

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"slices"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// FuseProjections is MEMDOORLLM_FUSE_PROJ=1: the projections of one input are
// loaded as one linear layer, their output rows one after the other, and
// read in one matmul (LoadQuantLinearRows). A decode step of Qwen3.8-27B at
// 20 rows made ~500 matmuls; the recurrent layers' a and b projections, 48
// output rows each, were 96 of them and 3.4 ms of a 30 ms step on an RTX
// 5090, ggml spreading each over every SM and adding the parts back.
var FuseProjections = envvar.Getenv("MEMDOORLLM_FUSE_PROJ") == "1"

// LoadQuantLinearRows loads the quantized weight triplets under prefixes as
// one linear layer whose output rows are theirs in order, and returns each
// one's rows. The parts are joined on the host, so the device holds them
// once. An error when they differ in anything but their output rows.
func LoadQuantLinearRows(b engine.Backend, st *safetensors.File, prefixes []string, groupSize, bits int) (*QuantLinear, []int, error) {
	var rows []int
	join := func(suffix string) (engine.Tensor, error) {
		var dt string
		var shape []int
		var raw []byte
		for i, p := range prefixes {
			d, s, r, err := st.Get(p + suffix)
			if err != nil {
				return nil, err
			}
			if i == 0 {
				dt, shape = d, slices.Clone(s)
				raw = make([]byte, 0, len(r)*len(prefixes))
			} else {
				if d != dt || len(s) != len(shape) || !slices.Equal(s[1:], shape[1:]) {
					return nil, fmt.Errorf("%s%s: %s %v does not join %s%s: %s %v", p, suffix, d, s, prefixes[0], suffix, dt, shape)
				}
				shape[0] += s[0]
			}
			if suffix == ".weight" {
				rows = append(rows, s[0])
			}
			raw = append(raw, r...)
		}
		edt, err := stDType(dt)
		if err != nil {
			return nil, err
		}
		return b.FromRaw(edt, raw, shape...), nil
	}
	w, err := join(".weight")
	if err != nil {
		return nil, nil, err
	}
	s, err := join(".scales")
	if err != nil {
		return nil, nil, err
	}
	qb, err := join(".biases")
	if err != nil {
		return nil, nil, err
	}
	return &QuantLinear{Weight: w, Scales: s, Biases: qb, GroupSize: groupSize, Bits: bits}, rows, nil
}

// SplitLast cuts y along its last axis into parts of the given widths.
func SplitLast(b engine.Backend, y engine.Tensor, widths []int) []engine.Tensor {
	axis := len(y.Shape()) - 1
	out := make([]engine.Tensor, len(widths))
	at := 0
	for i, w := range widths {
		out[i] = b.Slice(y, axis, at, at+w)
		at += w
	}
	return out
}
