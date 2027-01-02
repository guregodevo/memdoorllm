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

// JoinInputs is MEMDOORLLM_JOIN_INPUTS=1: the linear layers of a block that
// read one input and are stored in one type are loaded as one weight, their
// output rows one after the other, and each reads its columns of the one
// product (JoinLinears). DeepSeek V4.1 Flash's rank attention projects a
// layer's input five times (the queries' rank, the keys, a row's values
// and scores, the index weights) and the queries' rank twice: 304
// quantized products a step of 4 rows against llama.cpp's 242, 16.7 us and
// a quantization of the input each (finding 494). A row of a product is
// computed by itself, so the values are the same. Opt-in until a GPU run.
var JoinInputs = envvar.Getenv("MEMDOORLLM_JOIN_INPUTS") == "1"

// SetJoinInputs turns JoinInputs on or off for the models loaded from now
// on, for tests.
func SetJoinInputs(on bool) bool { old := JoinInputs; JoinInputs = on; return old }

// Joined reports whether l reads its columns of a product joined with
// others (JoinLinears).
func (l *QuantLinear) Joined() bool { return l != nil && l.of != nil }

// joinedLinear is the one product of the layers joined, kept from the first
// part's read of an input until the last part has read it.
type joinedLinear struct {
	lin     *QuantLinear
	n, left int
	in, out engine.Tensor
}

// part is columns [at, at+width) of the product of x, which the first part
// to ask computes.
func (j *joinedLinear) part(b engine.Backend, x engine.Tensor, at, width int) engine.Tensor {
	if j.in != x {
		j.in, j.out, j.left = x, j.lin.Forward(b, x), j.n
	}
	y := b.Slice(j.out, len(j.out.Shape())-1, at, at+width)
	if j.left--; j.left <= 0 {
		j.in, j.out = nil, nil // nothing kept past the forward
	}
	return y
}

// JoinLinears makes the layers named, already loaded as parts, one weight
// on the device and each part a reader of its columns, when JoinInputs is
// on and they join: two and more dense or natively stored 2-D weights of
// one type and one input width, without scales or a bias. It reports
// whether it did; parts that do not join stay as they were loaded.
func JoinLinears(b engine.Backend, st *safetensors.File, names []string, parts []*QuantLinear) (bool, error) {
	if !JoinInputs || len(parts) < 2 || len(names) != len(parts) {
		return false, nil
	}
	var dt string
	var shape []int
	var raw []byte
	for i, l := range parts {
		if l == nil || l.Scales != nil || l.Bias != nil || l.of != nil {
			return false, nil
		}
		d, s, r, err := readWeight(st, names[i]+".weight")
		if err != nil {
			return false, err
		}
		if len(s) != 2 || s[0] == 0 || len(r)%s[0] != 0 {
			return false, nil
		}
		if i == 0 {
			dt, shape = d, slices.Clone(s)
		} else if d != dt || s[1] != shape[1] {
			return false, nil
		} else {
			shape[0] += s[0]
		}
		raw = append(raw, r...)
	}
	var w engine.Tensor
	var err error
	if _, _, foreign := safetensors.Foreign(dt); foreign { // each row whole blocks of its type, by itself
		w, err = nativeWeight(b, names[0], dt, raw, shape)
	} else {
		var edt engine.DType
		if edt, err = stDType(dt); err == nil {
			w = b.FromRaw(edt, raw, shape...)
		}
	}
	if err != nil {
		return false, nil // a type only the parts' own loader reads
	}
	j := &joinedLinear{lin: &QuantLinear{Weight: w}, n: len(parts)}
	at := 0
	for _, l := range parts {
		rows := l.Weight.Shape()[0]
		l.Weight, l.of, l.at, l.width = nil, j, at, rows
		at += rows
	}
	return true, nil
}
