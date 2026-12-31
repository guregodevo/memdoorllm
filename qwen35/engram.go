package qwen35

import (
	"fmt"
	"sync"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Engram adds a lookup of the last tokens to the streams before its layer
// (blocks.Engram, DeepSeek V4.1's): each token and the N-1 before it are
// hashed to PerN rows of one table for each n-gram of 2..N tokens, the rows
// laid end to end and projected to a key for each stream and one value. A
// stream's gate is how well it matches its key, each RMS-normed, weighted
// by the layer's gate and summed over the square root of the width: the
// sigmoid of that sum's signed square root. Each stream adds the value
// times its gate.
//
// The table stays in the checkpoint's files (135 GB of the 2-bit build of
// DeepSeek V4.1 Flash, of which a token reads 24 rows of 176 bytes a
// layer): its rows are read where they lie and decoded on the host, so it
// takes no device memory.
type Engram struct {
	table engramTable
	dims  *blocks.EngramDims
	index int // which of the model's lookups: its multipliers, sizes and offsets

	WKV   *qwen.QuantLinear
	Query *groupNorm    // the streams normed, times the layer's gate
	ones  engine.Tensor // [d]
	HC, D int
	eps   float32
}

// engramTable is the lookup's table, read by row from the checkpoint.
type engramTable struct {
	name        string
	rows, width int
	dtype       string
	typ         gguf.TensorType // of a GGUF's quantized table
	quant       bool
	m           *safetensors.MappedRows
}

func openEngramTable(st *safetensors.File, name string) (engramTable, error) {
	dt, shape, err := st.Info(name)
	if err != nil {
		return engramTable{}, err
	}
	if len(shape) != 2 {
		return engramTable{}, fmt.Errorf("%s is %v: a table is rows of values", name, shape)
	}
	t := engramTable{name: name, rows: shape[0], width: shape[1], dtype: dt}
	if _, _, foreign := safetensors.Foreign(dt); foreign {
		var ok bool
		if t.typ, ok = gguf.TypeOf(dt); !ok {
			return engramTable{}, fmt.Errorf("%s: no reader of rows of %s", name, dt)
		}
		t.quant = true
	}
	if t.m, err = st.MapRows(name); err != nil {
		return engramTable{}, fmt.Errorf("%s: its rows are read where they lie in the file: %w", name, err)
	}
	// A row that does not decode to the table's width is another layout
	// (a quantized type's blocks across rows, a scale beside the values).
	probe := make([]float32, t.width)
	if err := t.row(0, probe); err != nil {
		return engramTable{}, err
	}
	return t, nil
}

// row writes row r's values to dst.
func (t engramTable) row(r int, dst []float32) error {
	if r < 0 || r >= t.rows {
		return fmt.Errorf("row %d is not in %s (%d rows)", r, t.name, t.rows)
	}
	raw := t.m.Row(r)
	var vals []float32
	var err error
	if t.quant {
		vals, err = gguf.Dequantize(t.typ, raw)
	} else {
		vals, err = safetensors.DecodeFloats(t.dtype, raw)
	}
	if err != nil {
		return fmt.Errorf("%s: %w", t.name, err)
	}
	if len(vals) != len(dst) {
		return fmt.Errorf("%s: a row of %d bytes of %s is %d values, the table's rows are %d wide", t.name, len(raw), t.dtype, len(vals), len(dst))
	}
	copy(dst, vals)
	return nil
}

// loadEngram loads the lookup (blocks.Engram) of d at prefix, the index-th
// of the model's, on the table at tableName.
func loadEngram(b engine.Backend, st *safetensors.File, prefix, tableName string, d blocks.Model, cfg qwen.Config, index int) (*Engram, error) {
	e := &Engram{dims: d.Engram, index: index, HC: d.HC, D: cfg.Hidden, eps: cfg.RMSEps}
	var err error
	if e.table, err = openEngramTable(st, tableName); err != nil {
		return nil, err
	}
	if e.table.width != d.Engram.Width {
		return nil, fmt.Errorf("%s: rows %d wide, the lookup's are %d", tableName, e.table.width, d.Engram.Width)
	}
	gs, bits := cfg.QuantFor(prefix + ".wkv")
	if e.WKV, err = qwen.LoadQuantLinear(b, st, prefix+".wkv", gs, bits, false); err != nil {
		return nil, err
	}
	// The gate [HC, d] weighs a stream's match value by value: it is the
	// weight of the streams' norm.
	if e.Query, err = loadGroupNorm(b, st, prefix+".gate", e.HC, e.D, e.eps); err != nil {
		return nil, err
	}
	n := 1
	for _, s := range e.Query.W.Shape() {
		n *= s
	}
	if n != e.HC*e.D {
		return nil, fmt.Errorf("%s.gate is %v, want %d streams of %d", prefix, e.Query.W.Shape(), e.HC, e.D)
	}
	e.Query.W = b.Reshape(e.Query.W, e.HC*e.D)
	e.ones = e.Query.ones
	return e, nil
}

// heads is the rows a token reads.
func (e *Engram) heads() int { return (e.dims.N - 1) * e.dims.PerN }

// engramRows are the table's rows lookup index reads for a token: tok and
// before, the N-1 tokens before it, the oldest first, -1 where the
// conversation has none.
//
// Each is folded to an id (TokenMap). From the first that has none (before
// the conversation's start, or folded to -1) every older one reads as
// Pad's id. The hash rolls over them, the newest first: the id times its
// multiplier, XOR the next's, and after the 2nd, 3rd, ... token each of
// PerN heads takes it modulo its size, plus its offset in the table.
func engramRows(d *blocks.EngramDims, index int, tok int32, before []int32, rows []int) {
	n, per := d.N, d.PerN
	heads := (n - 1) * per
	mult := d.Multiplier[index*n : (index+1)*n]
	sizes, offs := d.Sizes[index*heads:(index+1)*heads], d.Offsets[index*heads:(index+1)*heads]
	pad := uint64(int64(d.TokenMap[d.Pad]))
	var rolling uint64
	blocked := false
	for s := 0; s < n; s++ {
		t := tok
		if s > 0 {
			t = before[len(before)-s]
		}
		id := int32(-1)
		if t >= 0 && int(t) < len(d.TokenMap) {
			id = d.TokenMap[t]
		}
		blocked = blocked || id < 0
		v := uint64(int64(id))
		if blocked {
			v = pad
		}
		if s == 0 {
			rolling = v * mult[0]
			continue
		}
		rolling ^= v * mult[s]
		for h := 0; h < per; h++ {
			col := (s-1)*per + h
			rows[col] = int(rolling%sizes[col] + offs[col])
		}
	}
}

// embed is the rows of toks, [len(toks) * heads * Width] values read from
// the table: one conversation's tokens, the first at offs[0] (rows false),
// or one of each conversation's, row j's at offs[j]. Each conversation's
// tokens are kept at their positions (histCache.put).
func (e *Engram) embed(toks []int32, offs []int, rows bool, hists []*histCache) ([]float32, error) {
	heads, w := e.heads(), e.table.width
	at := make([]int, len(toks)*heads)
	k := e.dims.N - 1
	for j, tok := range toks {
		h, pos := hists[0], offs[0]+j
		if rows {
			h, pos = hists[j], offs[j]
		}
		engramRows(e.dims, e.index, tok, h.before(pos, k), at[j*heads:(j+1)*heads])
		h.put(pos, []int32{tok})
	}
	out := make([]float32, len(at)*w)
	// The rows are read together: a cold one is a read of the disk each.
	var wg sync.WaitGroup
	errs := make([]error, heads)
	for h := 0; h < heads; h++ {
		wg.Add(1)
		go func(h int) {
			defer wg.Done()
			for j := range toks {
				o := (j*heads + h) * w
				if err := e.table.row(at[j*heads+h], out[o:o+w]); err != nil {
					errs[h] = err
					return
				}
			}
		}(h)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Forward is h [1, S, HC*d] plus the lookup of its S tokens ids: one
// conversation's S tokens from offs[0] on (rows false), with its token
// history hists[0]; or one token of each of S conversations, row j at
// offs[j] with hists[j].
func (e *Engram) Forward(b engine.Backend, h engine.Tensor, ids []int32, offs []int, rows bool, hists []*histCache) engine.Tensor {
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen35: the backend has no Sqrt, Div and Minimum (engine.LoopOps)")
	}
	S, in := len(ids), e.heads()*e.table.width
	// The rows are read on the host, from the table on disk: in a recorded
	// step they are an input each run fills for its tokens.
	read := func(toks []int32, at []int) []float32 {
		if countRuns != nil {
			countRuns()
		}
		vals, err := e.embed(toks, at, rows, hists)
		if err != nil {
			panic(fmt.Errorf("qwen35: the lookup's table: %w", err))
		}
		return vals
	}
	var emb engine.Tensor
	if ti, ok := b.(engine.TokenInputs); ok {
		emb = ti.StepTokenFloats(ids, offs, read, 1, S, in)
	} else {
		emb = b.FromFloats(read(ids, offs), 1, S, in)
	}
	rr, hasDT := b.(engine.RawReader)
	ones := e.ones
	if hasDT {
		emb = b.Cast(emb, rr.DTypeOf(h))
		ones = b.Cast(ones, rr.DTypeOf(h))
	}
	C := e.HC * e.D
	kv := e.WKV.Forward(b, emb) // [1, S, (HC+1)*d]: a key a stream, then the value
	key := b.RMSNorm(b.Reshape(b.Slice(kv, 2, 0, C), 1, S, e.HC, e.D), ones, e.eps)
	value := b.Slice(kv, 2, C, C+e.D)
	query := b.Reshape(e.Query.Forward(b, h), 1, S, e.HC, e.D)
	g := b.ScalarMul(b.Mean(b.Cast(b.Mul(key, query), engine.F32), 3), sqrt32(float64(e.D))) // [1, S, HC]
	gate := b.Sigmoid(signedRoot(b, lo, g))
	if hasDT {
		gate = b.Cast(gate, rr.DTypeOf(h))
	}
	return b.Add(h, b.Reshape(b.Mul(b.Reshape(value, 1, S, 1, e.D), b.Reshape(gate, 1, S, e.HC, 1)), 1, S, C))
}
