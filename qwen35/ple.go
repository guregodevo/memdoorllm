package qwen35

import (
	"encoding/binary"
	"fmt"
	"sync"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// PLE adds the n-gram embedding to the streams before its layer: each new
// token's 2..n-grams are hashed to a row of every head's table, the rows'
// values gated per stream by how well they match it, and a short dilated
// convolution run over the gated rows.
//
// The tables stay in the checkpoint's files: 20.5B of Qwen4-35B-A3B's
// parameters, 11.5 GB at 4 bits, of which a token reads one row a head
// (16 rows of 128 values). They are read by row and dequantized on the
// host, so they take no device memory.
type PLE struct {
	st     *safetensors.File
	tables []ngramTable
	mults  []int64
	sizes  []int64
	n      int // the longest n-gram
	per    int // heads per n-gram length
	eos    int32

	KeyProj, ValueProj           *qwen.QuantLinear
	NormKey, NormQuery, NormConv *groupNorm
	taps                         []engine.Tensor // the convolution's K taps, [HC*d] each
	HC, D, Dim                   int
	Kernel, Dilation             int
}

// loadPLE loads the n-gram embedding (blocks.NGramEmbedding) of d at
// prefix, the index-th of the model's.
func loadPLE(b engine.Backend, st *safetensors.File, prefix string, d blocks.Model, cfg qwen.Config, index int) (*PLE, error) {
	ng := d.NGram
	p := &PLE{
		st: st, n: ng.N, per: ng.PerN, eos: ng.EOS,
		HC: d.HC, D: cfg.Hidden, Dim: ng.Width,
		Kernel: ng.Kernel, Dilation: ng.N,
		mults: ngramMultipliers(cfg.Vocab, ng.N, ng.Seed+ngPrime1*int64(index)),
	}
	heads := (p.n - 1) * p.per
	dim := 0
	for h := 0; h < heads; h++ {
		name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.%d", prefix, h)
		gs, bits := cfg.QuantFor(name)
		t, err := openNGramTable(st, name, gs, bits)
		if err != nil {
			return nil, err
		}
		p.tables = append(p.tables, t)
		p.sizes = append(p.sizes, int64(t.rows))
		dim += t.dim
	}
	if err := p.checkStored(prefix + ".ple_embedding."); err != nil {
		return nil, err
	}
	if dim != p.Dim {
		return nil, fmt.Errorf("%s: the n-gram tables hold %d values a token, ple_embed_dim is %d", prefix, dim, p.Dim)
	}
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	var err error
	if p.KeyProj, err = load("key_proj"); err != nil {
		return nil, err
	}
	if p.ValueProj, err = load("value_proj"); err != nil {
		return nil, err
	}
	norm := func(name string) (*groupNorm, error) {
		return loadGroupNorm(b, st, prefix+"."+name+".weight", p.HC, p.D, cfg.RMSEps)
	}
	if p.NormKey, err = norm("norm_key"); err != nil {
		return nil, err
	}
	if p.NormQuery, err = norm("norm_query"); err != nil {
		return nil, err
	}
	if p.NormConv, err = norm("norm_conv"); err != nil {
		return nil, err
	}
	// conv1d.weight is [C, K, 1] (depthwise): tap j is its column j.
	w, err := qwen.LoadTensor(b, st, prefix+".conv1d.weight")
	if err != nil {
		return nil, err
	}
	C := p.HC * p.D
	if s := w.Shape(); len(s) != 3 || s[0] != C || s[1] != p.Kernel || s[2] != 1 {
		return nil, fmt.Errorf("%s.conv1d.weight is %v, want [%d %d 1]", prefix, s, C, p.Kernel)
	}
	for j := 0; j < p.Kernel; j++ {
		p.taps = append(p.taps, b.Reshape(b.Slice(w, 1, j, j+1), C))
	}
	return p, nil
}

// checkStored compares what the hash is computed from with what the
// checkpoint holds of it, where it holds it (the published layout): the
// multipliers, the tables' rows, and a scale of the tables, which is 1.
func (p *PLE) checkStored(at string) error {
	for _, c := range []struct {
		name string
		want []int64
	}{{"layer_multipliers", p.mults}, {"ngram_heads_vocab_sizes", p.sizes}} {
		dt, _, raw, err := p.st.Get(at + c.name)
		if err != nil {
			continue
		}
		if dt != "I64" || len(raw) != 8*len(c.want) {
			return fmt.Errorf("%s%s: %d bytes of %s, want %d of I64", at, c.name, len(raw), dt, 8*len(c.want))
		}
		for i, w := range c.want {
			if got := int64(binary.LittleEndian.Uint64(raw[8*i:])); got != w {
				return fmt.Errorf("%s%s: value %d is %d, computed as %d", at, c.name, i, got, w)
			}
		}
	}
	if dt, _, raw, err := p.st.Get(at + "ngram_embedding.weight_scale"); err == nil {
		if v, err := safetensors.DecodeFloats(dt, raw); err != nil || len(v) != 1 || v[0] != 1 {
			return fmt.Errorf("%sngram_embedding.weight_scale is %v (%v): the tables are read as they are, by a scale of 1", at, v, err)
		}
	}
	return nil
}

// embed is the n-gram embedding of toks, [len(toks)*Dim] values read from
// the tables: the tokens are one conversation's, the first at offs[0]
// (rows false), or one of each conversation's, row j's at offs[j]. Each
// conversation's tokens are kept at their positions (histCache.put).
func (p *PLE) embed(toks []int32, offs []int, rows bool, hists []*histCache) ([]float32, error) {
	heads := len(p.tables)
	var at []int64
	if rows {
		for j, tok := range toks {
			at = append(at, ngramRows(toks[j:j+1], hists[j].before(offs[j], p.n-1), p.mults, p.sizes, p.n, p.per, p.eos)...)
			hists[j].put(offs[j], []int32{tok})
		}
	} else {
		at = ngramRows(toks, hists[0].before(offs[0], p.n-1), p.mults, p.sizes, p.n, p.per, p.eos)
		hists[0].put(offs[0], toks)
	}
	out := make([]float32, len(toks)*p.Dim)
	col := make([]int, heads)
	for h := 1; h < heads; h++ {
		col[h] = col[h-1] + p.tables[h-1].dim
	}
	// The rows are read together: a cold one is a read of the disk each.
	var wg sync.WaitGroup
	errs := make([]error, heads)
	for h := 0; h < heads; h++ {
		wg.Add(1)
		go func(h int) {
			defer wg.Done()
			t := p.tables[h]
			for j := range toks {
				o := j*p.Dim + col[h]
				if err := t.row(p.st, int(at[j*heads+h]), out[o:o+t.dim]); err != nil {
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

// Forward is h [1, S, HC*d] plus the embedding of its S tokens ids: one
// conversation's S tokens from offs[0] on (rows false), with its token
// history and convolution tail hists[0] and tails[0]; or one token of each
// of S conversations, row j at offs[j] with hists[j] and tails[j], held
// the rows on and off when some are held.
func (p *PLE) Forward(b engine.Backend, h engine.Tensor, ids []int32, offs []int, rows bool, hists []*histCache, tails []*LinearCache, held *RowsOn) engine.Tensor {
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen35: the backend has no Sqrt, Div and Minimum (engine.LoopOps)")
	}
	S := len(ids)
	// The rows are read on the host, from the tables on disk: in a recorded
	// step they are an input each run fills for its tokens.
	read := func(toks []int32, at []int) []float32 {
		if countRuns != nil {
			countRuns()
		}
		vals, err := p.embed(toks, at, rows, hists)
		if err != nil {
			panic(fmt.Errorf("qwen35: the n-gram tables: %w", err))
		}
		return vals
	}
	var emb engine.Tensor
	if ti, ok := b.(engine.TokenInputs); ok {
		emb = ti.StepTokenFloats(ids, offs, read, 1, S, p.Dim)
	} else {
		emb = b.FromFloats(read(ids, offs), 1, S, p.Dim)
	}
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		emb = b.Cast(emb, rr.DTypeOf(h))
	}

	C := p.HC * p.D
	key := b.Reshape(p.NormKey.Forward(b, p.KeyProj.Forward(b, emb)), 1, S, p.HC, p.D)
	value := p.ValueProj.Forward(b, emb) // [1, S, d]
	query := b.Reshape(p.NormQuery.Forward(b, h), 1, S, p.HC, p.D)

	// gate = sign(g) * sqrt(max(|g|, 1e-6)), g the streams' match with the
	// keys over sqrt(d), in f32: taken as g / sqrt(max(|g|, 1e-6)), the
	// same value where |g| >= 1e-6 and a ramp through 0 below it, where the
	// reference steps from -1e-3 to 1e-3. (A sign taken as clamp(g*1e6, -1,
	// 1) was wrong on a published checkpoint, whose g reaches 34: ggml's
	// Minimum is p - relu(p - q), and 3.4e7 - (3.4e7 - 1) is 0, 2 or 4 in
	// f32. The gate was off by 10x its size and every layer after it by 70%.)
	g := b.ScalarMul(b.Mean(b.Cast(b.Mul(key, query), engine.F32), 3), sqrt32(float64(p.D))) // [1, S, HC]
	gate := b.Sigmoid(signedRoot(b, lo, g))
	if hasDT {
		gate = b.Cast(gate, rr.DTypeOf(h))
	}
	gated := b.Reshape(b.Mul(b.Reshape(value, 1, S, 1, p.D), b.Reshape(gate, 1, S, p.HC, 1)), 1, S, C)

	// The convolution over the gated rows, normed: taps Dilation rows apart,
	// the rows before this pass from each conversation's tail.
	x := p.NormConv.Forward(b, gated)
	n := (p.Kernel - 1) * p.Dilation
	B, T := 1, S
	if rows {
		B, T = S, 1
	}
	full := TailWindow(b, tails, b.Reshape(x, B, T, C), n, held) // [B, n+T, C]
	var conv engine.Tensor
	for j, tap := range p.taps {
		term := b.Mul(b.Slice(full, 1, j*p.Dilation, j*p.Dilation+T), tap)
		if conv == nil {
			conv = term
		} else {
			conv = b.Add(conv, term)
		}
	}
	return b.Add(h, b.Add(gated, b.SiLU(b.Reshape(conv, 1, S, C))))
}

// signedRoot is sign(g) * sqrt(max(|g|, 1e-6)) for f32 g, as
// g / sqrt(max(|g|, 1e-6)).
func signedRoot(b engine.Backend, lo engine.LoopOps, g engine.Tensor) engine.Tensor {
	abs := lo.Sqrt(b.Mul(g, g))
	floor := b.ScalarAdd(b.ScalarMul(g, 0), -1e-6)
	return lo.Div(g, lo.Sqrt(b.ScalarMul(lo.Minimum(b.ScalarMul(abs, -1), floor), -1)))
}

// countRuns, when set, is called at each read of the n-gram tables (tests).
var countRuns func()
