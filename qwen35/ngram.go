package qwen35

import (
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// The n-gram hash's constants (splitmix64, and the prime the seed of each
// embedding layer steps by).
const (
	ngGamma  = 0x9E3779B97F4A7C15
	ngM1     = 0xBF58476D1CE4E5B9
	ngM2     = 0x94D049BB133111EB
	ngPrime1 = 10007
)

func splitmix64(v uint64) uint64 {
	v += ngGamma
	v = (v ^ (v >> 30)) * ngM1
	v = (v ^ (v >> 27)) * ngM2
	return v ^ (v >> 31)
}

// ngramMultipliers are the hash's odd multipliers, one per token of an
// n-gram, small enough that token*multiplier fits in an int64.
func ngramMultipliers(vocab, n int, seed int64) []int64 {
	half := uint64((1<<63 - 1) / int64(max(vocab, 1)) / 2)
	if half < 1 {
		half = 1
	}
	out := make([]int64, n)
	for i := range out {
		out[i] = int64(2*(splitmix64(uint64(seed)+ngGamma*uint64(i+1))%half) + 1)
	}
	return out
}

// ngramTable is one head's hash table, read by row from the checkpoint:
// rows of dim values, affine quantized (MLX's layout: bits a value, packed
// from the low bits of little-endian u32 words, a scale and a bias for
// each group of groupSize values).
type ngramTable struct {
	name            string // without .weight
	rows, dim       int
	groupSize, bits int
	dtype           string // the scales' and biases'
	wRow, sRow      int    // bytes a row
	// The table's three tensors as mappings of the file
	// (safetensors.File.MapRows): a row is read where it lies. nil where the
	// file could not be mapped, and each row is read from it.
	w, s, b *safetensors.MappedRows
}

func openNGramTable(st *safetensors.File, name string, groupSize, bits int) (ngramTable, error) {
	_, ws, err := st.Info(name + ".weight")
	if err != nil {
		return ngramTable{}, err
	}
	sdt, ss, err := st.Info(name + ".scales")
	if err != nil {
		return ngramTable{}, err
	}
	if len(ws) != 2 || len(ss) != 2 || ss[0] != ws[0] {
		return ngramTable{}, fmt.Errorf("%s: weight %v and scales %v are not a quantized table", name, ws, ss)
	}
	t := ngramTable{name: name, rows: ws[0], dim: ss[1] * groupSize, groupSize: groupSize, bits: bits, dtype: sdt, wRow: ws[1] * 4}
	if t.dim*bits != ws[1]*32 {
		return ngramTable{}, fmt.Errorf("%s: %d words a row do not hold %d values of %d bits", name, ws[1], t.dim, bits)
	}
	probe, err := safetensors.EncodeFloats(sdt, []float32{0})
	if err != nil {
		return ngramTable{}, fmt.Errorf("%s: %w", name, err)
	}
	t.sRow = ss[1] * len(probe)
	w, errW := st.MapRows(name + ".weight")
	sc, errS := st.MapRows(name + ".scales")
	bi, errB := st.MapRows(name + ".biases")
	if errW == nil && errS == nil && errB == nil && len(w.Row(0)) == t.wRow && len(sc.Row(0)) == t.sRow && len(bi.Row(0)) == t.sRow && bi.Row(t.rows-1) != nil {
		t.w, t.s, t.b = w, sc, bi
	}
	return t, nil
}

// row writes row r's dim values to dst.
func (t ngramTable) row(st *safetensors.File, r int, dst []float32) error {
	var w, s, bi []byte
	if t.w != nil {
		if r < 0 || r >= t.rows {
			return fmt.Errorf("row %d is not in %s (%d rows)", r, t.name, t.rows)
		}
		w, s, bi = t.w.Row(r), t.s.Row(r), t.b.Row(r)
	} else {
		w, s, bi = make([]byte, t.wRow), make([]byte, t.sRow), make([]byte, t.sRow)
		if err := st.ReadStackedRow(t.name+".weight", r, w); err != nil {
			return err
		}
		if err := st.ReadStackedRow(t.name+".scales", r, s); err != nil {
			return err
		}
		if err := st.ReadStackedRow(t.name+".biases", r, bi); err != nil {
			return err
		}
	}
	scales, err := safetensors.DecodeFloats(t.dtype, s)
	if err != nil {
		return err
	}
	biases, err := safetensors.DecodeFloats(t.dtype, bi)
	if err != nil {
		return err
	}
	mask := uint64(1)<<t.bits - 1
	for i := 0; i < t.dim; i++ {
		bit := i * t.bits
		word, shift := bit/32, bit%32
		v := uint64(binary.LittleEndian.Uint32(w[word*4:])) >> shift
		if shift+t.bits > 32 {
			v |= uint64(binary.LittleEndian.Uint32(w[word*4+4:])) << (32 - shift)
		}
		g := i / t.groupSize
		// The table's values are of the scales' dtype, as MLX dequantizes.
		dst[i] = safetensors.RoundFloat(t.dtype, float32(v&mask)*scales[g]+biases[g])
	}
	return nil
}

// ngramRows are the table rows of each new token: rows[j*heads+h] for token
// j and head h. hist holds the n-1 tokens before ids. An n-gram reads no
// token before an end of sequence: the older ones read as eos.
func ngramRows(ids, hist []int32, mults, sizes []int64, n, headsPer int, eos int32) []int64 {
	heads := (n - 1) * headsPer
	rows := make([]int64, len(ids)*heads)
	at := func(p int) int32 { // p counts from the first token of ids
		if p < 0 {
			return hist[len(hist)+p]
		}
		return ids[p]
	}
	for j := range ids {
		tok := at(j)
		mixed := int64(tok) * mults[0]
		prev := tok
		for s := 1; s < n; s++ {
			tok = at(j - s)
			if s >= 2 && prev == eos {
				tok = eos
			}
			prev = tok
			mixed ^= int64(tok) * mults[s]
			for h := (s - 1) * headsPer; h < s*headsPer; h++ {
				rows[j*heads+h] = mixed % sizes[h]
			}
		}
	}
	return rows
}

// HostTables is the prefixes of d's tensors that stay on disk and are read
// by row on the host: its n-gram tables, and its lookup's one.
func HostTables(d blocks.Model) []string {
	var tables []string
	if d.EngramTable.Kind != "" {
		tables = append(tables, d.Prefix+d.EngramTable.Path+".")
	}
	for _, l := range d.Layers {
		if l.NGram.Kind != "" {
			tables = append(tables, d.Prefix+l.NGram.Path+".ple_embedding.")
		}
	}
	return tables
}

// HostBytes is the bytes of d's n-gram tables in st, which stay on disk
// and are read by row on the host: the part of the checkpoint the device
// never holds (11.5 GB of Qwen4-35B-A3B's 31).
func HostBytes(st *safetensors.File, d blocks.Model) int64 {
	tables := HostTables(d)
	var n int64
	for _, name := range st.Names() {
		in := false
		for _, t := range tables {
			in = in || strings.HasPrefix(name, t)
		}
		if !in {
			continue
		}
		dt, shape, err := st.Info(name)
		if err != nil {
			continue
		}
		if _, _, foreign := safetensors.Foreign(dt); foreign {
			n += st.Size(name) // a GGUF's packed blocks: no bytes a value
			continue
		}
		size := int64(4)
		switch dt {
		case "F16", "BF16", "I16", "U16":
			size = 2
		case "I8", "U8":
			size = 1
		case "F64", "I64", "U64":
			size = 8
		}
		for _, d := range shape {
			size *= int64(d)
		}
		n += size
	}
	return n
}
