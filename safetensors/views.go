package safetensors

import (
	"encoding/binary"
	"fmt"
	"sync"
	"sync/atomic"
)

// Rows is rows [From, To) of the tensor Name.
type Rows struct {
	Name     string
	From, To int
}

// part is rows [from, to) of an entry of the file.
type part struct {
	e        entry
	from, to int
}

// Join lists tensors made of rows of others, laid one after another, by
// name: a table cut into shards that do not end where its parts do, two
// projections read as one. The tensors they are made of are no longer
// listed; a joined one may take the name of one of them. Get, Info, Size,
// StackedRow, ReadStackedRow and MapRows read a joined tensor; Map does not.
func (s *File) Join(joins map[string][]Rows) error {
	made := map[string]entry{}
	used := map[string]bool{}
	for name, rows := range joins {
		var j entry
		for i, r := range rows {
			e, ok := s.index[r.Name]
			if !ok {
				return fmt.Errorf("%s: no tensor %q to make it of", name, r.Name)
			}
			if len(e.Shape) == 0 || r.From < 0 || r.From >= r.To || r.To > e.Shape[0] {
				return fmt.Errorf("%s: rows %d to %d of %q, of shape %v", name, r.From, r.To, r.Name, e.Shape)
			}
			if e.parts != nil || e.plus != 0 || e.bits != 0 {
				return fmt.Errorf("%s: %q is not as the file holds it", name, r.Name)
			}
			if i == 0 {
				j.Dtype, j.Shape = e.Dtype, append([]int{0}, e.Shape[1:]...)
			} else if e.Dtype != j.Dtype || !equalInts(e.Shape[1:], j.Shape[1:]) {
				return fmt.Errorf("%s: %q is %s %v beside %s %v", name, r.Name, e.Dtype, e.Shape[1:], j.Dtype, j.Shape[1:])
			}
			j.Shape[0] += r.To - r.From
			j.parts = append(j.parts, part{e, r.From, r.To})
			used[r.Name] = true
		}
		if len(rows) > 0 {
			made[name] = j
		}
	}
	for n := range used {
		delete(s.index, n)
	}
	for n, e := range made {
		s.index[n] = e
	}
	return nil
}

// AddOne reads the named float tensors as their values plus one, in their
// own dtype: norms a checkpoint stores as the weight less one.
func (s *File) AddOne(names []string) error {
	for _, n := range names {
		e, ok := s.index[n]
		if !ok {
			return fmt.Errorf("tensor %q not found", n)
		}
		if _, err := EncodeFloats(e.Dtype, []float32{0}); err != nil {
			return fmt.Errorf("%s: %w", n, err)
		}
		e.plus = 1
		s.index[n] = e
	}
	return nil
}

// Widen reads the weight name, values of bits (3, 5 or 6) packed across its
// 32-bit words, as the same values in 8 bits: a word then holds whole values,
// which is what a backend that takes a word apart by itself reads. The
// scales and the biases stay as they are, and no value changes.
func (s *File) Widen(name string, bits int) error {
	e, ok := s.index[name]
	if !ok {
		return fmt.Errorf("tensor %q not found", name)
	}
	n := len(e.Shape)
	if e.Dtype != "U32" || n == 0 || bits <= 0 || bits > 8 || e.parts != nil || e.bits != 0 || e.Shape[n-1]*32%(bits*4) != 0 {
		return fmt.Errorf("%s: %s %v is not values of %d bits to widen", name, e.Dtype, e.Shape, bits)
	}
	e.Shape = append([]int(nil), e.Shape...)
	e.Shape[n-1] = e.Shape[n-1] * 8 / bits
	e.bits = bits
	s.index[name] = e
	return nil
}

// rowBytes is the bytes of a row of e as the file holds it.
func (e entry) rowBytes() int64 {
	if e.parts != nil {
		return e.parts[0].e.rowBytes()
	}
	return (e.DataOffsets[1] - e.DataOffsets[0]) / int64(e.Shape[0])
}

// size is e's bytes in the file.
func (e entry) size() int64 {
	if e.parts != nil {
		return int64(e.Shape[0]) * e.rowBytes()
	}
	return e.DataOffsets[1] - e.DataOffsets[0]
}

// at is the entry of the file that holds row of e, and the row there.
func (e entry) at(row int) (entry, int) {
	for _, p := range e.parts {
		if n := p.to - p.from; row >= n {
			row -= n
			continue
		}
		return p.e, p.from + row
	}
	return e, row
}

// read is e's bytes as they are read: its parts one after another, its
// values widened or one more.
func (s *File) read(e entry) ([]byte, error) {
	if e.parts != nil {
		out := make([]byte, e.size())
		at := int64(0)
		for _, p := range e.parts {
			row := p.e.rowBytes()
			n := int64(p.to-p.from) * row
			sh := s.shards[p.e.shard]
			if _, err := sh.f.ReadAt(out[at:at+n], sh.dataStart+p.e.DataOffsets[0]+int64(p.from)*row); err != nil {
				return nil, err
			}
			at += n
		}
		return e.as(out)
	}
	buf := make([]byte, e.size())
	sh := s.shards[e.shard]
	if _, err := sh.f.ReadAt(buf, sh.dataStart+e.DataOffsets[0]); err != nil {
		return nil, err
	}
	return e.as(buf)
}

// as is raw, whole rows of e as the file holds them, as they are read.
func (e entry) as(raw []byte) ([]byte, error) {
	if e.bits != 0 {
		raw = widen(raw, e.bits)
	}
	if e.plus == 0 {
		return raw, nil
	}
	v, err := DecodeFloats(e.Dtype, raw)
	if err != nil {
		return nil, err
	}
	for i := range v {
		v[i] += e.plus
	}
	return EncodeFloats(e.Dtype, v)
}

// widen is values of bits packed from the low bit of raw's little-endian
// words, one to a byte.
func widen(raw []byte, bits int) []byte {
	out := make([]byte, len(raw)*8/bits)
	mask := uint32(1)<<bits - 1
	have, n, at := uint64(0), 0, 0
	for i := range out {
		if n < bits {
			have |= uint64(binary.LittleEndian.Uint32(raw[at:])) << n
			at += 4
			n += 32
		}
		out[i] = byte(uint32(have) & mask)
		have >>= bits
		n -= bits
	}
	return out
}

// MappedRows is a tensor's rows as mappings of the file (File.MapRows).
type MappedRows struct {
	row   int
	parts []mappedPart
	file  *File // whose Close ends a Warm and waits for it
}

type mappedPart struct {
	rows int
	data []byte
}

// Row is row r's bytes.
func (m *MappedRows) Row(r int) []byte {
	for _, p := range m.parts {
		if r < p.rows {
			return p.data[r*m.row : (r+1)*m.row]
		}
		r -= p.rows
	}
	return nil
}

// Bytes is the bytes of the rows.
func (m *MappedRows) Bytes() int64 {
	var n int64
	for _, p := range m.parts {
		n += int64(len(p.data))
	}
	return n
}

// Warm reads every row from the file into the host's memory, in order, so
// a row read later is not a read of the disk. It returns when all are in,
// or when the file is closed: Close unmaps the rows, and a read of them
// after that is a fault (a test that closed its model while its table was
// still being read ended the process, 2027-01-01).
func (m *MappedRows) Warm() {
	const page, stride = 4096, 1 << 30
	if f := m.file; f != nil {
		f.mapMu.Lock()
		if f.closing.Load() {
			f.mapMu.Unlock()
			return
		}
		f.warming.Add(1)
		f.mapMu.Unlock()
		defer f.warming.Done()
	}
	closing := func() bool { return m.file != nil && m.file.closing.Load() }
	var read atomic.Uint64 // the bytes read are summed, so the reads are kept
	for _, p := range m.parts {
		// A stride at a time, a few of them at once: each is read in
		// order, which the system reads ahead of.
		var wg sync.WaitGroup
		gate := make(chan struct{}, 4)
		for at := 0; at < len(p.data); at += stride {
			wg.Add(1)
			gate <- struct{}{}
			go func(d []byte) {
				defer wg.Done()
				var x byte
				for i := 0; i < len(d); i += page {
					if i%(256*page) == 0 && closing() {
						break
					}
					x ^= d[i]
				}
				read.Add(uint64(x))
				<-gate
			}(p.data[at:min(at+stride, len(p.data))])
		}
		wg.Wait()
	}
}

// MapRows is Map for a tensor read by row, joined ones too: each part of it
// is mapped where it lies. A tensor read otherwise than its bytes are
// (AddOne, Widen) has no such rows.
func (s *File) MapRows(name string) (*MappedRows, error) {
	e, ok := s.index[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found", name)
	}
	if e.plus != 0 || e.bits != 0 || len(e.Shape) == 0 || e.Shape[0] == 0 {
		return nil, fmt.Errorf("%s: its rows are not in the file as they are read", name)
	}
	parts := e.parts
	if parts == nil {
		parts = []part{{e, 0, e.Shape[0]}}
	}
	m := &MappedRows{row: int(e.rowBytes()), file: s}
	for _, p := range parts {
		data, err := s.mapEntry(p.e)
		if err != nil {
			return nil, fmt.Errorf("map %q: %w", name, err)
		}
		m.parts = append(m.parts, mappedPart{p.to - p.from, data[p.from*m.row : p.to*m.row]})
	}
	return m, nil
}

// HeldBytes is the bytes tensor name takes as it is read: Size's, but for
// a widened weight (Widen).
func (s *File) HeldBytes(name string) int64 {
	n := s.Size(name)
	if e := s.index[name]; e.bits != 0 {
		n = n * 8 / int64(e.bits)
	} else if e := s.index[name]; e.Dtype == "F8_E4M3" && s.fp8Block > 0 {
		// An fp8 weight with block scales is decoded to bf16 at load: twice
		// its bytes in the checkpoint. Its scales stay as they are filed.
		n = n * 2
	}
	return n
}
