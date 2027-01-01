package safetensors

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"
)

func words(v ...uint32) []byte {
	out := make([]byte, 4*len(v))
	for i, w := range v {
		binary.LittleEndian.PutUint32(out[4*i:], w)
	}
	return out
}

func openWith(t *testing.T, tensors map[string]Entry) *File {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.safetensors")
	if err := Write(path, tensors, nil); err != nil {
		t.Fatal(err)
	}
	st, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

// A JOINED TENSOR IS ITS PARTS' ROWS, by every way of reading it, and one
// may take the name of a part.
func TestJoinedRowsReadAsOneTensor(t *testing.T) {
	st := openWith(t, map[string]Entry{
		"a": {"U32", []int{3, 2}, words(0, 1, 10, 11, 20, 21)},
		"b": {"U32", []int{3, 2}, words(30, 31, 40, 41, 50, 51)},
		"c": {"U32", []int{1, 2}, words(60, 61)},
	})
	if err := st.Join(map[string][]Rows{
		"t": {{"a", 1, 3}, {"b", 0, 2}},
		"c": {{"c", 0, 1}, {"b", 2, 3}},
	}); err != nil {
		t.Fatal(err)
	}
	if got := st.Names(); !slices.Equal(got, []string{"c", "t"}) {
		t.Errorf("names %v: the parts are no longer listed", got)
	}
	for name, want := range map[string][]byte{"t": words(10, 11, 20, 21, 30, 31, 40, 41), "c": words(60, 61, 50, 51)} {
		dt, shape, raw, err := st.Get(name)
		if err != nil || dt != "U32" || !slices.Equal(shape, []int{len(want) / 8, 2}) || !slices.Equal(raw, want) {
			t.Fatalf("%s: %s %v %v (%v), want %v", name, dt, shape, raw, err, want)
		}
		if n := st.Size(name); n != int64(len(want)) {
			t.Errorf("%s: %d bytes, want %d", name, n, len(want))
		}
		m, err := st.MapRows(name)
		if err != nil {
			t.Fatal(err)
		}
		for r := 0; r < shape[0]; r++ {
			row, dst := want[8*r:8*r+8], make([]byte, 8)
			if err := st.ReadStackedRow(name, r, dst); err != nil || !slices.Equal(dst, row) {
				t.Errorf("%s row %d read as %v (%v), want %v", name, r, dst, err, row)
			}
			if _, _, one, err := st.StackedRow(name, r); err != nil || !slices.Equal(one, row) {
				t.Errorf("%s row %d is %v (%v), want %v", name, r, one, err, row)
			}
			if got := m.Row(r); !slices.Equal(got, row) {
				t.Errorf("%s row %d mapped as %v, want %v", name, r, got, row)
			}
		}
		if m.Warm(); m.Bytes() != int64(len(want)) {
			t.Errorf("%s: %d bytes of rows, want %d", name, m.Bytes(), len(want))
		}
		if m.Row(shape[0]) != nil {
			t.Errorf("%s has a row past its last", name)
		}
	}
	for what, j := range map[string]map[string][]Rows{
		"a tensor not there": {"x": {{"none", 0, 1}}}, "rows past the end": {"x": {{"t", 0, 9}}},
	} {
		if st.Join(j) == nil {
			t.Errorf("%s joined with no error", what)
		}
	}
}

// 3, 5 AND 6 BITS WIDENED ARE THE SAME VALUES, one to a byte.
func TestWidenedValuesAreTheSame(t *testing.T) {
	for _, bits := range []int{3, 5, 6} {
		const n = 64
		want, stream := make([]byte, 2*n), make([]byte, 2*n*bits/8)
		for i := range want {
			want[i] = byte((i*37 + i/7) % (1 << bits))
			row, at := i/n, i%n*bits // each row packed from its own first bit
			for k := 0; k < bits; k++ {
				if want[i]>>k&1 == 1 {
					stream[row*n*bits/8+(at+k)/8] |= 1 << ((at + k) % 8)
				}
			}
		}
		st := openWith(t, map[string]Entry{"w": {"U32", []int{2, n * bits / 32}, stream}})
		if err := st.Widen("w", bits); err != nil {
			t.Fatal(err)
		}
		_, shape, raw, err := st.Get("w")
		if err != nil || !slices.Equal(shape, []int{2, n / 4}) || !slices.Equal(raw, want) {
			t.Fatalf("%d bits: %v %v (%v), want %v", bits, shape, raw, err, want)
		}
		if _, _, row, err := st.StackedRow("w", 1); err != nil || !slices.Equal(row, want[n:]) {
			t.Errorf("%d bits: row 1 is %v (%v)", bits, row, err)
		}
		if st.Size("w") != int64(len(stream)) || st.HeldBytes("w") != int64(len(want)) {
			t.Errorf("%d bits: %d bytes in the file, %d as read", bits, st.Size("w"), st.HeldBytes("w"))
		}
		if _, err := st.Map("w"); err == nil {
			t.Errorf("%d bits: mapped, as if its bytes were in the file", bits)
		}
	}
}

// A NORM STORED LESS ONE READS AS THE NORM, in its dtype.
func TestAddOne(t *testing.T) {
	v := []float32{-0.25, 0, 0.5}
	raw, _ := EncodeFloats("BF16", v)
	st := openWith(t, map[string]Entry{"n": {"BF16", []int{3}, raw}})
	if err := st.AddOne([]string{"n"}); err != nil {
		t.Fatal(err)
	}
	dt, _, got, err := st.Get("n")
	if err != nil {
		t.Fatal(err)
	}
	f, _ := DecodeFloats(dt, got)
	for i := range v {
		if math.Abs(float64(f[i]-v[i]-1)) > 0 {
			t.Errorf("value %d is %v, want %v", i, f[i], v[i]+1)
		}
	}
}

// Closing a file ends the reading of its mapped rows into memory and
// waits for it: the rows are unmapped, and a read of them after that is a
// fault that ends the process (a model closed while its lookup table was
// still warming, 2027-01-01).
func TestClosingAFileEndsTheWarmingOfItsRows(t *testing.T) {
	big := make([]uint32, 1<<20) // 4 MiB: 1,024 pages
	for i := range big {
		big[i] = uint32(i)
	}
	for round := 0; round < 20; round++ {
		st := openWith(t, map[string]Entry{"t": {"U32", []int{len(big) / 2, 2}, words(big...)}})
		m, err := st.MapRows("t")
		if err != nil {
			t.Fatal(err)
		}
		done := make(chan struct{})
		go func() { m.Warm(); close(done) }()
		st.Close()
		<-done
		m.Warm() // after the close: nothing is read
	}
}
