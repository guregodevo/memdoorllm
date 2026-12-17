package tokenizer

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// pb is a protobuf writer for a test's tokenizer.model.
type pb []byte

func (b pb) varint(v uint64) pb {
	return binary.AppendUvarint(b, v)
}

func (b pb) bytes(field int, d []byte) pb {
	return append(b.varint(uint64(field<<3|2)).varint(uint64(len(d))), d...)
}

func (b pb) num(field int, v uint64) pb { return b.varint(uint64(field << 3)).varint(v) }

func (b pb) f32(field int, v float32) pb {
	return binary.LittleEndian.AppendUint32(b.varint(uint64(field<<3|5)), math.Float32bits(v))
}

// A model whose pieces are user-defined (InternLM3's, all of them) is
// matched after the spaces become ▁, longest piece first, each piece whole:
// "▁river" for " river", as sentencepiece gives.
func TestUserDefinedPiecesAreMatchedAfterNormalizing(t *testing.T) {
	var m pb
	for _, p := range []struct {
		text string
		typ  uint64
	}{{"<unk>", pieceUnknown}, {"<s>", pieceControl}, {"The", 4}, {"▁river", 4}, {"▁riv", 4}, {"▁", 4}, {"er", 4}, {"s", 4}, {"r", pieceNormal}, {"i", pieceNormal}, {"ri", pieceNormal}} {
		m = m.bytes(1, pb(nil).bytes(1, []byte(p.text)).f32(2, 0).num(3, p.typ))
	}
	m = m.bytes(2, pb(nil).num(3, spBPE))
	m = m.bytes(3, pb(nil).bytes(1, []byte("identity")).num(3, 0).num(4, 0).num(5, 1))
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.model"), m, 0o644); err != nil {
		t.Fatal(err)
	}
	tk, err := newSentencePiece(dir)
	if err != nil {
		t.Fatal(err)
	}
	// "The", "▁river", "s", "▁", then "ri" merged from normal pieces.
	if got, want := tk.encode("The rivers ri"), []int32{2, 3, 7, 5, 10}; !slices.Equal(got, want) {
		t.Errorf("ids %v, want %v", got, want)
	}
}
