package tokenizer

import (
	"encoding/binary"
	"fmt"
	"math"
)

// A sentencepiece tokenizer.model, read from its protobuf
// (sentencepiece_model.proto) with no library: the fields encoding needs.

// Piece types.
const (
	pieceNormal      = 1
	pieceUnknown     = 2
	pieceControl     = 3
	pieceUserDefined = 4
	pieceUnused      = 5
	pieceByte        = 6
)

// Model types.
const (
	spUnigram = 1
	spBPE     = 2
)

type spPiece struct {
	text  string
	score float32
	typ   int
}

type spModel struct {
	pieces []spPiece
	// trainer_spec
	modelType    int
	byteFallback bool
	unkID        int
	splitDigits  bool
	// normalizer_spec
	normName        string
	charsmap        []byte
	addDummyPrefix  bool
	removeExtraWS   bool
	escapeWS        bool
	samples         [][2]string // self_test_data: input and its expected pieces
	treatWSAsSuffix bool
}

type pbReader struct {
	b   []byte
	pos int
}

func (r *pbReader) varint() (uint64, error) {
	v, n := binary.Uvarint(r.b[r.pos:])
	if n <= 0 {
		return 0, fmt.Errorf("a bad varint at %d", r.pos)
	}
	r.pos += n
	return v, nil
}

// field reads a field's number, wire type and payload: varint value, or
// bytes, or a fixed32.
func (r *pbReader) field() (num int, wire int, v uint64, data []byte, err error) {
	key, err := r.varint()
	if err != nil {
		return
	}
	num, wire = int(key>>3), int(key&7)
	switch wire {
	case 0:
		v, err = r.varint()
	case 1:
		if r.pos+8 > len(r.b) {
			return 0, 0, 0, nil, fmt.Errorf("a fixed64 past the end")
		}
		v = binary.LittleEndian.Uint64(r.b[r.pos:])
		r.pos += 8
	case 2:
		var n uint64
		if n, err = r.varint(); err != nil {
			return
		}
		if r.pos+int(n) > len(r.b) {
			return 0, 0, 0, nil, fmt.Errorf("%d bytes past the end", n)
		}
		data = r.b[r.pos : r.pos+int(n)]
		r.pos += int(n)
	case 5:
		if r.pos+4 > len(r.b) {
			return 0, 0, 0, nil, fmt.Errorf("a fixed32 past the end")
		}
		v = uint64(binary.LittleEndian.Uint32(r.b[r.pos:]))
		r.pos += 4
	default:
		err = fmt.Errorf("wire type %d", wire)
	}
	return
}

func parseSPModel(b []byte) (*spModel, error) {
	m := &spModel{addDummyPrefix: true, removeExtraWS: true, escapeWS: true, unkID: 0, modelType: spUnigram}
	r := &pbReader{b: b}
	for r.pos < len(b) {
		num, _, _, data, err := r.field()
		if err != nil {
			return nil, err
		}
		switch num {
		case 1:
			p := spPiece{typ: pieceNormal}
			pr := &pbReader{b: data}
			for pr.pos < len(data) {
				n, _, v, d, err := pr.field()
				if err != nil {
					return nil, err
				}
				switch n {
				case 1:
					p.text = string(d)
				case 2:
					p.score = math.Float32frombits(uint32(v))
				case 3:
					p.typ = int(v)
				}
			}
			m.pieces = append(m.pieces, p)
		case 2:
			tr := &pbReader{b: data}
			for tr.pos < len(data) {
				n, _, v, _, err := tr.field()
				if err != nil {
					return nil, err
				}
				switch n {
				case 3:
					m.modelType = int(v)
				case 24:
					m.treatWSAsSuffix = v != 0
				case 25:
					m.splitDigits = v != 0
				case 35:
					m.byteFallback = v != 0
				case 40:
					m.unkID = int(v)
				}
			}
		case 3:
			nr := &pbReader{b: data}
			for nr.pos < len(data) {
				n, _, v, d, err := nr.field()
				if err != nil {
					return nil, err
				}
				switch n {
				case 1:
					m.normName = string(d)
				case 2:
					m.charsmap = d
				case 3:
					m.addDummyPrefix = v != 0
				case 4:
					m.removeExtraWS = v != 0
				case 5:
					m.escapeWS = v != 0
				}
			}
		case 4:
			sr := &pbReader{b: data}
			for sr.pos < len(data) {
				n, _, _, d, err := sr.field()
				if err != nil {
					return nil, err
				}
				if n != 1 {
					continue
				}
				var s [2]string
				er := &pbReader{b: d}
				for er.pos < len(d) {
					k, _, _, x, err := er.field()
					if err != nil {
						return nil, err
					}
					if k == 1 || k == 2 {
						s[k-1] = string(x)
					}
				}
				m.samples = append(m.samples, s)
			}
		}
	}
	if len(m.pieces) == 0 {
		return nil, fmt.Errorf("no pieces")
	}
	return m, nil
}
