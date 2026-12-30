package gguf

import "encoding/binary"

// The IQ types store, for each 8 values, an index into a codebook of
// magnitudes (iqgrids.go, ggml's tables) and 7 or 8 bits of signs, with a
// scale for each 32 values on top of the block's f16. Each function decodes
// one block of 256 by the formula of ggml's dequantize_row_iq* (ggml-quants.c).
//
//	IQ2_XXS 66 bytes: d, then 8 × (4 codebook bytes, a u32: 4 × 7 bits of signs and a 4-bit scale)
//	IQ2_XS  74 bytes: d, qs[32] u16 (9 bits of index, 7 of signs), scales[8] (two 4-bit scales)
//	IQ2_S   82 bytes: d, qs[32], signs[32], qh[8] (the indices' bits 8 and 9), scales[8]
//	IQ3_XXS 98 bytes: d, qs[64] (an index for each 4 values), 8 × a u32 of signs and scale
//	IQ1_S   50 bytes: d, qs[32], qh[8] u16 (4 × 3 index bits, a 3-bit scale, the shift's sign)

// signed appends 8 values: scale × a codebook entry's bytes, each negated
// where its bit of signs is set.
func signed(out []float32, scale float32, grid uint64, signs uint8) []float32 {
	for j := uint(0); j < 8; j++ {
		v := scale * float32(uint8(grid>>(8*j)))
		if signs&(1<<j) != 0 {
			v = -v
		}
		out = append(out, v)
	}
	return out
}

func dequantIQ2XXS(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	for ib := 0; ib < 8; ib++ {
		q := p[2+8*ib : 10+8*ib]
		aux := binary.LittleEndian.Uint32(q[4:8])
		db := d * (0.5 + float32(aux>>28)) * 0.25
		for l := uint(0); l < 4; l++ {
			out = signed(out, db, iq2xxsGrid[q[l]], iqSigns[(aux>>(7*l))&127])
		}
	}
	return out
}

func dequantIQ2XS(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	scales := p[66:74]
	for ib := 0; ib < 8; ib++ {
		db := [2]float32{d * (0.5 + float32(scales[ib]&0xF)) * 0.25, d * (0.5 + float32(scales[ib]>>4)) * 0.25}
		for l := 0; l < 4; l++ {
			q := binary.LittleEndian.Uint16(p[2+2*(4*ib+l):])
			out = signed(out, db[l/2], iq2xsGrid[q&511], iqSigns[q>>9])
		}
	}
	return out
}

func dequantIQ2S(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	qs, signs, qh, scales := p[2:34], p[34:66], p[66:74], p[74:82]
	for ib := 0; ib < 8; ib++ {
		db := [2]float32{d * (0.5 + float32(scales[ib]&0xF)) * 0.25, d * (0.5 + float32(scales[ib]>>4)) * 0.25}
		for l := 0; l < 4; l++ {
			idx := uint32(qs[4*ib+l]) | (uint32(qh[ib])<<uint(8-2*l))&0x300
			out = signed(out, db[l/2], iq2sGrid[idx], signs[4*ib+l])
		}
	}
	return out
}

func dequantIQ3XXS(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	qs, tail := p[2:66], p[66:98]
	for ib := 0; ib < 8; ib++ {
		aux := binary.LittleEndian.Uint32(tail[4*ib:])
		db := d * (0.5 + float32(aux>>28)) * 0.5
		for l := 0; l < 4; l++ {
			grid := uint64(iq3xxsGrid[qs[8*ib+2*l]]) | uint64(iq3xxsGrid[qs[8*ib+2*l+1]])<<32
			out = signed(out, db, grid, iqSigns[(aux>>uint(7*l))&127])
		}
	}
	return out
}

func dequantIQ1S(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	qs := p[2:34]
	for ib := 0; ib < 8; ib++ {
		qh := binary.LittleEndian.Uint16(p[34+2*ib:])
		dl := d * float32(2*int((qh>>12)&7)+1)
		delta := float32(0.125)
		if qh&0x8000 != 0 {
			delta = -delta
		}
		for l := 0; l < 4; l++ {
			grid := iq1sGrid[uint16(qs[4*ib+l])|((qh>>uint(3*l))&7)<<8]
			for j := uint(0); j < 8; j++ {
				out = append(out, dl*(float32(int8(grid>>(8*j)))+delta))
			}
		}
	}
	return out
}
