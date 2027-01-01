package gguf

import "encoding/binary"

// The types below pack 256 values a block (ggml's QK_K). Each function
// decodes one block, appending its 256 values to out, by the formula of
// ggml's own dequantize_row_* (ggml-quants.c), in the same order of
// operations: a product is rounded to float32 before the minimum is taken
// off, so the values are the same on a CPU that would fuse the two.
//
//	Q2_K  84 bytes: scales[16] (4-bit scale, 4-bit min a group of 16), qs[64] (2 bits a value), d, dmin (f16)
//	Q5_K 176 bytes: d, dmin (f16), scales[12] (6-bit scale and min a group of 32), qh[32] (the 5th bit), qs[128] (4 bits)
//	Q6_K 210 bytes: ql[128] (4 bits), qh[64] (2 bits), scales[16] (int8 a group of 16), d (f16)
const kValues = 256

func dequantQ2K(p []byte, out []float32) []float32 {
	scales, qs := p[0:16], p[16:80]
	d := f16(binary.LittleEndian.Uint16(p[80:82]))
	min := f16(binary.LittleEndian.Uint16(p[82:84]))
	is := 0
	for n := 0; n < kValues; n += 128 {
		q := qs[n/4 : n/4+32]
		for shift := uint(0); shift < 8; shift += 2 {
			for _, half := range [2][]byte{q[0:16], q[16:32]} {
				sc := scales[is]
				is++
				dl, ml := d*float32(sc&0xF), min*float32(sc>>4)
				for _, b := range half {
					out = append(out, float32(dl*float32((b>>shift)&3))-ml)
				}
			}
		}
	}
	return out
}

// scaleMinK4 is ggml's get_scale_min_k4: group j's 6-bit scale and minimum,
// from the 12 bytes the eight groups share.
func scaleMinK4(j int, q []byte) (sc, m uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4), (q[j+4] >> 4) | ((q[j] >> 6) << 4)
}

func dequantQ5K(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	min := f16(binary.LittleEndian.Uint16(p[2:4]))
	scales, qh, qs := p[4:16], p[16:48], p[48:176]
	at := len(out)
	out = append(out, make([]float32, kValues)...)
	y := out[at : at+kValues]
	// 64 values a group: two halves of 32 sharing 32 bytes of nibbles, a
	// fifth bit each in qh. Both halves in one pass, no branch a value: a
	// lookup's rows are decoded on the host every step (78% of the host's
	// time on DeepSeek V4.1 Flash before, 2027-01-01).
	for g := 0; g < 4; g++ {
		ql := qs[32*g : 32*g+32 : 32*g+32]
		sc1, m1 := scaleMinK4(2*g, scales)
		sc2, m2 := scaleMinK4(2*g+1, scales)
		d1, ml1 := d*float32(sc1), min*float32(m1)
		d2, ml2 := d*float32(sc2), min*float32(m2)
		y1, y2 := y[64*g:64*g+32:64*g+32], y[64*g+32:64*g+64:64*g+64]
		sh := uint(2 * g)
		hi := qh[:32:32]
		for l := 0; l < 32; l++ {
			h := hi[l] >> sh
			y1[l] = float32(d1*float32(ql[l]&0xF|h&1<<4)) - ml1
			y2[l] = float32(d2*float32(ql[l]>>4|h&2<<3)) - ml2
		}
	}
	return out
}

func dequantQ6K(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[208:210]))
	at := len(out)
	out = append(out, make([]float32, kValues)...)
	y := out[at:]
	for n := 0; n < kValues; n += 128 {
		ql, qh, sc := p[n/2:n/2+64], p[128+n/4:128+n/4+32], p[192+n/16:192+n/16+8]
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int8(ql[l]&0xF|(qh[l]>>0&3)<<4) - 32
			q2 := int8(ql[l+32]&0xF|(qh[l]>>2&3)<<4) - 32
			q3 := int8(ql[l]>>4|(qh[l]>>4&3)<<4) - 32
			q4 := int8(ql[l+32]>>4|(qh[l]>>6&3)<<4) - 32
			y[n+l] = d * float32(int8(sc[is])) * float32(q1)
			y[n+l+32] = d * float32(int8(sc[is+2])) * float32(q2)
			y[n+l+64] = d * float32(int8(sc[is+4])) * float32(q3)
			y[n+l+96] = d * float32(int8(sc[is+6])) * float32(q4)
		}
	}
	return out
}
