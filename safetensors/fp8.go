package safetensors

import "math"

// E4M3 is a float8_e4m3fn's value as f32 (DeepSeek V3's and V3.2's weights):
// one sign bit, four of exponent with bias 7, three of mantissa; the largest
// with a fraction is 448, and 0x7F and 0xFF are NaN (no infinities).
func E4M3(x byte) float32 {
	exp, man := int(x>>3)&0xF, x&7
	var v float32
	switch {
	case exp == 0xF && man == 7: // NaN
		return float32(math.NaN())
	case exp == 0: // subnormal (and zero): man·2^-9
		v = float32(man) / 512
	default:
		v = float32(1+float32(man)/8) * float32(math.Ldexp(1, exp-7))
	}
	if x&0x80 != 0 {
		v = -v
	}
	return v
}
