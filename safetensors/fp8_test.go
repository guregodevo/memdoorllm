package safetensors

import (
	"math"
	"testing"
)

// E4M3 decodes float8_e4m3fn as torch does: 0x38 is 1.0, 0x7E is 448 (the
// largest finite), 0x7F and 0xFF are NaN, 0x01 is the smallest subnormal,
// and the sign bit negates.

func TestE4M3IsFloat8E4M3FN(t *testing.T) {
	for _, c := range []struct {
		code byte
		want float32
	}{
		{0x00, 0}, {0x01, 1.0 / 512}, {0x07, 7.0 / 512}, {0x08, 1.0 / 64},
		{0x38, 1}, {0x39, 1.125}, {0x40, 2}, {0x7e, 448},
		{0x80, 0}, {0x81, -1.0 / 512}, {0xb8, -1}, {0xfe, -448},
	} {
		if got := E4M3(c.code); got != c.want {
			t.Errorf("E4M3(0x%02x) = %v, want %v", c.code, got, c.want)
		}
	}
	for _, code := range []byte{0x7f, 0xff} {
		if v := E4M3(code); !math.IsNaN(float64(v)) {
			t.Errorf("E4M3(0x%02x) = %v, want NaN", code, v)
		}
	}
	// Every finite code is exact in f32 and monotone in the magnitude.
	prev := float32(-1)
	for c := byte(0); c < 0x7f; c++ {
		v := E4M3(c)
		if math.IsNaN(float64(v)) || v < prev {
			t.Fatalf("code 0x%02x: %v is not above %v", c, v, prev)
		}
		prev = v
	}
	if E4M3(0x7e) != 448 {
		t.Errorf("largest finite is %v, want 448", E4M3(0x7e))
	}
}
