package blocks

import (
	"math"
	"slices"
	"testing"
)

// A LAYER WHOSE layer_rope_theta IS 0 DOES NOT ROTATE (Muse Glimmer 1.5's
// full attention layers), the others do by the model's base; another base, or
// a list of another length, is refused.
func TestALayerOfRopeThetaZeroDoesNotRotate(t *testing.T) {
	cfg := func(thetas ...any) Config {
		return Config{"rope_parameters": map[string]any{"rope_theta": 500000.0, "rope_type": "default"}, "layer_rope_theta": thetas}
	}
	got, err := layersWithoutRope(cfg(500000.0, 500000.0, 500000.0, 0.0), 4)
	if want := []bool{false, false, false, true}; err != nil || !slices.Equal(got, want) {
		t.Errorf("layers without RoPE %v (%v), want %v", got, err, want)
	}
	if u := cfg(500000.0).Unread(); slices.Contains(u, "layer_rope_theta") {
		t.Errorf("unread keys %v", u)
	}
	for name, c := range map[string]Config{"another base": cfg(10000.0, 0.0), "a short list": cfg(0.0)} {
		if _, err := layersWithoutRope(c, 2); err == nil {
			t.Errorf("%s: not refused", name)
		}
	}
}

// THE TWO WAYS A CONFIG WRITES MUSE GLIMMER'S ATTENTION SCALE GIVE ONE
// NUMBER: read one as the other, 1.5's attention was 11 times too flat and
// it answered no question.
func TestTheTwoConfigsOfAPlainQKNormScaleAlike(t *testing.T) {
	first := plainQKScale(Config{"output_soft_cap_temp": 20.0}, 43.78405189107103, 128)
	later := plainQKScale(Config{"final_logit_softcapping": 20.0}, 3.87, 128)
	if math.Abs(first-later) > 1e-6 || math.Abs(later-0.34206) > 1e-4 {
		t.Errorf("%v and %v, want 0.34206 both", first, later)
	}
}
