package qwen

import (
	"fmt"
	"strings"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// WidenBits reads st's weights of 3, 5 or 6 bits as 8 (safetensors.File.Widen),
// and says so in the config it returns: for a backend that takes each
// 32-bit word of a weight apart by itself (WholeWords), which values packed
// across words are not. The weights under a prefix in skip, read by row on
// the host at any bits, stay as they are.
func WidenBits(st *safetensors.File, cfg Config, skip []string) (Config, error) {
	over := map[string]QuantSpec{}
names:
	for _, name := range st.Names() {
		base, ok := strings.CutSuffix(name, ".scales")
		if !ok || cfg.QuantModeFor(base) != "" {
			continue
		}
		gs, bits := cfg.QuantFor(base)
		if bits <= 0 || 32%bits == 0 {
			continue
		}
		for _, p := range skip {
			if strings.HasPrefix(name, p) {
				continue names
			}
		}
		if err := st.Widen(base+".weight", bits); err != nil {
			return cfg, fmt.Errorf("a weight of %d bits: %w", bits, err)
		}
		over[base] = QuantSpec{GroupSize: gs, Bits: 8}
	}
	if len(over) == 0 {
		return cfg, nil
	}
	for k, v := range cfg.QuantOverrides {
		if _, ok := over[k]; !ok {
			over[k] = v
		}
	}
	cfg.QuantOverrides = over
	return cfg, nil
}
