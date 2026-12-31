package qwen35

import (
	"encoding/json"
	"fmt"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// LoadGGUF loads the model a GGUF holds (the first file of a split one) on
// its description (blocks.OpenGGUF): the stack LoadDescribed loads from a
// checkpoint, its weights on the device as the file stores them. Close the
// checkpoint when the model is no longer read from it.
func LoadGGUF(b engine.Backend, path string) (*Model, *safetensors.File, error) {
	d, cfg, st, err := DescribeGGUF(path)
	if err != nil {
		return nil, nil, err
	}
	m, err := LoadDescribed(b, st, cfg, d)
	if err != nil {
		st.Close()
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, st, nil
}

// DescribeGGUF is the description, the config and the open file of the
// model a GGUF holds, nothing loaded: what LoadGGUF loads and what a plan
// made before it reads (llm.Explain).
func DescribeGGUF(path string) (blocks.Model, qwen.Config, *safetensors.File, error) {
	d, c, st, err := blocks.OpenGGUF(path)
	if err != nil {
		return blocks.Model{}, qwen.Config{}, nil, err
	}
	raw, err := json.Marshal(c)
	if err == nil {
		var cfg qwen.Config
		if cfg, err = qwen.ParseConfig(raw, path); err == nil {
			// As a described checkpoint's (describe): the heads the caches hold.
			cfg.Layers = len(d.Layers)
			if d.Dims.HeadDim > 0 {
				cfg.HeadDim, cfg.NKVHeads = d.Dims.HeadDim, d.Dims.KVHeads
			}
			return d, cfg, st, nil
		}
	}
	st.Close()
	return blocks.Model{}, qwen.Config{}, nil, fmt.Errorf("%s: %w", path, err)
}
