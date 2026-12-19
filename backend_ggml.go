//go:build ggml

package llm

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

func init() {
	ggmlBackend = func() engine.Backend { return ggml.New() }
	ggmlFastPath = ggml.SetFastPath
	jitNodes = ggml.JITNodes
}
