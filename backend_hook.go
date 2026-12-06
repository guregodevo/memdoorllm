package llm

import "github.com/guregodevo/memdoorllm/engine"

// ggmlBackend is set by backend_ggml.go in a build with the ggml tag, and
// then runs the engine on ggml (CPU, or the device MEMDOORLLM_GGML_DEVICE names)
// unless MEMDOORLLM_BACKEND=cpu. Nil in every other build.
var ggmlBackend func() engine.Backend
