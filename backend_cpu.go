//go:build !(darwin && arm64 && cgo)

package llm

import (
	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// newBackend returns ggml in a build that links it (the Linux release, faster
// on the same cores), else the portable pure-Go CPU backend (Linux, Intel Mac);
// MEMDOORLLM_BACKEND=cpu forces the pure-Go one.
func newBackend() engine.Backend {
	if ggmlBackend != nil && envvar.Getenv("MEMDOORLLM_BACKEND") != "cpu" {
		return ggmlBackend()
	}
	return cpu.New()
}

// hostShared: no backend here measures a device whose memory is the host's
// (backend_mlx.go).
func hostShared() bool { return false }

// Accelerated reports whether the active backend is GPU-accelerated. Always
// false here — the CPU backend runs on the cores. Callers use this to size the
// model: large models are fine on a GPU but decode too slowly on CPU.
func Accelerated() bool { return false }

// EngineInfo describes the auto-detected inference path for this host (for
// `llm status`): the pure-Go CPU backend plus whichever SIMD kernel the CPU
// supports (detected at runtime, no env var).
func EngineInfo() string { return "CPU backend, SIMD: " + cpu.SIMDInfo() }
