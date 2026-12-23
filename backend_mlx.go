//go:build darwin && arm64 && cgo

package llm

import (
	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/mlxc"
)

// newBackend returns the Apple-Silicon MLX backend by default. Setting
// MEMDOORLLM_BACKEND=cpu forces the portable pure-Go backend instead — used to
// validate the Linux/Intel path on a Mac, and available as a fallback. Any
// other value (or unset) keeps MLX. mlxc is imported only here, so non-darwin
// builds never pull in its cgo.
func newBackend() engine.Backend {
	switch envvar.Getenv("MEMDOORLLM_BACKEND") {
	case "cpu":
		return cpu.New()
	case "ggml":
		if ggmlBackend != nil {
			return ggmlBackend()
		}
	}
	return mlxc.New()
}

// hostShared reports that the device's memory is the host's (MLX: a Mac's
// unified memory): a load that fills it takes it from the machine's other
// programs, so nothing measures a model's memory there unasked (open,
// Explain); memdoorllm analyze run does, when the user runs it.
func hostShared() bool {
	switch envvar.Getenv("MEMDOORLLM_BACKEND") {
	case "cpu":
		return false
	case "ggml":
		return ggmlBackend == nil
	}
	return true
}

// Accelerated reports whether the active backend is GPU-accelerated (MLX on
// Apple Silicon) — true unless MEMDOORLLM_BACKEND=cpu forces the pure-Go backend.
// Callers use this to size the model: large models are fine on a GPU but decode
// too slowly on CPU.
func Accelerated() bool { return envvar.Getenv("MEMDOORLLM_BACKEND") != "cpu" }

// EngineInfo describes the auto-detected inference path for this host (for
// `llm status`).
func EngineInfo() string {
	switch envvar.Getenv("MEMDOORLLM_BACKEND") {
	case "cpu":
		return "CPU backend (forced), SIMD: " + cpu.SIMDInfo()
	case "ggml":
		if ggmlBackend != nil {
			return "ggml backend (forced): " + ggmlBackend().Version()
		}
	}
	return "MLX backend (Metal GPU)"
}
