//go:build !(darwin && arm64 && cgo)

package whisper

import (
	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

func testBackend() engine.Backend { return cpu.New() }
