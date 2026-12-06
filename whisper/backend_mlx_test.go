//go:build darwin && arm64 && cgo

package whisper

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/mlxc"
)

func testBackend() engine.Backend { return mlxc.New() }
