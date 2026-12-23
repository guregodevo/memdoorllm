package qwen

import "github.com/guregodevo/memdoorllm/engine"

// StackedProj is one projection's stacked weight/scales/biases tensors.
type StackedProj struct {
	W, S, B engine.Tensor
}
