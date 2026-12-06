package engine

import "github.com/guregodevo/memdoorllm/envvar"

// MoveRows is MEMDOORLLM_MOVE_ROWS=1 (memdoorllm#95): conversations move into and out
// of a batch's stacks and pools a few layers at a time, and no row is held
// twice beyond those layers. Unset, nothing changes.
var MoveRows = envvar.Getenv("MEMDOORLLM_MOVE_ROWS") == "1"

// OverWriter writes a result over a tensor that owns its buffer, in the
// graph that computes the result: a batch's stacked states replaced in
// place by a plain step (engine.MoveRows). False, with nothing written,
// when dst does not own its buffer or src is not a result still to be
// computed of the same type and size.
type OverWriter interface {
	WriteOver(dst, src Tensor) bool
}
