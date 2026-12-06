package engine

import "github.com/guregodevo/memdoorllm/envvar"

// RoomyRows is MEMDOORLLM_ROOMY_ROWS=1 (with MEMDOORLLM_MOVE_ROWS): a batch's
// stacks of recurrent states are made with rows to spare. A conversation
// that joins is written into a free row and one that leaves is closed up
// by moving the rows after it down, the stack and the other rows where
// they are; a step reads and writes the stack's first rows. Unset, a join
// or a leave makes every stack again at the batch's size and copies every
// row into it (finding 132).
var RoomyRows = envvar.Getenv("MEMDOORLLM_ROOMY_ROWS") == "1"
