package engine

import "github.com/guregodevo/memdoorllm/envvar"

// RoomyRows is MEMDOORLLM_ROOMY_ROWS=1 (with MEMDOORLLM_MOVE_ROWS): a batch's
// stacks of recurrent states and pools of keys and values are made with
// rows to spare. A conversation that joins is written into a free row and
// one that leaves gives its row to the last one; the stacks and the other
// rows stay where they are, and a step reads and writes the stacks' first
// rows. Unset, a join or a leave makes every stack and pool again at the
// batch's size and copies every row into it (findings 132, 151, 152).
var RoomyRows = envvar.Getenv("MEMDOORLLM_ROOMY_ROWS") == "1"
