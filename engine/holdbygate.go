package engine

import "github.com/guregodevo/memdoorllm/envvar"

// HoldByGate is MEMDOORLLM_HOLD_BY_GATE=1: on fixed rows (MEMDOORLLM_FIXED_ROWS=1) a
// held row's recurrent state is kept by its gates, 1 for the decay and 0
// for the write, so the scan leaves the state as it read it and may write
// in place. Unset, the step computes every row's new state beside the old
// one and blends the two, old·off + new·on, over every layer's whole
// state: 4 multiplies and 2 adds a layer, +10 ms a 12-row step of the 27B
// on an RTX 5090 (2026-12-02). vLLM's decode kernel skips a row with no
// state index (fused_recurrent_gated_delta_rule_packed_decode).
var HoldByGate = envvar.Getenv("MEMDOORLLM_HOLD_BY_GATE") == "1"
