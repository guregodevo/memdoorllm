package inkling2

import (
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// A BATCH LENDS NO ROW PAST ITS OWN.
//
// A step over 40 conversations beside a batch that stacked 4 rows asks of
// each conversation not decoding whether its row is lent (stepOn): past
// the batch's rows the answer is no, not an index out of range (a server
// whose 40 slots were taken in one round, 2026-12-09).
func TestABatchLendsNoRowPastItsOwn(t *testing.T) {
	cs := []qwen.LayerCache{&VisitCache{}}
	rb := &rowBatch{rows: make([][]qwen.LayerCache, 4), fixed: true}
	rb.rows[3] = cs
	if !rb.lends(3, cs) {
		t.Error("the batch's own row 3 is not lent")
	}
	if rb.lends(4, cs) || rb.lends(39, cs) {
		t.Error("a row past the batch's 4 is lent")
	}
}
