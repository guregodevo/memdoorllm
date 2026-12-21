package engine

import "testing"

// ONE CAUSE IS ONE COUNT, and the counts handed out are a copy.
func TestStepsNotRecordedAreCountedByWhy(t *testing.T) {
	before := NotRecordedCounts()
	NotRecorded("a test's reason")
	NotRecorded("a test's reason")
	NotRecorded("another")
	after := NotRecordedCounts()
	if d := after["a test's reason"] - before["a test's reason"]; d != 2 {
		t.Errorf("a test's reason counted %d times, want 2", d)
	}
	if d := after["another"] - before["another"]; d != 1 {
		t.Errorf("another counted %d times, want 1", d)
	}
	after["another"] = 99
	if NotRecordedCounts()["another"] == 99 {
		t.Error("the counts handed out are the counter's own map")
	}
}
