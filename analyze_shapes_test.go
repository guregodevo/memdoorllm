package llm

import "testing"

// The analyzer's default grid is capped at the streams the server was told
// (MEMDOORLLM_PARALLEL): a server at 8 streams runs no load of 16 or more
// (memdoorllm#526).
func TestAnalyzeShapesCapAtStreams(t *testing.T) {
	all := analyzeShapes(131072, 0)
	var maxAll int
	for _, s := range all {
		maxAll = max(maxAll, s.Streams)
	}
	if maxAll != 32 {
		t.Fatalf("no cap: largest streams %d, want 32", maxAll)
	}
	capped := analyzeShapes(131072, 8)
	if len(capped) == 0 {
		t.Fatal("capped grid is empty")
	}
	for _, s := range capped {
		if s.Streams > 8 {
			t.Fatalf("capped at 8: a load of %d streams", s.Streams)
		}
	}
	// 8 streams at the window: the same shapes as the uncapped grid's up to 8.
	want := 0
	for _, s := range all {
		if s.Streams <= 8 {
			want++
		}
	}
	if len(capped) != want {
		t.Fatalf("capped grid has %d shapes, the uncapped grid %d with streams <= 8", len(capped), want)
	}
	// The cap holds at the one stream a default server serves.
	for _, s := range analyzeShapes(131072, 1) {
		if s.Streams != 1 {
			t.Fatalf("at 1 stream: a load of %d streams", s.Streams)
		}
	}
}
