package engine

import "sync"

// notRecorded counts the decode steps that were computed as they came
// rather than recorded or replayed, by why: a backend that drops a
// recording says so here (ggml's spoil), and so does a decoder that does
// not begin one (qwen35's record). A step that runs unrecorded gives the
// same tokens many times slower, and fails nothing: Qwen4 at 20 rows past
// its indexers' budget ran 17.9 tok/s against 310.2 (finding 434). The
// server's /metrics gives the counts and a benchmark prints them.
var notRecorded struct {
	mu sync.Mutex
	n  map[string]int64
}

// NotRecorded counts one step not recorded for why: a reason with no
// number in it, so one cause is one count.
func NotRecorded(why string) {
	notRecorded.mu.Lock()
	if notRecorded.n == nil {
		notRecorded.n = map[string]int64{}
	}
	notRecorded.n[why]++
	notRecorded.mu.Unlock()
}

// NotRecordedCounts is the steps not recorded since the process began, by
// why.
func NotRecordedCounts() map[string]int64 {
	notRecorded.mu.Lock()
	defer notRecorded.mu.Unlock()
	out := make(map[string]int64, len(notRecorded.n))
	for k, v := range notRecorded.n {
		out[k] = v
	}
	return out
}
