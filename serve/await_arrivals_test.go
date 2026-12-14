package serve

import (
	"testing"
	"time"
)

func TestTheLoopWaitsForARequestWhoseSetUpRanToJoinTheQueue(t *testing.T) {
	// The bound raised so a slow runner's scheduler cannot end the wait
	// before the goroutine runs: this tests the wait, not the bound.
	defer func(w time.Duration) { arrivalWait = w }(arrivalWait)
	arrivalWait = time.Second
	s := &Server{}
	s.batch.arriving.Add(1)
	go func() {
		time.Sleep(200 * time.Microsecond)
		s.batch.arriving.Add(-1)
	}()
	s.awaitArrivals()
	if n := s.batch.arriving.Load(); n != 0 {
		t.Fatalf("awaitArrivals returned with %d requests still arriving", n)
	}
}

func TestARequestThatNeverJoinsHoldsTheLoopNoLongerThanTheBound(t *testing.T) {
	s := &Server{}
	s.batch.arriving.Add(1)
	t0 := time.Now()
	s.awaitArrivals()
	if d := time.Since(t0); d > 50*arrivalWait {
		t.Fatalf("awaitArrivals waited %v for a request that never joined", d)
	}
}
