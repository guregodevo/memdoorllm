package qwen

import (
	"slices"
	"testing"
)

func TestTheTokensAfterTheLastOccurrenceAreProposed(t *testing.T) {
	l := newLookup(3, 4)
	hist := []int32{9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3}
	if got, want := l.propose(hist), []int32{4, 5, 6, 7}; !slices.Equal(got, want) {
		t.Fatalf("proposed %v, want %v", got, want)
	}
}

func TestAProposalStopsAtTheEndOfTheHistory(t *testing.T) {
	l := newLookup(2, 8)
	hist := []int32{5, 6, 7, 5, 6}
	if got, want := l.propose(hist), []int32{7, 5, 6}; !slices.Equal(got, want) {
		t.Fatalf("proposed %v, want %v", got, want)
	}
}

func TestTheLatestOccurrenceWins(t *testing.T) {
	l := newLookup(2, 2)
	hist := []int32{1, 2, 3, 4, 1, 2, 9, 8, 1, 2}
	if got, want := l.propose(hist), []int32{9, 8}; !slices.Equal(got, want) {
		t.Fatalf("proposed %v, want %v", got, want)
	}
}

func TestNothingIsProposedForTokensNotSeenBefore(t *testing.T) {
	l := newLookup(3, 4)
	if got := l.propose([]int32{1, 2, 3, 4, 5, 6}); got != nil {
		t.Fatalf("proposed %v", got)
	}
	if got := l.propose([]int32{1, 2}); got != nil {
		t.Fatalf("proposed %v for a history shorter than the match", got)
	}
}

func TestTheIndexGrowsWithTheHistory(t *testing.T) {
	l := newLookup(2, 3)
	hist := []int32{1, 2, 3, 4}
	if got := l.propose(hist); got != nil {
		t.Fatalf("proposed %v", got)
	}
	hist = append(hist, 1, 2)
	if got, want := l.propose(hist), []int32{3, 4, 1}; !slices.Equal(got, want) {
		t.Fatalf("proposed %v, want %v", got, want)
	}
}
