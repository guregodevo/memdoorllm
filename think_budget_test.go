package llm

import "testing"

// innerGrammar records what the budget passes on.
type innerGrammar struct {
	active   bool
	advanced []int32
}

func (g *innerGrammar) Active() bool         { return g.active }
func (g *innerGrammar) Allows(id int32) bool { return id == 7 }
func (g *innerGrammar) Advance(id int32)     { g.advanced = append(g.advanced, id) }
func (g *innerGrammar) InString() bool       { return g.active }

func TestAThinkBudgetAllowsOnlyTheClosingTagOnceSpent(t *testing.T) {
	const closeID = 99
	g := &thinkBudget{closeID: closeID, budget: 3}
	for i := int32(0); i < 3; i++ {
		if g.Active() {
			t.Fatalf("active after %d tokens of a budget of 3", i)
		}
		g.Advance(i)
	}
	if !g.Active() || g.Allows(1) || !g.Allows(closeID) {
		t.Fatalf("a spent budget: active %v, allows another token %v, allows the closing tag %v", g.Active(), g.Allows(1), g.Allows(closeID))
	}
	g.Advance(closeID)
	if g.Active() || !g.Allows(1) {
		t.Fatalf("after the block closed: active %v, allows %v", g.Active(), g.Allows(1))
	}
}

func TestAThinkBudgetLeavesAReplyThatClosesItsBlockInTimeAlone(t *testing.T) {
	g := &thinkBudget{closeID: 99, budget: 3}
	g.Advance(1)
	g.Advance(99)
	for i := int32(0); i < 10; i++ {
		g.Advance(i)
		if g.Active() {
			t.Fatalf("active %d tokens after the block closed", i+1)
		}
	}
}

func TestAThinkBudgetIsTheInnerGrammarOtherwise(t *testing.T) {
	in := &innerGrammar{active: true}
	g := &thinkBudget{inner: in, closeID: 99, budget: 2}
	if !g.Active() || !g.Allows(7) || g.Allows(8) || !g.InString() {
		t.Fatal("under the budget the inner grammar decides")
	}
	g.Advance(1)
	g.Advance(2)
	if g.Allows(7) || !g.Allows(99) || g.InString() {
		t.Fatal("a spent budget overrides the inner grammar")
	}
	g.Advance(99)
	g.Advance(7)
	if len(in.advanced) != 4 {
		t.Fatalf("the inner grammar saw %d of 4 tokens", len(in.advanced))
	}
	if !g.Active() || !g.Allows(7) || g.Allows(8) {
		t.Fatal("after the block closed the inner grammar decides again")
	}
}

func TestNoThinkBudgetIsSetByDefault(t *testing.T) {
	t.Setenv(thinkBudgetEnv, "")
	if n := thinkBudgetTokens(); n != 0 {
		t.Fatalf("unset: %d", n)
	}
	t.Setenv(thinkBudgetEnv, "4096")
	if n := thinkBudgetTokens(); n != 4096 {
		t.Fatalf("4096: %d", n)
	}
	t.Setenv(thinkBudgetEnv, "-1")
	if n := thinkBudgetTokens(); n != 0 {
		t.Fatalf("a negative value: %d", n)
	}
}
