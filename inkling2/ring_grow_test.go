package inkling2

import "testing"

// A fitted ring is tight the first time, and one that outgrows the last
// gets 1.5 times its room, at most the window: 16 agents' rings grew 608,
// 736, 768, 800, 832 slots, every row stacked again each time. A ring for
// rows that reach less than the last is tight again (a batch stacked anew).
func TestAFittedRingThatIsOutgrownGrowsByHalf(t *testing.T) {
	old := ringGrow
	t.Cleanup(func() { ringGrow = old })
	for _, c := range []struct {
		grow  float64
		needs []int
		want  []int
	}{
		{1.5, []int{600, 723, 1000, 1100}, []int{608, 928, 1024, 1024}},
		{1.5, []int{600, 300, 400}, []int{608, 320, 480}},
		{0, []int{600, 723, 739}, []int{608, 736, 768}},
	} {
		ringGrow = c.grow
		x := &ctx{}
		for i, need := range c.needs {
			if got := x.fitRing(need, 1024); got != c.want[i] {
				t.Errorf("grow %v, needs %v: ring %d for %d, want %d", c.grow, c.needs, got, need, c.want[i])
			}
		}
	}
}
