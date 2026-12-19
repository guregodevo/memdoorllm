//go:build ggml

package qwen35

import (
	"math/rand"
	"slices"
	"sort"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
)

// Group-limited routing picks transformers' DeepSeek V3 experts: the K
// highest within the TopGroups groups whose two highest scores sum most.
func TestGroupsPickDeepSeekV3sExperts(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	const L, E, G, TG, K = 5, 64, 8, 3, 6
	r := rand.New(rand.NewSource(1))
	v := make([]float32, L*E)
	for i := range v {
		v[i] = r.Float32()
	}
	e := &Experts{Groups: G, TopGroups: TG}
	lo := engine.Backend(b).(engine.LoopOps)
	idx := b.Floats(b.Cast(lo.TopK(e.groupPick(b, lo, b.FromFloats(v, 1, L, E), L), K), engine.F32))
	n := E / G
	for l := 0; l < L; l++ {
		row := v[l*E : (l+1)*E]
		type gs struct {
			g int
			s float32
		}
		var groups []gs
		for g := 0; g < G; g++ {
			s := slices.Clone(row[g*n : (g+1)*n])
			sort.Slice(s, func(i, j int) bool { return s[i] > s[j] })
			groups = append(groups, gs{g, s[0] + s[1]})
		}
		sort.Slice(groups, func(i, j int) bool { return groups[i].s > groups[j].s })
		var cand []int
		for _, g := range groups[:TG] {
			for j := 0; j < n; j++ {
				cand = append(cand, g.g*n+j)
			}
		}
		sort.Slice(cand, func(i, j int) bool { return row[cand[i]] > row[cand[j]] })
		want := slices.Clone(cand[:K])
		var got []int
		for _, x := range idx[l*K : (l+1)*K] {
			got = append(got, int(x))
		}
		slices.Sort(want)
		slices.Sort(got)
		if !slices.Equal(got, want) {
			t.Errorf("row %d: experts %v, want %v", l, got, want)
		}
	}
}
