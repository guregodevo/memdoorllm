package qwen

import (
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// deviceDraw is the GPU sampler's draw (scripts/ggml-patches/sample.py,
// memdoorllm_sample_rows) written in Go: one row's settings and ring as
// sampleRows writes them, its candidates in any order.
func deviceDraw(ids []int32, vals []float32, set, ring []int32) int32 {
	W := len(ring)
	seed := uint64(uint32(set[0])) | uint64(uint32(set[1]))<<32
	pos, topk, lastn := int(set[2]), int(set[3]), int(set[4])
	temp, topp, pen := math.Float32frombits(uint32(set[5])), math.Float32frombits(uint32(set[6])), math.Float32frombits(uint32(set[7]))
	K := len(ids)
	v := make([]float32, K)
	for t := range ids {
		x := vals[t]
		if pen > 1 && pos > 0 {
			n := min(min(lastn, W), pos)
			if lastn <= 0 {
				n = min(W, pos)
			}
			for j := 0; j < n; j++ {
				if ring[(pos-1-j)%W] == ids[t] {
					if x > 0 {
						x /= pen
					} else {
						x *= pen
					}
					break
				}
			}
		}
		v[t] = x
	}
	rank := make([]int, K)
	for t := range ids {
		r := 0
		for j := range ids {
			if v[j] > v[t] || (v[j] == v[t] && ids[j] < ids[t]) {
				r++
			}
		}
		rank[r] = t
	}
	if topk <= 0 || topk > K {
		topk = K
	}
	if !(temp > 0) {
		return ids[rank[0]]
	}
	if topp <= 0 || topp > 1 {
		topp = 1
	}
	inv := 1.0 / float64(temp)
	top := float64(v[rank[0]])
	total := 0.0
	for r := 0; r < topk; r++ {
		total += math.Exp((float64(v[rank[r]]) - top) * inv)
	}
	cum, cut := 0.0, topk
	for r := 0; r < topk; r++ {
		cum += math.Exp((float64(v[rank[r]]) - top) * inv)
		if cum >= float64(topp)*total {
			cut = r + 1
			break
		}
	}
	x := drawUniform(seed, pos) * cum
	acc, pick := 0.0, cut-1
	for r := 0; r < cut; r++ {
		acc += math.Exp((float64(v[rank[r]]) - top) * inv)
		if x <= acc {
			pick = r
			break
		}
	}
	return ids[rank[pick]]
}

// THE DEVICE'S DRAW IS THE HOST'S: the GPU sampler's algorithm, fed what
// sampleRows writes for a reply, draws the token sampleCandidates draws,
// over random candidates with ties, penalties, temperatures and top-p, and
// replies longer than the ring.
func TestTheDevicesDrawIsTheHosts(t *testing.T) {
	src := rand.New(rand.NewSource(11))
	const V, K = 400, 20
	W := engine.SampleWindow
	for trial := 0; trial < 3000; trial++ {
		logits := make([]float32, V)
		for i := range logits {
			logits[i] = float32(src.NormFloat64() * 3)
		}
		if trial%4 == 0 {
			for i := 0; i < 8; i++ {
				logits[src.Intn(V)] = 9
			}
		}
		order := src.Perm(V)
		cand := make([]int32, K+W)
		for i := range cand {
			cand[i] = int32(order[i])
		}
		vals := make([]float32, len(cand))
		for i, id := range cand {
			vals[i] = logits[id]
		}
		gen := make([]int32, src.Intn(3*W))
		for i := range gen {
			gen[i] = cand[src.Intn(len(cand))]
		}
		p := SampleParams{Temp: 0.5 + float32(trial%4)*0.3, TopK: K, TopP: []float32{0.95, 1, 0.5, 0}[trial%4], Seed: uint64(trial) * 7919}
		if trial%2 == 1 {
			p.RepeatPenalty, p.RepeatLastN = 1.1+float32(trial%5)*0.3, W-(trial%3)*10
		}
		g := &Gen{p: p, gen: gen}
		set, ring := sampleRows([]*Gen{g})
		want := sampleCandidates(cand, vals, p, gen)
		if got := deviceDraw(cand, vals, set, ring); got != want {
			t.Fatalf("trial %d: the device draws %d, the host %d", trial, got, want)
		}
	}
}
