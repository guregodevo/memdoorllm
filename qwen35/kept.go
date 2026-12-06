package qwen35

import (
	"slices"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// keepSteps is MEMDOORLLM_KEEP_STEPS=0 to turn off: with engine.RoomyRows a
// batch's recorded step is kept when the batch changes, and is the
// recorded step again when as many conversations decode in the same
// stacks and pools. A recorded step reads its rows' tokens and positions
// as inputs and the stacks' first rows: which conversation is in a row
// is not part of it. 8 agents in a closed loop recorded 62 steps in 11.5
// s, 16% of the time (the 27B, RTX 5090, 2026-12-06): a reply ends, the
// batch is one row less, the next turn begins, it is that many again.
var keepSteps = envvar.Getenv("MEMDOORLLM_KEEP_STEPS") != "0"

// stepsKept is the most steps kept: each holds its graph's buffer on the
// device, 66 MiB at 20 rows of the 27B.
const stepsKept = 4

// keptStep is a recorded step and the stacks and pools it runs on.
type keptStep struct {
	step engine.BatchStep
	on   []engine.Tensor
}

// stacksOf is the stacks and pools the conversations decode in, layer
// after layer: nil unless conversation j is row j of each.
func stacksOf(caches [][]qwen.LayerCache) []engine.Tensor {
	var out []engine.Tensor
	for i := range caches[0] {
		switch c0 := caches[0][i].(type) {
		case *LinearCache:
			if c0.lent == nil {
				return nil
			}
			for j := range caches {
				c, ok := caches[j][i].(*LinearCache)
				if !ok || c.lent == nil || c.lent.row != j || c.lent.conv != c0.lent.conv || c.lent.state != c0.lent.state {
					return nil
				}
			}
			out = append(out, c0.lent.conv, c0.lent.state)
		case *qwen.KVCache:
			p, _ := c0.Lent()
			if p == nil {
				return nil
			}
			for j := range caches {
				c, ok := caches[j][i].(*qwen.KVCache)
				if !ok {
					return nil
				}
				if q, r := c.Lent(); q != p || r != j {
					return nil
				}
			}
			out = append(out, p.Tensors()...)
		default:
			return nil
		}
	}
	return out
}

// keep keeps a step that ran rows conversations, the least recently kept
// ended past stepsKept.
func (d *BatchDecoder) keep(rows int, k keptStep) {
	if !keepSteps {
		k.step.Close()
		return
	}
	d.unkeep(rows)
	if d.kept == nil {
		d.kept = map[int]keptStep{}
	}
	d.kept[rows] = k
	d.keptUsed = append(d.keptUsed, rows)
	for len(d.keptUsed) > stepsKept {
		d.unkeep(d.keptUsed[0])
	}
}

// unkeep ends the step kept for rows conversations, if any.
func (d *BatchDecoder) unkeep(rows int) {
	if k, ok := d.kept[rows]; ok {
		k.step.Close()
		delete(d.kept, rows)
	}
	if i := slices.Index(d.keptUsed, rows); i >= 0 {
		d.keptUsed = slices.Delete(d.keptUsed, i, i+1)
	}
}

// Forget ends the steps kept: their stacks and pools are about to be
// made again or given up.
func (d *BatchDecoder) Forget() {
	for _, k := range d.kept {
		k.step.Close()
	}
	d.kept, d.keptUsed = nil, nil
}

// adopt makes the step kept for as many conversations the recorded step
// again, when they decode in the stacks and pools it runs on and it has
// room for their next token. A step kept for that many that is not so is
// ended.
func (d *BatchDecoder) adopt(caches [][]qwen.LayerCache, offsets []int) bool {
	k, ok := d.kept[len(caches)]
	if !ok {
		return false
	}
	on := stacksOf(caches)
	if on == nil || !slices.Equal(on, k.on) || !k.step.FitsRows(offsets) {
		d.unkeep(len(caches))
		return false
	}
	delete(d.kept, len(caches)) // the batch's step now, not a kept one
	if i := slices.Index(d.keptUsed, len(caches)); i >= 0 {
		d.keptUsed = slices.Delete(d.keptUsed, i, i+1)
	}
	d.step, d.stacks = k.step, k.on
	d.members, d.all, d.lens = make([]qwen.LayerCache, len(caches)), make([][]qwen.LayerCache, len(caches)), make([]int, len(caches))
	for j, cs := range caches {
		d.members[j], d.all[j] = cs[0], cs
	}
	return true
}
