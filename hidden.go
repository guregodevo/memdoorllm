package llm

import (
	"fmt"
)

// HiddenStates is the residual stream of one prompt at its last positions.
type HiddenStates struct {
	// Tokens is the prompt's length; Width is one state's.
	Tokens, Width int
	Layers        []int
	// Positions are the token positions read, rising; the last is Tokens-1.
	Positions []int
	// States[i][p] is the state after block Layers[i] at Positions[p].
	States [][][]float32
}

// Hidden reads the residual stream after each of layers' blocks (0 is the
// first) at the last `last` tokens of the prompt: msgs through the chat
// template at effort, then prefix, the start of a reply, as it is. It is a
// forward pass of its own on no session: the conversations' caches are not
// read and not changed.
func (e *Engine) Hidden(msgs []Message, effort, prefix string, layers []int, last int) (HiddenStates, error) {
	if e.q35 == nil {
		return HiddenStates{}, fmt.Errorf("hidden states: model_type %q is not read (the Qwen3.5 family is)", e.mtype)
	}
	n := e.q35.Cfg.Layers
	if len(layers) == 0 {
		return HiddenStates{}, fmt.Errorf("hidden states: no layer asked (0 to %d)", n-1)
	}
	for _, l := range layers {
		if l < 0 || l >= n {
			return HiddenStates{}, fmt.Errorf("hidden states: layer %d is not one of 0 to %d", l, n-1)
		}
	}
	ids := e.tok.Encode(e.prompt(msgs, Options{ReasoningEffort: effort}) + prefix)
	if len(ids) == 0 {
		return HiddenStates{}, fmt.Errorf("hidden states: the prompt has no token")
	}
	if e.window > 0 && len(ids) > e.window {
		return HiddenStates{}, fmt.Errorf("hidden states: the prompt is %d tokens, the model's context %d", len(ids), e.window)
	}
	if last <= 0 {
		last = 1
	}
	if last > len(ids) {
		last = len(ids)
	}
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	defer sweep(e.bk)
	width := e.q35.Cfg.Hidden
	hs := HiddenStates{Tokens: len(ids), Width: width, Layers: append([]int(nil), layers...)}
	for p := len(ids) - last; p < len(ids); p++ {
		hs.Positions = append(hs.Positions, p)
	}
	for _, t := range e.q35.Hidden(e.bk, ids, layers) {
		v := e.bk.Floats(e.bk.Slice(t, 1, len(ids)-last, len(ids)))
		if len(v) != last*width {
			return HiddenStates{}, fmt.Errorf("hidden states: read %d values for %d positions of %d", len(v), last, width)
		}
		rows := make([][]float32, last)
		for p := range rows {
			rows[p] = v[p*width : (p+1)*width]
		}
		hs.States = append(hs.States, rows)
	}
	return hs, nil
}
