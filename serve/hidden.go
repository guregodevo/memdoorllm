package serve

import (
	"fmt"
	"net/http"

	llm "github.com/guregodevo/memdoorllm"
)

// HiddenReader is a Generator whose residual stream a request may read
// (llm.Engine on the Qwen3.5 family, hidden.go).
type HiddenReader interface {
	Hidden(msgs []llm.Message, effort, prefix string, layers []int, last int) (llm.HiddenStates, error)
}

// maxHiddenValues bounds one answer: layers x positions x width floats.
const maxHiddenValues = 8 << 20

type hiddenRequest struct {
	Messages        []chatMessage `json:"messages"`
	ReasoningEffort string        `json:"reasoning_effort"`
	// Prefix is the start of the reply, added after the template as it is.
	Prefix string `json:"prefix"`
	Layers []int  `json:"layers"`
	// Last is how many of the prompt's last tokens are read (0: one).
	Last int `json:"last"`
}

type hiddenAnswer struct {
	Tokens    int           `json:"tokens"`
	Width     int           `json:"width"`
	Layers    []int         `json:"layers"`
	Positions []int         `json:"positions"`
	States    [][][]float32 `json:"states"`
}

// handleHidden answers the residual stream after the asked layers at the
// prompt's last tokens (memdoorllm serve --edit).
func (s *Server) handleHidden(w http.ResponseWriter, r *http.Request) {
	var req hiddenRequest
	if !decodeBody(w, r, 64<<20, &req) {
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "messages is empty")
		return
	}
	if len(req.Layers) == 0 {
		writeError(w, http.StatusBadRequest, "layers is empty")
		return
	}
	if req.Last < 0 {
		writeError(w, http.StatusBadRequest, "last is negative")
		return
	}
	msgs := renderChat(chatRequest{Messages: req.Messages})
	s.onIdleModel(w, r, func(g Generator) (any, int, error) {
		hr, ok := g.(HiddenReader)
		if !ok {
			return nil, http.StatusNotImplemented, fmt.Errorf("model %s gives no hidden states", s.name)
		}
		hs, err := hr.Hidden(msgs, req.ReasoningEffort, req.Prefix, req.Layers, req.Last)
		if err != nil {
			return nil, http.StatusUnprocessableEntity, err
		}
		if n := len(hs.Layers) * len(hs.Positions) * hs.Width; n > maxHiddenValues {
			return nil, http.StatusUnprocessableEntity, fmt.Errorf("hidden states: %d values asked, at most %d in one call", n, maxHiddenValues)
		}
		return hiddenAnswer{Tokens: hs.Tokens, Width: hs.Width, Layers: hs.Layers, Positions: hs.Positions, States: hs.States}, http.StatusOK, nil
	})
}
