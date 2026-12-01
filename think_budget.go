package llm

import (
	"log"
	"strconv"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/qwen"
)

// thinkBudgetEnv names the most tokens a reply may spend inside the think
// block the prompt opened. Unset or 0: no limit.
const thinkBudgetEnv = "MEMDOORLLM_THINK_BUDGET"

// thinkBudgetTokens is thinkBudgetEnv's value, 0 for none.
func thinkBudgetTokens() int {
	n, err := strconv.Atoi(envvar.Getenv(thinkBudgetEnv))
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// thinkBudget is a grammar that ends a reply's thinking at a budget: once
// budget tokens were drawn inside the opened think block, the only token
// allowed is the one that closes it. Before that, and after the block has
// closed, it is the inner grammar (nil for none).
//
// A reply with no limit can spend its whole max_tokens thinking and come
// back with no answer. Qwen3.5-4B at temperature 1.0, top_k 20, an agent's
// first step (2026-12-01, an M-series Mac): one reply of 7 ran to 16,384
// tokens of thinking; with a budget of 4,096, 5 of 12 replies reached it and
// each went on to its tool call in under 500 tokens more.
type thinkBudget struct {
	inner   qwen.Grammar
	closeID int32
	budget  int
	count   int
	closed  bool
}

func (g *thinkBudget) over() bool { return !g.closed && g.count >= g.budget }

func (g *thinkBudget) Active() bool {
	return g.over() || (g.inner != nil && g.inner.Active())
}

func (g *thinkBudget) Allows(id int32) bool {
	if g.over() {
		return id == g.closeID
	}
	return g.inner == nil || g.inner.Allows(id)
}

func (g *thinkBudget) Advance(id int32) {
	if !g.closed {
		if id == g.closeID {
			g.closed = true
			if g.count >= g.budget {
				log.Printf("think budget: the block closed at %d tokens (%s)", g.count, thinkBudgetEnv)
			}
		} else {
			g.count++
		}
	}
	if g.inner != nil {
		g.inner.Advance(id)
	}
}

func (g *thinkBudget) InString() bool {
	return !g.over() && g.inner != nil && g.inner.InString()
}

// withThinkBudget wraps p's grammar with the budget when thinkBudgetEnv is
// set and opts' prompt opens the think block. The closing tag must be one
// token of the model's vocabulary, as it is for Qwen3.5.
func (e *Engine) withThinkBudget(p *qwen.SampleParams, opts Options) {
	n := thinkBudgetTokens()
	if n == 0 || !e.opensThinking(opts) {
		return
	}
	ids := e.tok.Encode("</think>")
	if len(ids) != 1 {
		return
	}
	p.Grammar = &thinkBudget{inner: p.Grammar, closeID: ids[0], budget: n}
}
