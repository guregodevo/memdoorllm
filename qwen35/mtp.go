package qwen35

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// DraftFile is a model's multi-token prediction layers beside it, in the
// layout of its own (memdoorllm draft).
const DraftFile = "mtp.safetensors"

// mtp is a stack's multi-token prediction layer (Qwen4's mtp.*, as
// llama.cpp's qwen4exp graph_mtp reads it): at position p the streams the
// stack left after its last layer, h_p [HC*d], normed whole, and the
// embedding of the token at p+1, normed, each projected to d
// (fc_hidden on each stream, fc_embedding added to every one), read by one
// more layer of the stack's own kind on its own keys, values and indexer,
// then mixed by its own mixer for the model's head: the token at p+2.
type mtp struct {
	eNorm, hNorm *qwen.RMSNorm
	fcE, fcH     *qwen.QuantLinear
	layer        *Block
	mixer        *GatedResidual
	// count is how many tokens a proposal drafts, each read on the last.
	count int
}

// LoadDraft loads the multi-token prediction layer in dir's DraftFile, of
// the kind of the stack's first indexed attention layer; false when dir
// has none or the stack has no streams.
func (m *Model) LoadDraft(b engine.Backend, dir string, count int) (bool, error) {
	path := filepath.Join(dir, DraftFile)
	if _, err := os.Stat(path); err != nil || m.hc == nil {
		return false, nil
	}
	d := m.Desc
	tmpl := -1
	for i, l := range d.Layers {
		if l.Indexer.Kind != "" && l.FFN.Kind != "" {
			tmpl = i
			break
		}
	}
	if tmpl < 0 {
		return false, fmt.Errorf("qwen35: %s beside a stack with no indexed attention layer", DraftFile)
	}
	st, err := safetensors.Open(path)
	if err != nil {
		return false, err
	}
	// The layer's tensors under the names of the template layer's.
	from := fmt.Sprintf("%slayers.%d.", mtpBase(d, tmpl), tmpl)
	names := map[string]string{}
	for _, n := range st.Names() {
		if rest, ok := strings.CutPrefix(n, "mtp.layers.0."); ok {
			names[n] = d.Prefix + from + rest
		}
	}
	st.Rename(names)
	st.Rename(d.Renames)
	st.Stack(d.Stacks)
	placeOn(b, m.place, len(m.Blocks)-1)
	t := &mtp{count: max(count, 1)}
	if t.layer, err = loadLayer(b, st, d.Prefix, d, d.Layers[tmpl], m.Cfg); err != nil {
		return false, fmt.Errorf("%s: %w", DraftFile, err)
	}
	if t.layer.indexed == nil || t.layer.mixHC == nil || t.layer.ffnHC == nil {
		return false, fmt.Errorf("%s: its layer has no indexer or no hyper-connections", DraftFile)
	}
	if t.eNorm, err = qwen.LoadRMSNorm(b, st, "mtp.pre_fc_norm_embedding", m.Cfg.RMSEps); err != nil {
		return false, err
	}
	if t.hNorm, err = qwen.LoadRMSNorm(b, st, "mtp.pre_fc_norm_hidden", m.Cfg.RMSEps); err != nil {
		return false, err
	}
	lin := func(n string) (*qwen.QuantLinear, error) {
		gs, bits := m.Cfg.QuantFor(n)
		return qwen.LoadQuantLinear(b, st, n, gs, bits, false)
	}
	if t.fcE, err = lin("mtp.fc_embedding"); err != nil {
		return false, err
	}
	if t.fcH, err = lin("mtp.fc_hidden"); err != nil {
		return false, err
	}
	if t.mixer, err = loadGatedResidual(b, st, "mtp.hyper_connection_mixer", d, m.Cfg, false); err != nil {
		return false, err
	}
	m.mtp = t
	return true, nil
}

// mtpBase is what the description's layer paths start with before
// "layers.N" (blocks.infer's base, "model." for an MLX conversion).
func mtpBase(d blocks.Model, i int) string {
	p := d.Layers[i].Mixer.Path
	if at := strings.Index(p, fmt.Sprintf("layers.%d.", i)); at >= 0 {
		return p[:at]
	}
	return ""
}

// Speculate makes s propose with the draft layer (LoadDraft): its caches
// end with the layer's (mtpCache), and it verifies a proposal in one
// forward of every position.
func (m *Model) Speculate(s *qwen.Session) {
	if m.mtp == nil {
		return
	}
	n := m.nCaches()
	s.NLayers = n + 1
	s.NewCache = func(i int) qwen.LayerCache {
		if i == n {
			return &mtpCache{}
		}
		return m.newCache(i)
	}
	s.Speculator, s.ForwardAll = (*mtpProposer)(m), m.forwardAllT
}

// draftCache is the draft layer's cache in caches, nil for none.
func (m *Model) draftCache(caches []qwen.LayerCache) *mtpCache {
	if m.mtp == nil || m.hc == nil || len(caches) != len(m.hc.kinds)+1 {
		return nil
	}
	c, _ := caches[len(caches)-1].(*mtpCache)
	return c
}

// run is the layer on R rows at positions at..at+R-1: h [1, R, HC*d] the
// stack's streams there, e [1, R, d] the embeddings of the tokens after
// them -> its streams [1, R, HC*d].
func (t *mtp) run(b engine.Backend, m *Model, h, e engine.Tensor, R, at int, c *mtpCache) engine.Tensor {
	HC, D := m.hc.n, m.Cfg.Hidden
	hn := t.hNorm.Forward(b, h)
	hp := b.Reshape(t.fcH.Forward(b, b.Reshape(hn, 1, R*HC, D)), 1, R, HC, D)
	ep := b.Reshape(t.fcE.Forward(b, t.eNorm.Forward(b, e)), 1, R, 1, D)
	x := b.Reshape(b.Add(hp, ep), 1, R, HC*D)
	l := t.layer
	mix, inject := l.mixHC.Forward(b, x)
	x = l.mixHC.injectInto(b, x, l.indexed.Forward(b, mix, &c.kv, &c.idx, at), inject)
	mix, inject = l.ffnHC.Forward(b, x)
	return l.ffnHC.injectInto(b, x, l.hyperFFN(b, mix), inject)
}

// follow reads the rows a forward of the stack makes known into the draft
// layer: the stack read S tokens (idsT) at offset and left the streams
// streams [1, S, HC*d], so the rows from what the layer holds to offset+S-2
// have their streams and the token after them. It keeps the streams of the
// last rows for the rows after. A row whose streams are gone (the cache cut
// back past them) is left out: the keys after it go on at their positions,
// and the proposals are verified as ever.
func (t *mtp) follow(b engine.Backend, m *Model, idsT, streams engine.Tensor, S, offset int, c *mtpCache) {
	first := max(c.kv.Len(), offset-1)
	if first == offset-1 && (c.rows == nil || c.rowsAt+c.nRows != offset) {
		first = offset // the streams at offset-1 are gone: a row left out
	}
	if R := offset + S - 1 - first; R > 0 {
		var h engine.Tensor
		if first == offset-1 {
			h = b.Slice(c.rows, 1, c.nRows-1, c.nRows)
			if S > 1 {
				h = b.Concat(h, b.Slice(streams, 1, 0, S-1), 1)
			}
		} else {
			h = b.Slice(streams, 1, first-offset, S-1)
		}
		e := b.Reshape(m.embed(b, idsT), 1, S, m.Cfg.Hidden)
		e = b.Slice(e, 1, first+1-offset, S)
		t.run(b, m, h, e, R, first, c)
	}
	// The streams kept: a verified block's every row, a prompt's last.
	keep := min(S, 8)
	c.rows, c.rowsAt, c.nRows = b.Slice(streams, 1, S-keep, S), offset+S-keep, keep
	c.end = offset + S
}

// mtpProposer is a Model as a qwen.Speculator.
type mtpProposer Model

// Propose drafts the tokens after tok, which the session sampled after the
// last position its caches hold, greedily, each read by the draft layer on
// the one before.
func (p *mtpProposer) Propose(b engine.Backend, tok int32, caches []qwen.LayerCache) []int32 {
	m := (*Model)(p)
	c := m.draftCache(caches)
	if c == nil || c.rows == nil || c.rowsAt+c.nRows != c.end || c.kv.Len() != c.end-1 {
		return nil
	}
	t := m.mtp
	at := c.end - 1
	h := b.Slice(c.rows, 1, c.nRows-1, c.nRows)
	out := make([]int32, 0, t.count)
	prev := tok
	for range t.count {
		e := b.Reshape(m.embed(b, b.FromInt32([]int32{prev}, 1)), 1, 1, m.Cfg.Hidden)
		h = t.run(b, m, h, e, 1, at, c)
		mixed, _ := t.mixer.Forward(b, h)
		next := b.Ints(b.Argmax(m.head(b, mixed), 2))
		if len(next) != 1 {
			return out
		}
		prev = next[0]
		out = append(out, prev)
		at++
	}
	// The rows past end-1 were read on the layer's own streams: the
	// verifying forward reads them again on the stack's (follow).
	if c.kv.Len() > c.end {
		c.kv.Truncate(b, c.end)
		c.idx.Truncate(b, c.end)
	}
	return out
}

// mtpCache is a conversation's draft layer: its keys and values and its
// indexer's, at the stack's positions (row p holds what the streams at p
// and the token at p+1 gave), and the stack's streams at its last
// positions, rows rowsAt.. of them; end is the positions the stack read.
type mtpCache struct {
	kv, idx       qwen.KVCache
	rows          engine.Tensor
	rowsAt, nRows int
	end           int
	marks         map[int]mtpMark
}

type mtpMark struct {
	rows          engine.Tensor
	rowsAt, nRows int
}

// Len is the positions the stack read, which its rows follow.
func (c *mtpCache) Len() int { return c.end }

// CanTruncate: always. Cut back past the streams it kept, it reads again
// from where the stack's next forward starts, a row left out.
func (c *mtpCache) CanTruncate(int) bool { return true }

func (c *mtpCache) Truncate(b engine.Backend, n int) {
	if n >= c.end {
		return
	}
	for at := range c.marks {
		if at > n {
			delete(c.marks, at)
		}
	}
	if mk, ok := c.marks[n]; ok {
		c.rows, c.rowsAt, c.nRows = mk.rows, mk.rowsAt, mk.nRows
	} else if c.rows != nil && n-1 >= c.rowsAt {
		keep := n - c.rowsAt
		c.rows, c.nRows = b.Slice(c.rows, 1, 0, keep), keep
	} else {
		c.rows, c.rowsAt, c.nRows = nil, 0, 0
	}
	c.end = n
	k := max(n-1, 0)
	if c.kv.Len() > k {
		c.kv.Truncate(b, k)
		c.idx.Truncate(b, k)
	}
}

// Mark keeps the streams at the current length (its keys can be cut back
// anywhere).
func (c *mtpCache) Mark() {
	if c.marks == nil {
		c.marks = map[int]mtpMark{}
	}
	c.marks[c.end] = mtpMark{rows: c.rows, rowsAt: c.rowsAt, nRows: c.nRows}
}

func (c *mtpCache) Forget(n int) { delete(c.marks, n) }

func (c *mtpCache) Tensors() []engine.Tensor {
	ts := append(c.kv.Tensors(), c.idx.Tensors()...)
	if c.rows != nil {
		ts = append(ts, c.rows)
	}
	for _, mk := range c.marks {
		if mk.rows != nil {
			ts = append(ts, mk.rows)
		}
	}
	return ts
}
