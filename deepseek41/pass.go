package deepseek41

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/safetensors"
	"math"
	"sort"

	"github.com/guregodevo/memdoorllm/gguf"
)

// Source is where a model's tensors are read from: a gguf.Set.
type Source interface {
	Metadata() map[string]any
	TensorNames() []string
	Info(name string) (typeName string, t gguf.TensorType, shape []int, err error)
	F32(name string) ([]float32, []int, error)
	// Rows decodes rows of a tensor of two dimensions and reads nothing
	// else of it: the lookup's table, which stays on disk.
	Rows(name string, rows []int) ([]float32, int, error)
}

// table is the lookup's one table: read by row, never decoded whole.
const table = "per_layer_token_embd.weight"

// Host is the model with its weights decoded on the host, and its pass in
// plain Go, one token at a time: what the model computes, written to be read
// and to be held to llama.cpp's logits, and what the pass on a device is
// held to in turn. It is no way to serve: a real build does not fit decoded.
//
// So far it runs the layers whose attention reads the window alone, and the
// lookup; Open refuses a model with compressed rows.
type Host struct {
	Config
	w   map[string][]float32
	src Source // the lookup's rows are read from it, token by token
	// HalfKeys: a conversation keeps each key as a half float, as the
	// stack's caches do (and llama.cpp's by default): the key the token's
	// own query reads too. False: f32, the reference's.
	HalfKeys bool
}

// OpenHost decodes a model's weights.
func OpenHost(src Source) (*Host, error) {
	c, err := ReadConfig(src.Metadata())
	if err != nil {
		return nil, err
	}
	shapes := map[string][]int{}
	for _, name := range src.TensorNames() {
		_, _, shape, err := src.Info(name)
		if err != nil {
			return nil, err
		}
		shapes[name] = shape
	}
	if missing, wrong, unclaimed := c.Check(shapes); len(missing)+len(wrong)+len(unclaimed) > 0 {
		return nil, fmt.Errorf("deepseek41: the file's tensors are not the model's: missing %v, of another shape %v, unknown %v", missing, wrong, unclaimed)
	}
	for i, ratio := range c.Ratio[:c.Layers] {
		if ratio != 0 {
			return nil, fmt.Errorf("deepseek41: layer %d reads compressed rows (ratio %d): that part of the pass is not written", i, ratio)
		}
	}
	m := &Host{Config: c, w: map[string][]float32{}, src: src}
	for name := range c.Tensors() {
		if name == table {
			continue
		}
		if m.w[name], _, err = src.F32(name); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Conversation is what the pass keeps between a conversation's tokens.
type Conversation struct {
	m   *Host
	pos int
	// window is each layer's last keys, the newest last, Window at most.
	window [][][]float32
	// toks are the tokens read, which the lookup hashes the last of.
	toks []int
}

// New starts a conversation.
func (m *Host) New() *Conversation {
	return &Conversation{m: m, window: make([][][]float32, m.Layers)}
}

// Next runs one token and returns the logits after it.
func (cv *Conversation) Next(token int) ([]float32, error) {
	m := cv.m
	if token < 0 || token >= m.Vocab {
		return nil, fmt.Errorf("deepseek41: token %d of a vocabulary of %d", token, m.Vocab)
	}
	D, S := m.Hidden, m.Streams
	// The embedding, copied into each stream.
	streams := make([][]float32, S)
	for s := range streams {
		streams[s] = append([]float32(nil), m.w["token_embd.weight"][token*D:(token+1)*D]...)
	}
	// A block reads the streams through the weights the block before
	// computed: the mix lags one block.
	var pre []float32
	cv.toks = append(cv.toks, token)
	for l := 0; l < m.Layers; l++ {
		b := fmt.Sprintf("blk.%d.", l)
		if e := m.lookupAt(l); e >= 0 {
			if err := m.lookup(cv, e, b, streams); err != nil {
				return nil, err
			}
		}

		attn := m.mix(streams, b+"hc_attn")
		x := streams[0] // the first block has no mix before it
		if pre != nil {
			x = weigh(streams, pre)
		}
		x = m.attention(cv, l, m.rms(x, m.w[b+"attn_norm.weight"]))
		streams = attn.write(streams, x)

		ffn := m.mix(streams, b+"hc_ffn")
		x = m.rms(weigh(streams, attn.pre), m.w[b+"ffn_norm.weight"])
		x = add(m.experts(l, x), m.shared(l, x))
		streams = ffn.write(streams, x)
		pre = ffn.pre
	}
	x := m.rms(weigh(streams, pre), m.w["output_norm.weight"])
	cv.pos++
	return matvec(m.w["output.weight"], x, m.Vocab), nil
}

// lookupAt is which of the model's lookups layer l adds, -1 for none.
func (m *Host) lookupAt(l int) int {
	for e, at := range m.LookupLayers {
		if at == l {
			return e
		}
	}
	return -1
}

// LookupRows are the table's rows lookup e reads for a conversation's last
// token: LookupHeads of them. toks are the conversation's tokens, the last
// the one read now.
//
// The token and the NGram-1 before it are folded to ids (TokenMap). From
// the first that has none, a token before the conversation's start or one
// the map folds to -1, every older one reads as Pad's id. The hash rolls
// over them: the id times its multiplier, XOR the next's, and after the
// 2nd, 3rd, ... token each of PerNGram heads takes it modulo its size,
// plus its offset in the table.
func (c Config) LookupRows(e int, toks []int) []int {
	n, per := c.NGram, c.PerNGram
	heads := c.LookupHeads()
	mult := c.Multiplier[e*n : (e+1)*n]
	sizes, offs := c.Primes[e*heads:(e+1)*heads], c.Offsets[e*heads:(e+1)*heads]
	pad := uint64(int64(c.TokenMap[c.Pad]))
	rows := make([]int, heads)
	var rolling uint64
	blocked := false
	for s := 0; s < n; s++ {
		id := int32(-1)
		if p := len(toks) - 1 - s; p >= 0 && toks[p] >= 0 && toks[p] < len(c.TokenMap) {
			id = c.TokenMap[toks[p]]
		}
		blocked = blocked || id < 0
		v := uint64(int64(id))
		if blocked {
			v = pad
		}
		if s == 0 {
			rolling = v * mult[0]
			continue
		}
		rolling ^= v * mult[s]
		for h := 0; h < per; h++ {
			col := (s-1)*per + h
			rows[col] = int(rolling%sizes[col] + offs[col])
		}
	}
	return rows
}

// lookup adds lookup e to the streams before its layer: the rows the last
// tokens hash to, laid end to end, projected to a key for each stream and
// one value. A stream's gate is how well it matches its key, each
// RMS-normed, weighted by the layer's gate and summed over the square root
// of the width: the sigmoid of that sum's signed square root. Each stream
// adds the value times its gate.
func (m *Host) lookup(cv *Conversation, e int, b string, streams [][]float32) error {
	D, S := m.Hidden, m.Streams
	rows, width, err := m.src.Rows(table, m.LookupRows(e, cv.toks))
	if err != nil {
		return err
	}
	if width != m.LookupDim {
		return fmt.Errorf("deepseek41: the lookup's rows are %d wide, the model's %d", width, m.LookupDim)
	}
	kv := matvec(m.w[b+"engram_kv.weight"], rows, D*(S+1))
	value, gate := kv[S*D:], m.w[b+"engram_gate.weight"]
	for s, x := range streams {
		xn, kn := m.rms(x, nil), m.rms(kv[s*D:(s+1)*D], nil)
		sum := float32(0)
		for i := range xn {
			sum += xn[i] * kn[i] * gate[s*D+i]
		}
		sum /= float32(math.Sqrt(float64(D)))
		root := float32(math.Sqrt(math.Max(math.Abs(float64(sum)), 1e-6)))
		if sum < 0 {
			root = -root
		}
		g := sigmoid(root)
		next := make([]float32, D)
		for i := range next {
			next[i] = x[i] + value[i]*g
		}
		streams[s] = next
	}
	return nil
}

// mixes are a block's weights on the streams: pre reads them as one, post
// and comb write the block's output back.
type mixes struct {
	pre, post []float32
	comb      []float32 // [source][destination], destination fastest
}

// mix computes a block's weights from the streams laid end to end.
func (m *Host) mix(streams [][]float32, name string) mixes {
	S := m.Streams
	var flat []float32
	for _, s := range streams {
		flat = append(flat, s...)
	}
	raw := matvec(m.w[name+"_fn.weight"], m.rms(flat, nil), (2+S)*S)
	scale, base := m.w[name+"_scale.weight"], m.w[name+"_base.weight"]
	eps := float32(m.HCEps)
	mx := mixes{pre: make([]float32, S), post: make([]float32, S), comb: make([]float32, S*S)}
	for s := 0; s < S; s++ {
		mx.pre[s] = sigmoid(raw[s]*scale[0]+base[s]) + eps
		mx.post[s] = 2 * sigmoid(raw[S+s]*scale[1]+base[S+s])
	}
	comb := mx.comb
	for i := range comb {
		comb[i] = raw[2*S+i]*scale[2] + base[2*S+i]
	}
	// Sinkhorn: a softmax over each source's destinations, then each
	// destination's sum and each source's sum brought to 1 in turn.
	for src := 0; src < S; src++ {
		softmax(comb[src*S : (src+1)*S])
	}
	for i := range comb {
		comb[i] += eps
	}
	perDst := func() {
		for dst := 0; dst < S; dst++ {
			sum := eps
			for src := 0; src < S; src++ {
				sum += comb[src*S+dst]
			}
			for src := 0; src < S; src++ {
				comb[src*S+dst] /= sum
			}
		}
	}
	perSrc := func() {
		for src := 0; src < S; src++ {
			sum := eps
			for dst := 0; dst < S; dst++ {
				sum += comb[src*S+dst]
			}
			for dst := 0; dst < S; dst++ {
				comb[src*S+dst] /= sum
			}
		}
	}
	perDst()
	for i := 1; i < m.Sinkhorn; i++ {
		perSrc()
		perDst()
	}
	return mx
}

// weigh reads the streams as one: each times its weight, added.
func weigh(streams [][]float32, w []float32) []float32 {
	out := make([]float32, len(streams[0]))
	for s, x := range streams {
		for i, v := range x {
			out[i] += v * w[s]
		}
	}
	return out
}

// write gives each stream its share of a block's output and of the streams
// as they were.
func (mx mixes) write(streams [][]float32, out []float32) [][]float32 {
	S := len(streams)
	next := make([][]float32, S)
	for dst := range next {
		n := make([]float32, len(out))
		for i, v := range out {
			n[i] = v * mx.post[dst]
		}
		for src, x := range streams {
			c := mx.comb[src*S+dst]
			for i, v := range x {
				n[i] += v * c
			}
		}
		next[dst] = n
	}
	return next
}

// attention is a layer's attention over its window, for the token at cv.pos.
func (m *Host) attention(cv *Conversation, l int, x []float32) []float32 {
	b := fmt.Sprintf("blk.%d.", l)
	H, heads := m.HeadDim, m.Heads
	base := m.RopeBase

	// Queries through a rank; one key, which is the value.
	qr := m.rms(matvec(m.w[b+"attn_q_a.weight"], x, m.QRank), m.w[b+"attn_q_a_norm.weight"])
	q := matvec(m.w[b+"attn_q_b.weight"], qr, heads*H)
	for h := 0; h < heads; h++ {
		m.rotate(q[h*H:(h+1)*H], cv.pos, base, 1)
	}
	kv := m.rms(matvec(m.w[b+"attn_kv.weight"], x, H), m.w[b+"attn_kv_a_norm.weight"])
	m.rotate(kv, cv.pos, base, 1)
	if m.HalfKeys {
		if raw, err := safetensors.EncodeFloats("F16", kv); err == nil {
			kv, _ = safetensors.DecodeFloats("F16", raw)
		}
	}
	win := append(cv.window[l], kv)
	if len(win) > m.Window {
		win = win[len(win)-m.Window:]
	}
	cv.window[l] = win

	// Each head's softmax has a learned sink: a share that reads nothing.
	scale := 1 / math.Sqrt(float64(H))
	out := make([]float32, heads*H)
	score := make([]float64, len(win))
	for h := 0; h < heads; h++ {
		qh := q[h*H : (h+1)*H]
		top := float64(m.w[b+"attn_sinks.weight"][h])
		for j, k := range win {
			score[j] = float64(dot(qh, k)) * scale
			top = math.Max(top, score[j])
		}
		sum := math.Exp(float64(m.w[b+"attn_sinks.weight"][h]) - top)
		for j := range score {
			score[j] = math.Exp(score[j] - top)
			sum += score[j]
		}
		oh := out[h*H : (h+1)*H]
		for j, k := range win {
			p := float32(score[j] / sum)
			for i, v := range k {
				oh[i] += p * v
			}
		}
		// The values are the keys, rotated by their positions: the
		// output's rotation is undone by the query's.
		m.rotate(oh, cv.pos, base, -1)
	}

	// The heads in groups, each through its own rank, then one projection.
	G, R := m.OutGroups, m.OutRank
	in := heads * H / G
	wa := m.w[b+"attn_output_a.weight"]
	low := make([]float32, 0, G*R)
	for g := 0; g < G; g++ {
		low = append(low, matvec(wa[g*R*in:(g+1)*R*in], out[g*in:(g+1)*in], R)...)
	}
	return matvec(m.w[b+"attn_output_b.weight"], low, m.Hidden)
}

// rotate turns the last Rope values of a head by a position, each value
// with the one after it (RoPE, ggml's "normal" pairing), sign -1 to turn
// back.
func (m *Host) rotate(x []float32, pos int, base float64, sign float32) {
	n := m.Rope
	x = x[len(x)-n:]
	step := float32(math.Pow(base, -2/float64(n)))
	theta := float32(pos)
	for i := 0; i < n/2; i++ {
		c, s := float32(math.Cos(float64(theta))), sign*float32(math.Sin(float64(theta)))
		a, b := x[2*i], x[2*i+1]
		x[2*i], x[2*i+1] = a*c-b*s, a*s+b*c
		theta *= step
	}
}

// experts is the routed experts' output: the router's √softplus scores, the
// ExpertsUsed highest once a bias is added, their scores without it as the
// weights.
func (m *Host) experts(l int, x []float32) []float32 {
	b := fmt.Sprintf("blk.%d.", l)
	D, F, E := m.Hidden, m.ExpertFF, m.Experts
	score := matvec(m.w[b+"ffn_gate_inp.weight"], x, E)
	for e, v := range score {
		score[e] = float32(math.Sqrt(softplus(float64(v))))
	}
	bias := m.w[b+"exp_probs_b.bias"]
	order := make([]int, E)
	for e := range order {
		order[e] = e
	}
	sort.SliceStable(order, func(i, j int) bool {
		return score[order[i]]+bias[order[i]] > score[order[j]]+bias[order[j]]
	})
	chosen := order[:m.ExpertsUsed]
	sum := float32(0)
	for _, e := range chosen {
		sum += score[e]
	}
	out := make([]float32, D)
	for _, e := range chosen {
		weight := score[e]
		if m.ExpertNorm && m.ExpertsUsed > 1 {
			weight /= sum
		}
		weight *= float32(m.ExpertScale)
		h := swiglu(
			matvec(m.w[b+"ffn_gate_exps.weight"][e*F*D:(e+1)*F*D], x, F),
			matvec(m.w[b+"ffn_up_exps.weight"][e*F*D:(e+1)*F*D], x, F),
			float32(m.ClampExpert[l]))
		for i, v := range matvec(m.w[b+"ffn_down_exps.weight"][e*D*F:(e+1)*D*F], h, D) {
			out[i] += weight * v
		}
	}
	return out
}

// shared is the expert every token runs.
func (m *Host) shared(l int, x []float32) []float32 {
	b := fmt.Sprintf("blk.%d.", l)
	h := swiglu(
		matvec(m.w[b+"ffn_gate_shexp.weight"], x, m.ExpertFF),
		matvec(m.w[b+"ffn_up_shexp.weight"], x, m.ExpertFF),
		float32(m.ClampShared[l]))
	return matvec(m.w[b+"ffn_down_shexp.weight"], h, m.Hidden)
}

// swiglu is silu(gate) · up, the gate at most the limit and up within it.
func swiglu(gate, up []float32, limit float32) []float32 {
	out := make([]float32, len(gate))
	for i, g := range gate {
		u := up[i]
		if limit > 1e-6 {
			g = min(g, limit)
			u = max(-limit, min(u, limit))
		}
		out[i] = g * sigmoid(g) * u
	}
	return out
}

// rms is x over the root of its mean square, times a weight when there is one.
func (m *Host) rms(x, weight []float32) []float32 {
	sum := 0.0
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	scale := float32(1 / math.Sqrt(sum/float64(len(x))+m.NormEps))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * scale
		if weight != nil {
			out[i] *= weight[i]
		}
	}
	return out
}

// matvec is a projection: w's rows, each len(x) long, times x.
func matvec(w, x []float32, rows int) []float32 {
	n := len(x)
	if len(w) != rows*n {
		panic(fmt.Sprintf("deepseek41: a projection of %d values for %d rows of %d", len(w), rows, n))
	}
	out := make([]float32, rows)
	for r := range out {
		out[r] = dot(w[r*n:(r+1)*n], x)
	}
	return out
}

func dot(a, b []float32) float32 {
	sum := 0.0
	for i, v := range a {
		sum += float64(v) * float64(b[i])
	}
	return float32(sum)
}

func add(a, b []float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func softplus(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

func softmax(x []float32) {
	top := x[0]
	for _, v := range x {
		top = max(top, v)
	}
	sum := 0.0
	for _, v := range x {
		sum += math.Exp(float64(v - top))
	}
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v-top)) / sum)
	}
}
