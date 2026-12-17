// Package kern is memdoorllm's kernel language: a kernel is a Go value (a
// spec) that a compiler lowers to CUDA C++ for NVRTC (ggml/jit.go). The
// spec's parts are the ones that change from one model to the next: the
// weight's format, where the rows come from (dense or routed), the input's
// layout, and the epilogue, an expression over the accumulators and side
// inputs. The skeleton (staging, tensor-core tiles, the grid) is the
// compiler's; its knobs are the variant the tuner picks.
//
// This file is the epilogue: an expression tree, typed f32, compiled to one
// CUDA function with each subexpression computed once.
package kern

import (
	"fmt"
	"strings"
)

// Expr is an epilogue expression: f32 per output element (row r, token or
// slot n).
type Expr interface {
	key() string // structural: equal keys compute the same value
	emit(g *gen) string
}

// Acc is the i-th weight's accumulator (a spec reading two weights in one
// pass, gate and up, has Acc(0) and Acc(1)).
func Acc(i int) Expr { return acc(i) }

// Side is a side input, f32, read at the element's (row, token): a
// residual [tokens, rows], or one value a row or a token with Row or Tok.
func Side(name string) Expr { return side{name, "rt"} }

// SideRow is a side input of one value a row (a bias, a scale a channel).
func SideRow(name string) Expr { return side{name, "r"} }

// SideTok is a side input of one value a token or slot (a routing score).
func SideTok(name string) Expr { return side{name, "t"} }

// Const is a literal.
func Const(v float32) Expr { return konst(v) }

func Add(a, b Expr) Expr { return bin{"+", a, b} }
func Sub(a, b Expr) Expr { return bin{"-", a, b} }
func Mul(a, b Expr) Expr { return bin{"*", a, b} }
func Div(a, b Expr) Expr { return bin{"/", a, b} }

// SiLU is x * sigmoid(x), as ggml's unary op computes it.
func SiLU(x Expr) Expr     { return un{"silu", x} }
func Sigmoid(x Expr) Expr  { return un{"sigmoid", x} }
func Exp(x Expr) Expr      { return un{"exp", x} }
func Neg(x Expr) Expr      { return un{"neg", x} }
func Softplus(x Expr) Expr { return un{"softplus", x} }

type (
	acc   int
	side  struct{ name, at string }
	konst float32
	bin   struct {
		op   string
		a, b Expr
	}
	un struct {
		op string
		x  Expr
	}
)

func (a acc) key() string   { return fmt.Sprintf("acc%d", int(a)) }
func (s side) key() string  { return "side:" + s.at + ":" + s.name }
func (k konst) key() string { return fmt.Sprintf("k%x", float32(k)) }
func (b bin) key() string   { return "(" + b.a.key() + b.op + b.b.key() + ")" }
func (u un) key() string    { return u.op + "(" + u.x.key() + ")" }

// gen is one compile: the statements in order, a name for each value
// computed, the side inputs met and the accumulators read.
type gen struct {
	lines []string
	names map[string]string
	sides []side
	accs  map[int]bool
}

func (g *gen) let(key, code string) string {
	if n, ok := g.names[key]; ok {
		return n
	}
	n := fmt.Sprintf("v%d", len(g.names))
	g.names[key] = n
	g.lines = append(g.lines, fmt.Sprintf("const float %s = %s;", n, code))
	return n
}

func (a acc) emit(g *gen) string {
	g.accs[int(a)] = true
	return fmt.Sprintf("acc%d", int(a))
}

func (s side) emit(g *gen) string {
	i := -1
	for j, t := range g.sides {
		if t == s {
			i = j
		}
	}
	if i < 0 {
		i = len(g.sides)
		g.sides = append(g.sides, s)
	}
	var at string
	switch s.at {
	case "rt":
		at = "(mdj_i64) r * a.nb[SIDE%[1]d][0] + (mdj_i64) n * a.nb[SIDE%[1]d][1]"
	case "r":
		at = "(mdj_i64) r * a.nb[SIDE%[1]d][0]"
	default:
		at = "(mdj_i64) n * a.nb[SIDE%[1]d][0]"
	}
	return g.let(s.key(), fmt.Sprintf("*(const float *) (a.src[SIDE%d] + "+at+")", i))
}

func (k konst) emit(g *gen) string {
	return fmt.Sprintf("%gf", float32(k))
}

func (b bin) emit(g *gen) string {
	x, y := b.a.emit(g), b.b.emit(g)
	return g.let(b.key(), x+" "+b.op+" "+y)
}

func (u un) emit(g *gen) string {
	x := u.x.emit(g)
	var code string
	switch u.op {
	case "silu":
		code = fmt.Sprintf("%[1]s / (1.0f + __expf(-%[1]s))", x)
	case "sigmoid":
		code = fmt.Sprintf("1.0f / (1.0f + __expf(-%s))", x)
	case "exp":
		code = fmt.Sprintf("__expf(%s)", x)
	case "neg":
		code = "-" + x
	case "softplus":
		code = fmt.Sprintf("(%[1]s > 20.0f ? %[1]s : log1pf(__expf(%[1]s)))", x)
	default:
		panic("kern: unknown op " + u.op)
	}
	return g.let(u.key(), code)
}

// Epilogue is a compiled expression: a device function
// mdj_epilogue(a, r, n, acc0, acc1, ...) and the side inputs it reads, in
// the order their sources must follow the weights' and the input's (the
// spec binds SIDE0, SIDE1, ... to those source slots).
type Epilogue struct {
	Source string
	Sides  []string // name of SIDE0, SIDE1, ...
	Accs   int      // accumulators the function takes
}

// CompileEpilogue lowers e for a spec reading nacc weights.
func CompileEpilogue(e Expr, nacc int) (Epilogue, error) {
	g := &gen{names: map[string]string{}, accs: map[int]bool{}}
	out := e.emit(g)
	for i := range g.accs {
		if i >= nacc {
			return Epilogue{}, fmt.Errorf("kern: the epilogue reads Acc(%d), the spec has %d weights", i, nacc)
		}
	}
	params := make([]string, nacc)
	for i := range params {
		params[i] = fmt.Sprintf("float acc%d", i)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "static __device__ __forceinline__ float mdj_epilogue(const mdj_args & a, int r, int n, %s) {\n", strings.Join(params, ", "))
	for _, l := range g.lines {
		b.WriteString("\t" + l + "\n")
	}
	fmt.Fprintf(&b, "\treturn %s;\n}\n", out)
	ep := Epilogue{Source: b.String(), Accs: nacc}
	for _, s := range g.sides {
		ep.Sides = append(ep.Sides, s.name)
	}
	return ep, nil
}

// Key is e's structure, for a compile cache's key.
func Key(e Expr) string { return e.key() }
