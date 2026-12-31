package jinja

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
	"unicode"
)

// Exception is raise_exception's: the template refuses the messages.
type Exception struct{ Msg string }

func (e *Exception) Error() string { return "the chat template refuses: " + e.Msg }

type frame struct {
	vars   map[string]Value
	parent *frame
}

func (f *frame) lookup(n string) (Value, bool) {
	for ; f != nil; f = f.parent {
		if v, ok := f.vars[n]; ok {
			return v, true
		}
	}
	return nil, false
}

type renderer struct {
	root *frame
	out  *strings.Builder
}

var errBreak = errors.New("break")
var errContinue = errors.New("continue")

// Render renders the template with vars (messages, tools,
// add_generation_prompt, bos_token, ...).
func (t *Template) Render(vars map[string]Value) (string, error) {
	root := &frame{vars: map[string]Value{}}
	for k, v := range globals() {
		root.vars[k] = v
	}
	for k, v := range vars {
		root.vars[k] = v
	}
	var b strings.Builder
	r := &renderer{root: root, out: &b}
	if err := r.nodes(t.body, &frame{vars: map[string]Value{}, parent: root}); err != nil {
		return "", err
	}
	return b.String(), nil
}

func (r *renderer) nodes(ns []node, f *frame) error {
	for _, n := range ns {
		if err := r.node(n, f); err != nil {
			return err
		}
	}
	return nil
}

func (r *renderer) node(n node, f *frame) error {
	switch x := n.(type) {
	case textNode:
		r.out.WriteString(x.s)
	case outNode:
		v, err := r.eval(x.e, f)
		if err != nil {
			return err
		}
		r.out.WriteString(str(v))
	case *ifNode:
		for i, c := range x.conds {
			v, err := r.eval(c, f)
			if err != nil {
				return err
			}
			if truthy(v) {
				return r.nodes(x.bodies[i], f)
			}
		}
		return r.nodes(x.els, f)
	case *forNode:
		return r.forLoop(x, f)
	case *setNode:
		var v Value
		if x.body != nil {
			saved := r.out
			var b strings.Builder
			r.out = &b
			err := r.nodes(x.body, f)
			r.out = saved
			if err != nil {
				return err
			}
			v = b.String()
		} else {
			var err error
			if v, err = r.eval(x.value, f); err != nil {
				return err
			}
		}
		if x.attr {
			o, _ := f.lookup(x.target[0])
			ns, ok := o.(*Namespace)
			if !ok {
				return fmt.Errorf("set %s.%s: %s is not a namespace", x.target[0], x.target[1], x.target[0])
			}
			ns.Set(x.target[1], v)
			return nil
		}
		if len(x.target) == 1 {
			f.vars[x.target[0]] = v
			return nil
		}
		vs, err := items(v)
		if err != nil || len(vs) != len(x.target) {
			return fmt.Errorf("set: %d names for %s", len(x.target), repr(v))
		}
		for i, t := range x.target {
			f.vars[t] = vs[i]
		}
	case *macroNode:
		f.vars[x.name] = &macro{n: x, r: r, in: f}
	case breakNode:
		return errBreak
	case continueNode:
		return errContinue
	default:
		return fmt.Errorf("a node of type %T", n)
	}
	return nil
}

func (r *renderer) forLoop(x *forNode, f *frame) error {
	v, err := r.eval(x.iter, f)
	if err != nil {
		return err
	}
	all, err := items(v)
	if err != nil {
		return err
	}
	bind := func(fr *frame, item Value) error {
		if len(x.vars) == 1 {
			fr.vars[x.vars[0]] = item
			return nil
		}
		parts, err := items(item)
		if err != nil || len(parts) != len(x.vars) {
			return fmt.Errorf("for %s: cannot unpack %s", strings.Join(x.vars, ", "), repr(item))
		}
		for i, n := range x.vars {
			fr.vars[n] = parts[i]
		}
		return nil
	}
	list := all
	if x.cond != nil {
		list = nil
		for _, it := range all {
			fr := &frame{vars: map[string]Value{}, parent: f}
			if err := bind(fr, it); err != nil {
				return err
			}
			c, err := r.eval(x.cond, fr)
			if err != nil {
				return err
			}
			if truthy(c) {
				list = append(list, it)
			}
		}
	}
	if len(list) == 0 {
		return r.nodes(x.els, f)
	}
	for i, it := range list {
		fr := &frame{vars: map[string]Value{}, parent: f}
		if err := bind(fr, it); err != nil {
			return err
		}
		loop := NewDict()
		loop.Set("index0", i)
		loop.Set("index", i+1)
		loop.Set("revindex0", len(list)-1-i)
		loop.Set("revindex", len(list)-i)
		loop.Set("first", i == 0)
		loop.Set("last", i == len(list)-1)
		loop.Set("length", len(list))
		loop.Set("depth", 1)
		loop.Set("depth0", 0)
		if i > 0 {
			loop.Set("previtem", list[i-1])
		} else {
			loop.Set("previtem", Undefined{"loop.previtem"})
		}
		if i+1 < len(list) {
			loop.Set("nextitem", list[i+1])
		} else {
			loop.Set("nextitem", Undefined{"loop.nextitem"})
		}
		fr.vars["loop"] = loop
		err := r.nodes(x.body, fr)
		if err == errBreak {
			break
		}
		if err != nil && err != errContinue {
			return err
		}
	}
	return nil
}

func (r *renderer) eval(e expr, f *frame) (Value, error) {
	switch x := e.(type) {
	case lit:
		return x.v, nil
	case name:
		if v, ok := f.lookup(x.n); ok {
			return v, nil
		}
		return Undefined{x.n}, nil
	case attr:
		o, err := r.eval(x.x, f)
		if err != nil {
			return nil, err
		}
		return getAttr(o, x.n)
	case index:
		o, err := r.eval(x.x, f)
		if err != nil {
			return nil, err
		}
		i, err := r.eval(x.i, f)
		if err != nil {
			return nil, err
		}
		return getItem(o, i)
	case slice:
		return r.slice(x, f)
	case call:
		return r.call(x, f)
	case filter:
		return r.filter(x, f)
	case test:
		return r.test(x, f)
	case unary:
		v, err := r.eval(x.x, f)
		if err != nil {
			return nil, err
		}
		switch x.op {
		case "not":
			return !truthy(v), nil
		case "-":
			switch n := v.(type) {
			case int:
				return -n, nil
			case float64:
				return -n, nil
			}
			return nil, fmt.Errorf("-%s", typeName(v))
		}
		return v, nil
	case binary:
		return r.binary(x, f)
	case cond:
		c, err := r.eval(x.c, f)
		if err != nil {
			return nil, err
		}
		if truthy(c) {
			return r.eval(x.a, f)
		}
		return r.eval(x.b, f)
	case listLit:
		out := make([]Value, len(x.items))
		for i, it := range x.items {
			v, err := r.eval(it, f)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	case dictLit:
		d := NewDict()
		for i := range x.keys {
			k, err := r.eval(x.keys[i], f)
			if err != nil {
				return nil, err
			}
			v, err := r.eval(x.vals[i], f)
			if err != nil {
				return nil, err
			}
			d.SetKey(k, v)
		}
		return d, nil
	}
	return nil, fmt.Errorf("an expression of type %T", e)
}

var dictMethods = map[string]bool{"items": true, "keys": true, "values": true, "get": true}
var strMethods = map[string]bool{"startswith": true, "endswith": true, "strip": true, "lstrip": true, "rstrip": true,
	"split": true, "rsplit": true, "upper": true, "lower": true, "title": true, "capitalize": true, "replace": true,
	"find": true, "rfind": true, "count": true, "join": true, "splitlines": true, "isdigit": true, "isspace": true,
	"isalpha": true, "isalnum": true, "format": true}

// getAttr is Jinja's getattr: an attribute (a method) first, then an item.
func getAttr(o Value, n string) (Value, error) {
	switch x := o.(type) {
	case Undefined:
		return nil, fmt.Errorf("%s is undefined: no attribute %s", x.Name, n)
	case *Dict:
		if dictMethods[n] {
			return method{o, n}, nil
		}
		if v, ok := x.Get(n); ok {
			return v, nil
		}
		return Undefined{n}, nil
	case *Namespace:
		if v, ok := x.Get(n); ok {
			return v, nil
		}
		return Undefined{n}, nil
	case string:
		if strMethods[n] {
			return method{o, n}, nil
		}
	}
	return Undefined{n}, nil
}

// getItem is Jinja's getitem: an item first, then an attribute.
func getItem(o Value, i Value) (Value, error) {
	switch x := o.(type) {
	case Undefined:
		return nil, fmt.Errorf("%s is undefined: no item %s", x.Name, repr(i))
	case *Dict:
		if k, ok := i.(string); ok {
			if v, ok := x.Get(k); ok {
				return v, nil
			}
			return getAttr(o, k)
		}
		if _, ok := x.orig[str(i)]; ok {
			return x.m[str(i)], nil
		}
		return Undefined{repr(i)}, nil
	case *Namespace:
		if k, ok := i.(string); ok {
			return getAttr(o, k)
		}
	case []Value:
		n, ok := i.(int)
		if !ok {
			return Undefined{repr(i)}, nil
		}
		if n < 0 {
			n += len(x)
		}
		if n < 0 || n >= len(x) {
			return Undefined{fmt.Sprintf("[%d]", n)}, nil
		}
		return x[n], nil
	case string:
		n, ok := i.(int)
		if !ok {
			if k, ok := i.(string); ok {
				return getAttr(o, k)
			}
			return Undefined{repr(i)}, nil
		}
		rs := []rune(x)
		if n < 0 {
			n += len(rs)
		}
		if n < 0 || n >= len(rs) {
			return Undefined{fmt.Sprintf("[%d]", n)}, nil
		}
		return string(rs[n]), nil
	}
	return Undefined{repr(i)}, nil
}

func (r *renderer) slice(x slice, f *frame) (Value, error) {
	o, err := r.eval(x.x, f)
	if err != nil {
		return nil, err
	}
	var seq []Value
	str, isStr := o.(string)
	if isStr {
		for _, c := range str {
			seq = append(seq, string(c))
		}
	} else if l, ok := o.([]Value); ok {
		seq = l
	} else {
		return nil, fmt.Errorf("a slice of a %s", typeName(o))
	}
	bound := func(e expr) (int, bool, error) {
		if e == nil {
			return 0, false, nil
		}
		v, err := r.eval(e, f)
		if err != nil {
			return 0, false, err
		}
		if v == nil {
			return 0, false, nil
		}
		n, ok := v.(int)
		if !ok {
			return 0, false, fmt.Errorf("a slice bound %s", repr(v))
		}
		return n, true, nil
	}
	step, hasStep, err := bound(x.step)
	if err != nil {
		return nil, err
	}
	if !hasStep {
		step = 1
	}
	if step == 0 {
		return nil, fmt.Errorf("a slice step of zero")
	}
	lo, hasLo, err := bound(x.lo)
	if err != nil {
		return nil, err
	}
	hi, hasHi, err := bound(x.hi)
	if err != nil {
		return nil, err
	}
	n := len(seq)
	clamp := func(i int, lowest, highest int) int {
		if i < 0 {
			i += n
		}
		return max(lowest, min(i, highest))
	}
	var out []Value
	if step > 0 {
		if !hasLo {
			lo = 0
		} else {
			lo = clamp(lo, 0, n)
		}
		if !hasHi {
			hi = n
		} else {
			hi = clamp(hi, 0, n)
		}
		for i := lo; i < hi; i += step {
			out = append(out, seq[i])
		}
	} else {
		if !hasLo {
			lo = n - 1
		} else {
			lo = clamp(lo, -1, n-1)
		}
		if !hasHi {
			hi = -1
		} else {
			hi = clamp(hi, -1, n-1)
		}
		for i := lo; i > hi; i += step {
			out = append(out, seq[i])
		}
	}
	if isStr {
		var b strings.Builder
		for _, c := range out {
			b.WriteString(c.(string))
		}
		return b.String(), nil
	}
	if out == nil {
		out = []Value{}
	}
	return out, nil
}

func (r *renderer) args(es []expr, kws []kwArg, f *frame) ([]Value, map[string]Value, error) {
	args := make([]Value, len(es))
	for i, e := range es {
		v, err := r.eval(e, f)
		if err != nil {
			return nil, nil, err
		}
		args[i] = v
	}
	kw := map[string]Value{}
	for _, k := range kws {
		v, err := r.eval(k.e, f)
		if err != nil {
			return nil, nil, err
		}
		if k.n != "" {
			kw[k.n] = v
			continue
		}
		d, ok := v.(*Dict)
		if !ok {
			return nil, nil, fmt.Errorf("** of a %s, not a mapping", typeName(v))
		}
		for _, n := range d.keys {
			kw[n] = d.m[n]
		}
	}
	return args, kw, nil
}

func (r *renderer) call(x call, f *frame) (Value, error) {
	fn, err := r.eval(x.f, f)
	if err != nil {
		return nil, err
	}
	args, kw, err := r.args(x.args, x.kw, f)
	if err != nil {
		return nil, err
	}
	switch c := fn.(type) {
	case Func:
		return c(args, kw)
	case *macro:
		return c.call(args, kw)
	case method:
		return callMethod(c, args, kw)
	case Undefined:
		return nil, fmt.Errorf("%s is undefined: it cannot be called", c.Name)
	}
	return nil, fmt.Errorf("a %s cannot be called", typeName(fn))
}

func (m *macro) call(args []Value, kw map[string]Value) (Value, error) {
	fr := &frame{vars: map[string]Value{}, parent: m.in}
	if len(args) > len(m.n.params) {
		return nil, fmt.Errorf("macro %s: %d arguments for %d parameters", m.n.name, len(args), len(m.n.params))
	}
	for i, p := range m.n.params {
		switch v, ok := kw[p]; {
		case i < len(args):
			fr.vars[p] = args[i]
		case ok:
			fr.vars[p] = v
		case m.n.defaults[p] != nil:
			d, err := m.r.eval(m.n.defaults[p], fr)
			if err != nil {
				return nil, err
			}
			fr.vars[p] = d
		default:
			fr.vars[p] = Undefined{p}
		}
	}
	saved := m.r.out
	var b strings.Builder
	m.r.out = &b
	err := m.r.nodes(m.n.body, fr)
	m.r.out = saved
	return b.String(), err
}

func callMethod(m method, args []Value, kw map[string]Value) (Value, error) {
	arg := func(i int) (string, bool) {
		if i >= len(args) || args[i] == nil {
			return "", false
		}
		s, ok := args[i].(string)
		return s, ok
	}
	switch o := m.recv.(type) {
	case *Dict:
		switch m.name {
		case "items":
			out := make([]Value, len(o.keys))
			for i, k := range o.keys {
				out[i] = []Value{o.Key(k), o.m[k]}
			}
			return out, nil
		case "keys":
			out := make([]Value, len(o.keys))
			for i, k := range o.keys {
				out[i] = o.Key(k)
			}
			return out, nil
		case "values":
			out := make([]Value, len(o.keys))
			for i, k := range o.keys {
				out[i] = o.m[k]
			}
			return out, nil
		case "get":
			k, _ := arg(0)
			if v, ok := o.Get(k); ok {
				return v, nil
			}
			if len(args) > 1 {
				return args[1], nil
			}
			return nil, nil
		}
	case string:
		switch m.name {
		case "startswith", "endswith":
			var pre []string
			if s, ok := arg(0); ok {
				pre = []string{s}
			} else if l, ok := args[0].([]Value); ok {
				for _, e := range l {
					pre = append(pre, str(e))
				}
			}
			for _, p := range pre {
				if m.name == "startswith" && strings.HasPrefix(o, p) || m.name == "endswith" && strings.HasSuffix(o, p) {
					return true, nil
				}
			}
			return false, nil
		case "strip", "lstrip", "rstrip":
			chars, ok := arg(0)
			trim := func(s string) string {
				if ok {
					switch m.name {
					case "strip":
						return strings.Trim(s, chars)
					case "lstrip":
						return strings.TrimLeft(s, chars)
					}
					return strings.TrimRight(s, chars)
				}
				switch m.name {
				case "strip":
					return strings.TrimFunc(s, unicode.IsSpace)
				case "lstrip":
					return strings.TrimLeftFunc(s, unicode.IsSpace)
				}
				return strings.TrimRightFunc(s, unicode.IsSpace)
			}
			return trim(o), nil
		case "split", "rsplit":
			sep, ok := arg(0)
			limit := -1
			if len(args) > 1 {
				if n, isInt := args[1].(int); isInt {
					limit = n
				}
			}
			var parts []string
			switch {
			case !ok:
				parts = strings.Fields(o)
				if limit >= 0 && len(parts) > limit+1 { // rare: whitespace split with a limit
					parts = append(parts[:limit], strings.Join(parts[limit:], " "))
				}
			case m.name == "rsplit" && limit >= 0:
				all := strings.Split(o, sep)
				if len(all) > limit+1 {
					head := strings.Join(all[:len(all)-limit], sep)
					parts = append([]string{head}, all[len(all)-limit:]...)
				} else {
					parts = all
				}
			default:
				if sep == "" {
					return nil, fmt.Errorf("split with an empty separator")
				}
				parts = strings.SplitN(o, sep, limit+map[bool]int{true: 1, false: 0}[limit >= 0])
				if limit < 0 {
					parts = strings.Split(o, sep)
				}
			}
			out := make([]Value, len(parts))
			for i, p := range parts {
				out[i] = p
			}
			return out, nil
		case "upper":
			return strings.ToUpper(o), nil
		case "lower":
			return strings.ToLower(o), nil
		case "title":
			return title(o), nil
		case "capitalize":
			return capitalize(o), nil
		case "replace":
			a, _ := arg(0)
			b, _ := arg(1)
			n := -1
			if len(args) > 2 {
				if c, ok := args[2].(int); ok {
					n = c
				}
			}
			return strings.Replace(o, a, b, n), nil
		case "find":
			s, _ := arg(0)
			return runeIndex(o, strings.Index(o, s)), nil
		case "rfind":
			s, _ := arg(0)
			return runeIndex(o, strings.LastIndex(o, s)), nil
		case "count":
			s, _ := arg(0)
			return strings.Count(o, s), nil
		case "join":
			if len(args) == 0 {
				return nil, fmt.Errorf("join with no argument")
			}
			l, err := items(args[0])
			if err != nil {
				return nil, err
			}
			parts := make([]string, len(l))
			for i, e := range l {
				parts[i] = str(e)
			}
			return strings.Join(parts, o), nil
		case "splitlines":
			lines := strings.Split(strings.ReplaceAll(o, "\r\n", "\n"), "\n")
			if len(lines) > 0 && lines[len(lines)-1] == "" {
				lines = lines[:len(lines)-1]
			}
			out := make([]Value, len(lines))
			for i, l := range lines {
				out[i] = l
			}
			return out, nil
		case "isdigit", "isspace", "isalpha", "isalnum":
			if o == "" {
				return false, nil
			}
			for _, c := range o {
				ok := map[string]bool{"isdigit": unicode.IsDigit(c), "isspace": unicode.IsSpace(c), "isalpha": unicode.IsLetter(c), "isalnum": unicode.IsLetter(c) || unicode.IsDigit(c)}[m.name]
				if !ok {
					return false, nil
				}
			}
			return true, nil
		}
	}
	return nil, fmt.Errorf("the method %s of a %s is not one this renderer knows", m.name, typeName(m.recv))
}

func runeIndex(s string, b int) int {
	if b < 0 {
		return -1
	}
	return len([]rune(s[:b]))
}

func title(s string) string {
	rs := []rune(s)
	prev := false
	for i, c := range rs {
		if unicode.IsLetter(c) {
			if prev {
				rs[i] = unicode.ToLower(c)
			} else {
				rs[i] = unicode.ToUpper(c)
			}
			prev = true
		} else {
			prev = false
		}
	}
	return string(rs)
}

func capitalize(s string) string {
	rs := []rune(strings.ToLower(s))
	if len(rs) > 0 {
		rs[0] = unicode.ToUpper(rs[0])
	}
	return string(rs)
}

func (r *renderer) binary(x binary, f *frame) (Value, error) {
	l, err := r.eval(x.l, f)
	if err != nil {
		return nil, err
	}
	switch x.op { // short circuits: Python's and/or give an operand
	case "and":
		if !truthy(l) {
			return l, nil
		}
		return r.eval(x.r, f)
	case "or":
		if truthy(l) {
			return l, nil
		}
		return r.eval(x.r, f)
	}
	rv, err := r.eval(x.r, f)
	if err != nil {
		return nil, err
	}
	switch x.op {
	case "==":
		return equal(l, rv), nil
	case "!=":
		return !equal(l, rv), nil
	case "in", "not in":
		in, err := contains(rv, l)
		if err != nil {
			return nil, err
		}
		return in == (x.op == "in"), nil
	case "~":
		return str(l) + str(rv), nil
	case "<", ">", "<=", ">=":
		c, err := compare(l, rv)
		if err != nil {
			return nil, err
		}
		return map[string]bool{"<": c < 0, ">": c > 0, "<=": c <= 0, ">=": c >= 0}[x.op], nil
	case "+":
		switch a := l.(type) {
		case string:
			if b, ok := rv.(string); ok {
				return a + b, nil
			}
		case []Value:
			if b, ok := rv.([]Value); ok {
				return append(append([]Value{}, a...), b...), nil
			}
		}
	}
	return arith(x.op, l, rv)
}

func arith(op string, l, r Value) (Value, error) {
	a, aok := num(l)
	b, bok := num(r)
	if lb, ok := l.(bool); ok {
		a, aok = map[bool]float64{true: 1}[lb], true
	}
	if rb, ok := r.(bool); ok {
		b, bok = map[bool]float64{true: 1}[rb], true
	}
	if !aok || !bok {
		if op == "*" {
			if s, ok := l.(string); ok {
				if n, ok := r.(int); ok {
					return strings.Repeat(s, max(n, 0)), nil
				}
			}
		}
		return nil, fmt.Errorf("%s %s %s: unsupported operand types", typeName(l), op, typeName(r))
	}
	_, lf := l.(float64)
	_, rf := r.(float64)
	ints := !lf && !rf
	var v float64
	switch op {
	case "+":
		v = a + b
	case "-":
		v = a - b
	case "*":
		v = a * b
	case "/":
		if b == 0 {
			return nil, fmt.Errorf("division by zero")
		}
		return a / b, nil
	case "//":
		if b == 0 {
			return nil, fmt.Errorf("division by zero")
		}
		v = math.Floor(a / b)
	case "%":
		if b == 0 {
			return nil, fmt.Errorf("modulo by zero")
		}
		v = a - b*math.Floor(a/b)
	case "**":
		v = math.Pow(a, b)
		if ints && b < 0 {
			return v, nil
		}
	default:
		return nil, fmt.Errorf("the operator %s", op)
	}
	if ints {
		return int(v), nil
	}
	return v, nil
}

func compare(a, b Value) (int, error) {
	if x, ok := num(a); ok {
		if y, ok := num(b); ok {
			switch {
			case x < y:
				return -1, nil
			case x > y:
				return 1, nil
			}
			return 0, nil
		}
	}
	if x, ok := a.(string); ok {
		if y, ok := b.(string); ok {
			return strings.Compare(x, y), nil
		}
	}
	return 0, fmt.Errorf("%s and %s cannot be ordered", typeName(a), typeName(b))
}

func contains(container, item Value) (bool, error) {
	switch c := container.(type) {
	case string:
		s, ok := item.(string)
		if !ok {
			return false, fmt.Errorf("'in <string>' requires a string, not a %s", typeName(item))
		}
		return strings.Contains(c, s), nil
	case []Value:
		for _, e := range c {
			if equal(e, item) {
				return true, nil
			}
		}
		return false, nil
	case *Dict:
		s, ok := item.(string)
		if !ok {
			return false, nil
		}
		_, in := c.Get(s)
		return in, nil
	case *Namespace:
		return contains(c.Dict, item)
	case Undefined:
		// Python's Undefined iterates as empty and has no __contains__:
		// nothing is in it (SmolLM3's template asks "/think" in a
		// system_message no system turn set, Granite 3.3's 'citations' in
		// controls).
		return false, nil
	}
	return false, fmt.Errorf("'in' a %s", typeName(container))
}

func globals() map[string]Value {
	return map[string]Value{
		"raise_exception": Func(func(args []Value, _ map[string]Value) (Value, error) {
			msg := ""
			if len(args) > 0 {
				msg = str(args[0])
			}
			return nil, &Exception{msg}
		}),
		"namespace": Func(func(args []Value, kw map[string]Value) (Value, error) {
			d := NewDict()
			for _, a := range args {
				if src, ok := a.(*Dict); ok {
					for _, k := range src.keys {
						d.SetKey(src.Key(k), src.m[k])
					}
				}
			}
			for _, k := range sortedKeys(kw) {
				d.Set(k, kw[k])
			}
			return &Namespace{d}, nil
		}),
		// dict(mapping, k=v): the mapping's keys in their order, then the
		// keywords (sorted: a call's keywords reach a function unordered).
		"dict": Func(func(args []Value, kw map[string]Value) (Value, error) {
			d := NewDict()
			for _, a := range args {
				src, ok := a.(*Dict)
				if !ok {
					return nil, fmt.Errorf("dict of a %s", typeName(a))
				}
				for _, k := range src.keys {
					d.SetKey(src.Key(k), src.m[k])
				}
			}
			for _, k := range sortedKeys(kw) {
				d.Set(k, kw[k])
			}
			return d, nil
		}),
		"range": Func(func(args []Value, _ map[string]Value) (Value, error) {
			ns := make([]int, len(args))
			for i, a := range args {
				n, ok := a.(int)
				if !ok {
					return nil, fmt.Errorf("range of a %s", typeName(a))
				}
				ns[i] = n
			}
			lo, hi, step := 0, 0, 1
			switch len(ns) {
			case 1:
				hi = ns[0]
			case 2:
				lo, hi = ns[0], ns[1]
			case 3:
				lo, hi, step = ns[0], ns[1], ns[2]
			default:
				return nil, fmt.Errorf("range of %d arguments", len(ns))
			}
			if step == 0 {
				return nil, fmt.Errorf("range with a step of zero")
			}
			out := []Value{}
			for i := lo; step > 0 && i < hi || step < 0 && i > hi; i += step {
				out = append(out, i)
			}
			return out, nil
		}),
		"strftime_now": Func(func(args []Value, _ map[string]Value) (Value, error) {
			if len(args) == 0 {
				return nil, fmt.Errorf("strftime_now with no format")
			}
			return strftime(time.Now(), str(args[0])), nil
		}),
	}
}

func sortedKeys(m map[string]Value) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	for i := 1; i < len(keys); i++ {
		for j := i; j > 0 && keys[j] < keys[j-1]; j-- {
			keys[j], keys[j-1] = keys[j-1], keys[j]
		}
	}
	return keys
}

// strftime is Python's time.strftime for the directives templates use.
func strftime(t time.Time, f string) string {
	var b strings.Builder
	for i := 0; i < len(f); i++ {
		if f[i] != '%' || i+1 >= len(f) {
			b.WriteByte(f[i])
			continue
		}
		i++
		pad := true
		if f[i] == '-' && i+1 < len(f) {
			pad = false
			i++
		}
		num := func(n, w int) {
			if pad {
				fmt.Fprintf(&b, "%0*d", w, n)
			} else {
				fmt.Fprintf(&b, "%d", n)
			}
		}
		switch f[i] {
		case 'Y':
			num(t.Year(), 4)
		case 'y':
			num(t.Year()%100, 2)
		case 'm':
			num(int(t.Month()), 2)
		case 'd':
			num(t.Day(), 2)
		case 'H':
			num(t.Hour(), 2)
		case 'M':
			num(t.Minute(), 2)
		case 'S':
			num(t.Second(), 2)
		case 'B':
			b.WriteString(t.Month().String())
		case 'b':
			b.WriteString(t.Month().String()[:3])
		case 'A':
			b.WriteString(t.Weekday().String())
		case 'a':
			b.WriteString(t.Weekday().String()[:3])
		case 'j':
			num(t.YearDay(), 3)
		case '%':
			b.WriteByte('%')
		default:
			b.WriteByte('%')
			b.WriteByte(f[i])
		}
	}
	return b.String()
}
