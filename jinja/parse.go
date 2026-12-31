// Package jinja renders a model's chat template, the Jinja subset Hugging
// Face templates use, in Go: no Python and no library. Whitespace follows
// transformers' environment (trim_blocks and lstrip_blocks on, loop
// controls), values follow Python's (truth, repr, json.dumps for tojson),
// so a prompt is the one the model was trained on.
package jinja

import (
	"fmt"
	"strconv"
	"strings"
)

// node is a parsed piece of a template.
type node interface{}

type textNode struct{ s string }
type outNode struct{ e expr }
type ifNode struct {
	conds  []expr
	bodies [][]node
	els    []node
}
type forNode struct {
	vars  []string
	iter  expr
	cond  expr
	body  []node
	els   []node
	recur bool
}
type setNode struct {
	target []string // a name, or a name and an attribute (ns.x), or names to unpack
	attr   bool
	value  expr
	body   []node // {% set x %}...{% endset %}
}
type macroNode struct {
	name     string
	params   []string
	defaults map[string]expr
	body     []node
}
type breakNode struct{}
type continueNode struct{}

// Template is a parsed chat template.
type Template struct{ body []node }

// segment is a piece of the source: text, or a tag's inside.
type segment struct {
	kind         byte // 't' text, '{' output, '%' statement
	s            string
	line         int
	trimL, trimR bool
}

// lex splits src into text and tags, applying the tags' whitespace rules.
func lex(src string) ([]segment, error) {
	var segs []segment
	line := 1
	for len(src) > 0 {
		i := indexTag(src)
		if i < 0 {
			segs = append(segs, segment{kind: 't', s: src, line: line})
			break
		}
		if i > 0 {
			segs = append(segs, segment{kind: 't', s: src[:i], line: line})
			line += strings.Count(src[:i], "\n")
			src = src[i:]
		}
		open := src[1]
		closeTag := map[byte]string{'{': "}}", '%': "%}", '#': "#}"}[open]
		j := strings.Index(src[2:], closeTag)
		if open != '#' {
			j = indexClose(src[2:], closeTag) // past the quoted strings: {{- "}}" }}
		}
		if j < 0 {
			return nil, fmt.Errorf("line %d: an unclosed %q", line, src[:2])
		}
		inner := src[2 : 2+j]
		whole := src[:2+j+2]
		seg := segment{kind: open, line: line}
		if strings.HasPrefix(inner, "-") {
			seg.trimL, inner = true, inner[1:]
		} else if strings.HasPrefix(inner, "+") {
			inner = inner[1:]
		}
		if strings.HasSuffix(inner, "-") {
			seg.trimR, inner = true, inner[:len(inner)-1]
		} else if strings.HasSuffix(inner, "+") {
			inner = inner[:len(inner)-1]
		}
		seg.s = strings.TrimSpace(inner)
		line += strings.Count(whole, "\n")
		src = src[len(whole):]
		if open == '%' && seg.s == "raw" {
			k := rawEnd(src)
			if k < 0 {
				return nil, fmt.Errorf("line %d: raw without endraw", seg.line)
			}
			segs = append(segs, seg) // for the whitespace rules; dropped below
			body := src[:k]
			end := src[k:]
			endClose := strings.Index(end, "%}") + 2
			segs = append(segs, segment{kind: 't', s: body, line: line})
			endSeg := segment{kind: '%', s: "endraw", line: line, trimL: strings.HasPrefix(end, "{%-"), trimR: strings.HasSuffix(end[:endClose], "-%}")}
			segs = append(segs, endSeg)
			line += strings.Count(src[:k+endClose], "\n")
			src = src[k+endClose:]
			continue
		}
		segs = append(segs, seg)
	}
	// Whitespace: '-' strips all of it; a statement or comment also takes
	// the newline after it (trim_blocks) and the spaces before it on its
	// line (lstrip_blocks).
	for i := range segs {
		s := &segs[i]
		if s.kind == 't' {
			continue
		}
		block := s.kind == '%' || s.kind == '#'
		if i > 0 && segs[i-1].kind == 't' {
			p := &segs[i-1]
			if s.trimL {
				p.s = strings.TrimRight(p.s, " \t\n\r")
			} else if block {
				k := strings.LastIndexByte(p.s, '\n')
				if strings.Trim(p.s[k+1:], " \t") == "" && (k >= 0 || i == 1) {
					p.s = p.s[:k+1]
				}
			}
		}
		if i+1 < len(segs) && segs[i+1].kind == 't' {
			n := &segs[i+1]
			if s.trimR {
				n.s = strings.TrimLeft(n.s, " \t\n\r")
			} else if block {
				if strings.HasPrefix(n.s, "\r\n") {
					n.s = n.s[2:]
				} else if strings.HasPrefix(n.s, "\n") {
					n.s = n.s[1:]
				}
			}
		}
	}
	out := segs[:0]
	for _, s := range segs {
		if s.kind != '#' && !(s.kind == '%' && (s.s == "raw" || s.s == "endraw")) {
			out = append(out, s)
		}
	}
	return out, nil
}

func indexTag(s string) int {
	for i := 0; i+1 < len(s); i++ {
		if s[i] == '{' && (s[i+1] == '{' || s[i+1] == '%' || s[i+1] == '#') {
			return i
		}
	}
	return -1
}

func rawEnd(s string) int {
	for i := 0; ; {
		k := strings.Index(s[i:], "{%")
		if k < 0 {
			return -1
		}
		k += i
		rest := strings.TrimLeft(s[k+2:], "-+ \t\n")
		if strings.HasPrefix(rest, "endraw") {
			return k
		}
		i = k + 2
	}
}

// Parse parses a template.
func Parse(src string) (*Template, error) {
	segs, err := lex(src)
	if err != nil {
		return nil, err
	}
	p := &parser{segs: segs}
	body, end, err := p.block()
	if err != nil {
		return nil, err
	}
	if end != "" {
		return nil, fmt.Errorf("line %d: %q with nothing open", p.line(), end)
	}
	return &Template{body: body}, nil
}

type parser struct {
	segs []segment
	pos  int
}

func (p *parser) line() int {
	if p.pos > 0 && p.pos <= len(p.segs) {
		return p.segs[p.pos-1].line
	}
	return 0
}

// block parses nodes up to a statement that ends or continues a block
// (endif, else, elif, endfor, endmacro, endset, endgeneration) and
// returns that statement, "" at the end of the template.
func (p *parser) block() ([]node, string, error) {
	var out []node
	for p.pos < len(p.segs) {
		s := p.segs[p.pos]
		p.pos++
		switch s.kind {
		case 't':
			if s.s != "" {
				out = append(out, textNode{s.s})
			}
		case '{':
			e, err := parseExpr(s.s)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %w", s.line, err)
			}
			out = append(out, outNode{e})
		case '%':
			word, rest := splitWord(s.s)
			switch word {
			case "endif", "else", "elif", "endfor", "endmacro", "endset", "endgeneration", "endfilter":
				return out, s.s, nil
			}
			n, err := p.statement(word, rest)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %w", s.line, err)
			}
			if n != nil {
				out = append(out, n)
			}
		}
	}
	return out, "", nil
}

// indexClose is the index in s of the tag's close, outside the quoted
// strings of its expression (a string may hold "}}", Ministral's template
// writes one), -1 when there is none.
func indexClose(s, close string) int {
	var quote byte
	for i := 0; i < len(s); i++ {
		switch c := s[i]; {
		case quote != 0 && c == '\\':
			i++
		case quote != 0 && c == quote:
			quote = 0
		case quote != 0:
		case c == '"' || c == '\'':
			quote = c
		case strings.HasPrefix(s[i:], close):
			return i
		}
	}
	return -1
}

func splitWord(s string) (string, string) {
	i := strings.IndexAny(s, " \t\n(")
	if i < 0 {
		return s, ""
	}
	return s[:i], strings.TrimSpace(s[i:])
}

func (p *parser) statement(word, rest string) (node, error) {
	switch word {
	case "if":
		n := &ifNode{}
		cond := rest
		for {
			e, err := parseExpr(cond)
			if err != nil {
				return nil, err
			}
			body, end, err := p.block()
			if err != nil {
				return nil, err
			}
			n.conds, n.bodies = append(n.conds, e), append(n.bodies, body)
			w, r := splitWord(end)
			switch w {
			case "elif":
				cond = r
				continue
			case "else":
				els, end, err := p.block()
				if err != nil {
					return nil, err
				}
				if end != "endif" {
					return nil, fmt.Errorf("if: %q where endif was expected", end)
				}
				n.els = els
			case "endif":
			default:
				return nil, fmt.Errorf("if: %q where endif was expected", end)
			}
			return n, nil
		}
	case "for":
		in := findKeyword(rest, "in")
		if in < 0 {
			return nil, fmt.Errorf("for without in: %q", rest)
		}
		n := &forNode{}
		for _, v := range strings.Split(rest[:in], ",") {
			n.vars = append(n.vars, strings.TrimSpace(v))
		}
		iterSrc := rest[in+2:]
		if strings.HasSuffix(strings.TrimSpace(iterSrc), " recursive") {
			n.recur, iterSrc = true, strings.TrimSuffix(strings.TrimSpace(iterSrc), " recursive")
		}
		if k := findKeyword(iterSrc, "if"); k >= 0 && !hasElse(iterSrc[k:]) {
			c, err := parseExpr(iterSrc[k+2:])
			if err != nil {
				return nil, err
			}
			n.cond, iterSrc = c, iterSrc[:k]
		}
		e, err := parseExpr(iterSrc)
		if err != nil {
			return nil, err
		}
		n.iter = e
		body, end, err := p.block()
		if err != nil {
			return nil, err
		}
		n.body = body
		if end == "else" {
			if n.els, end, err = p.block(); err != nil {
				return nil, err
			}
		}
		if end != "endfor" {
			return nil, fmt.Errorf("for: %q where endfor was expected", end)
		}
		return n, nil
	case "set":
		eq := strings.Index(rest, "=")
		n := &setNode{}
		lhs := rest
		if eq >= 0 && (eq+1 >= len(rest) || rest[eq+1] != '=') {
			lhs = rest[:eq]
			// A tuple without parentheses on the right (Apriel's
			// "set a, b = '', true") is a list to unpack.
			if parts := splitTop(rest[eq+1:]); len(parts) > 1 {
				var items []expr
				for _, part := range parts {
					e, err := parseExpr(part)
					if err != nil {
						return nil, err
					}
					items = append(items, e)
				}
				n.value = listLit{items}
			} else {
				e, err := parseExpr(rest[eq+1:])
				if err != nil {
					return nil, err
				}
				n.value = e
			}
		}
		lhs = strings.TrimSpace(lhs)
		if a, b, ok := strings.Cut(lhs, "."); ok {
			n.target, n.attr = []string{strings.TrimSpace(a), strings.TrimSpace(b)}, true
		} else {
			for _, v := range strings.Split(lhs, ",") {
				n.target = append(n.target, strings.TrimSpace(v))
			}
		}
		if n.value == nil {
			body, end, err := p.block()
			if err != nil {
				return nil, err
			}
			if end != "endset" {
				return nil, fmt.Errorf("set: %q where endset was expected", end)
			}
			n.body = body
		}
		return n, nil
	case "macro":
		open := strings.IndexByte(rest, '(')
		if open < 0 || !strings.HasSuffix(rest, ")") {
			return nil, fmt.Errorf("macro: %q", rest)
		}
		n := &macroNode{name: strings.TrimSpace(rest[:open]), defaults: map[string]expr{}}
		for _, a := range splitTop(rest[open+1 : len(rest)-1]) {
			name, def, hasDef := strings.Cut(a, "=")
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			n.params = append(n.params, name)
			if hasDef {
				e, err := parseExpr(def)
				if err != nil {
					return nil, err
				}
				n.defaults[name] = e
			}
		}
		body, end, err := p.block()
		if err != nil {
			return nil, err
		}
		if end != "endmacro" {
			return nil, fmt.Errorf("macro: %q where endmacro was expected", end)
		}
		n.body = body
		return n, nil
	case "break":
		return breakNode{}, nil
	case "continue":
		return continueNode{}, nil
	case "generation": // transformers' assistant-mask marker: its body as is
		body, end, err := p.block()
		if err != nil {
			return nil, err
		}
		if end != "endgeneration" {
			return nil, fmt.Errorf("generation: %q where endgeneration was expected", end)
		}
		return &ifNode{conds: []expr{lit{true}}, bodies: [][]node{body}}, nil
	}
	return nil, fmt.Errorf("the statement %q is not one this renderer knows", word)
}

// findKeyword is the index of word in s as a whole word outside quotes
// and brackets, -1 when it is not there.
func findKeyword(s, word string) int {
	depth := 0
	var q byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case q != 0:
			if c == '\\' {
				i++
			} else if c == q {
				q = 0
			}
		case c == '\'' || c == '"':
			q = c
		case c == '(' || c == '[' || c == '{':
			depth++
		case c == ')' || c == ']' || c == '}':
			depth--
		case depth == 0 && strings.HasPrefix(s[i:], word) && (i == 0 || !isIdent(s[i-1])) && (i+len(word) == len(s) || !isIdent(s[i+len(word)])):
			return i
		}
	}
	return -1
}

func hasElse(s string) bool { return findKeyword(s, "else") >= 0 }

// splitTop splits s at the commas outside quotes and brackets.
func splitTop(s string) []string {
	var out []string
	depth, start := 0, 0
	var q byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case q != 0:
			if c == '\\' {
				i++
			} else if c == q {
				q = 0
			}
		case c == '\'' || c == '"':
			q = c
		case c == '(' || c == '[' || c == '{':
			depth++
		case c == ')' || c == ']' || c == '}':
			depth--
		case c == ',' && depth == 0:
			out = append(out, s[start:i])
			start = i + 1
		}
	}
	return append(out, s[start:])
}

func isIdent(c byte) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}

// Expressions.

type expr interface{}

type lit struct{ v Value }
type name struct{ n string }
type attr struct {
	x expr
	n string
}
type index struct{ x, i expr }
type slice struct{ x, lo, hi, step expr }
type call struct {
	f    expr
	args []expr
	kw   []kwArg
}
type kwArg struct {
	n string
	e expr
}
type filter struct {
	x    expr
	n    string
	args []expr
	kw   []kwArg
}
type test struct {
	x    expr
	n    string
	args []expr
	not  bool
}
type unary struct {
	op string
	x  expr
}
type binary struct {
	op   string
	l, r expr
}
type cond struct{ c, a, b expr }
type listLit struct{ items []expr }
type dictLit struct{ keys, vals []expr }

type token struct {
	kind byte // 'n' name, 's' string, 'i' int, 'f' float, 'o' operator
	s    string
}

func tokenize(s string) ([]token, error) {
	var out []token
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c == ' ' || c == '\t' || c == '\n' || c == '\r':
			i++
		case c == '\'' || c == '"':
			var b strings.Builder
			j := i + 1
			for ; j < len(s) && s[j] != c; j++ {
				if s[j] == '\\' && j+1 < len(s) {
					j++
					switch s[j] {
					case 'n':
						b.WriteByte('\n')
					case 't':
						b.WriteByte('\t')
					case 'r':
						b.WriteByte('\r')
					case '\\', '\'', '"':
						b.WriteByte(s[j])
					default:
						b.WriteByte('\\')
						b.WriteByte(s[j])
					}
					continue
				}
				b.WriteByte(s[j])
			}
			if j >= len(s) {
				return nil, fmt.Errorf("an unclosed string in %q", s)
			}
			out = append(out, token{'s', b.String()})
			i = j + 1
		case c >= '0' && c <= '9':
			j := i
			for j < len(s) && (s[j] >= '0' && s[j] <= '9' || s[j] == '_') {
				j++
			}
			kind := byte('i')
			if j+1 < len(s) && s[j] == '.' && s[j+1] >= '0' && s[j+1] <= '9' {
				kind = 'f'
				j++
				for j < len(s) && s[j] >= '0' && s[j] <= '9' {
					j++
				}
			}
			out = append(out, token{kind, strings.ReplaceAll(s[i:j], "_", "")})
			i = j
		case isIdent(c):
			j := i
			for j < len(s) && isIdent(s[j]) {
				j++
			}
			out = append(out, token{'n', s[i:j]})
			i = j
		default:
			op := ""
			for _, o := range []string{"//", "**", "==", "!=", "<=", ">="} {
				if strings.HasPrefix(s[i:], o) {
					op = o
					break
				}
			}
			if op == "" {
				if !strings.ContainsRune("+-*/%~<>()[]{}.,:|=", rune(c)) {
					return nil, fmt.Errorf("unexpected %q in %q", c, s)
				}
				op = string(c)
			}
			out = append(out, token{'o', op})
			i += len(op)
		}
	}
	return out, nil
}

type exprParser struct {
	t   []token
	pos int
	src string
}

func parseExpr(s string) (expr, error) {
	t, err := tokenize(s)
	if err != nil {
		return nil, err
	}
	p := &exprParser{t: t, src: s}
	e, err := p.ternary()
	if err != nil {
		return nil, err
	}
	if p.pos != len(p.t) {
		return nil, fmt.Errorf("unexpected %q in %q", p.t[p.pos].s, s)
	}
	return e, nil
}

func (p *exprParser) peek() token {
	if p.pos < len(p.t) {
		return p.t[p.pos]
	}
	return token{}
}

func (p *exprParser) isOp(s string) bool   { t := p.peek(); return t.kind == 'o' && t.s == s }
func (p *exprParser) isWord(s string) bool { t := p.peek(); return t.kind == 'n' && t.s == s }

func (p *exprParser) expect(s string) error {
	if !p.isOp(s) {
		return fmt.Errorf("expected %q in %q", s, p.src)
	}
	p.pos++
	return nil
}

func (p *exprParser) ternary() (expr, error) {
	a, err := p.or()
	if err != nil {
		return nil, err
	}
	if !p.isWord("if") {
		return a, nil
	}
	p.pos++
	c, err := p.or()
	if err != nil {
		return nil, err
	}
	var b expr = lit{Undefined{}}
	if p.isWord("else") {
		p.pos++
		if b, err = p.ternary(); err != nil {
			return nil, err
		}
	}
	return cond{c, a, b}, nil
}

func (p *exprParser) or() (expr, error) {
	l, err := p.and()
	for err == nil && p.isWord("or") {
		p.pos++
		var r expr
		if r, err = p.and(); err == nil {
			l = binary{"or", l, r}
		}
	}
	return l, err
}

func (p *exprParser) and() (expr, error) {
	l, err := p.not()
	for err == nil && p.isWord("and") {
		p.pos++
		var r expr
		if r, err = p.not(); err == nil {
			l = binary{"and", l, r}
		}
	}
	return l, err
}

func (p *exprParser) not() (expr, error) {
	if p.isWord("not") {
		p.pos++
		x, err := p.not()
		return unary{"not", x}, err
	}
	return p.compare()
}

func (p *exprParser) compare() (expr, error) {
	l, err := p.concat()
	for err == nil {
		op := ""
		switch t := p.peek(); {
		case t.kind == 'o' && (t.s == "==" || t.s == "!=" || t.s == "<" || t.s == ">" || t.s == "<=" || t.s == ">="):
			op = t.s
			p.pos++
		case p.isWord("in"):
			op = "in"
			p.pos++
		case p.isWord("not") && p.pos+1 < len(p.t) && p.t[p.pos+1].kind == 'n' && p.t[p.pos+1].s == "in":
			op = "not in"
			p.pos += 2
		default:
			return l, nil
		}
		var r expr
		if r, err = p.concat(); err == nil {
			l = binary{op, l, r}
		}
	}
	return l, err
}

func (p *exprParser) concat() (expr, error) {
	l, err := p.sum()
	for err == nil && p.isOp("~") {
		p.pos++
		var r expr
		if r, err = p.sum(); err == nil {
			l = binary{"~", l, r}
		}
	}
	return l, err
}

func (p *exprParser) sum() (expr, error) {
	l, err := p.product()
	for err == nil && (p.isOp("+") || p.isOp("-")) {
		op := p.peek().s
		p.pos++
		var r expr
		if r, err = p.product(); err == nil {
			l = binary{op, l, r}
		}
	}
	return l, err
}

func (p *exprParser) product() (expr, error) {
	l, err := p.power()
	for err == nil && (p.isOp("*") || p.isOp("/") || p.isOp("//") || p.isOp("%")) {
		op := p.peek().s
		p.pos++
		var r expr
		if r, err = p.power(); err == nil {
			l = binary{op, l, r}
		}
	}
	return l, err
}

func (p *exprParser) power() (expr, error) {
	l, err := p.unary()
	for err == nil && p.isOp("**") {
		p.pos++
		var r expr
		if r, err = p.unary(); err == nil {
			l = binary{"**", l, r}
		}
	}
	return l, err
}

func (p *exprParser) unary() (expr, error) {
	if p.isOp("-") || p.isOp("+") {
		op := p.peek().s
		p.pos++
		x, err := p.unary()
		return unary{op, x}, err
	}
	x, err := p.primary()
	if err != nil {
		return nil, err
	}
	if x, err = p.postfix(x); err != nil {
		return nil, err
	}
	return p.filters(x)
}

func (p *exprParser) filters(x expr) (expr, error) {
	for {
		switch {
		case p.isOp("|"):
			p.pos++
			t := p.peek()
			if t.kind != 'n' {
				return nil, fmt.Errorf("a filter name expected in %q", p.src)
			}
			p.pos++
			f := filter{x: x, n: t.s}
			if p.isOp("(") {
				args, kw, err := p.args()
				if err != nil {
					return nil, err
				}
				f.args, f.kw = args, kw
			}
			x = f
		case p.isWord("is"):
			p.pos++
			ts := test{x: x}
			if p.isWord("not") {
				ts.not = true
				p.pos++
			}
			t := p.peek()
			if t.kind != 'n' {
				return nil, fmt.Errorf("a test name expected in %q", p.src)
			}
			p.pos++
			ts.n = t.s
			if p.isOp("(") {
				args, _, err := p.args()
				if err != nil {
					return nil, err
				}
				ts.args = args
			} else if nt := p.peek(); nt.kind == 's' || nt.kind == 'i' || nt.kind == 'f' || nt.kind == 'n' && !isKeyword(nt.s) {
				a, err := p.primary()
				if err != nil {
					return nil, err
				}
				if a, err = p.postfix(a); err != nil {
					return nil, err
				}
				ts.args = []expr{a}
			}
			x = ts
		default:
			return x, nil
		}
	}
}

func isKeyword(s string) bool {
	switch s {
	case "and", "or", "not", "in", "is", "if", "else":
		return true
	}
	return false
}

func (p *exprParser) postfix(x expr) (expr, error) {
	for {
		switch {
		case p.isOp("."):
			p.pos++
			t := p.peek()
			if t.kind != 'n' && t.kind != 'i' {
				return nil, fmt.Errorf("an attribute expected in %q", p.src)
			}
			p.pos++
			if t.kind == 'i' {
				n, _ := strconv.Atoi(t.s)
				x = index{x, lit{n}}
			} else {
				x = attr{x, t.s}
			}
		case p.isOp("["):
			p.pos++
			var parts [3]expr
			n := 0
			for {
				if p.isOp("]") {
					break
				}
				if p.isOp(":") {
					p.pos++
					n++
					if n > 2 {
						return nil, fmt.Errorf("a slice of more than three parts in %q", p.src)
					}
					continue
				}
				e, err := p.ternary()
				if err != nil {
					return nil, err
				}
				parts[n] = e
			}
			p.pos++
			if n == 0 {
				x = index{x, parts[0]}
			} else {
				x = slice{x, parts[0], parts[1], parts[2]}
			}
		case p.isOp("("):
			args, kw, err := p.args()
			if err != nil {
				return nil, err
			}
			x = call{x, args, kw}
		default:
			return x, nil
		}
	}
}

func (p *exprParser) args() ([]expr, []kwArg, error) {
	if err := p.expect("("); err != nil {
		return nil, nil, err
	}
	var args []expr
	var kw []kwArg
	for !p.isOp(")") {
		if t := p.peek(); t.kind == 'n' && p.pos+1 < len(p.t) && p.t[p.pos+1].kind == 'o' && p.t[p.pos+1].s == "=" {
			p.pos += 2
			e, err := p.ternary()
			if err != nil {
				return nil, nil, err
			}
			kw = append(kw, kwArg{t.s, e})
		} else if p.isOp("**") {
			// **mapping: its keys as keyword arguments (kwArg.n empty).
			p.pos++
			e, err := p.ternary()
			if err != nil {
				return nil, nil, err
			}
			kw = append(kw, kwArg{"", e})
		} else {
			e, err := p.ternary()
			if err != nil {
				return nil, nil, err
			}
			args = append(args, e)
		}
		if p.isOp(",") {
			p.pos++
		} else if !p.isOp(")") {
			return nil, nil, fmt.Errorf("expected , or ) in %q", p.src)
		}
	}
	p.pos++
	return args, kw, nil
}

func (p *exprParser) primary() (expr, error) {
	t := p.peek()
	if t.kind == 0 {
		return nil, fmt.Errorf("an expression ends early: %q", p.src)
	}
	p.pos++
	switch t.kind {
	case 's':
		s := t.s
		for p.peek().kind == 's' { // adjacent literals join
			s += p.peek().s
			p.pos++
		}
		return lit{s}, nil
	case 'i':
		n, err := strconv.Atoi(t.s)
		return lit{n}, err
	case 'f':
		f, err := strconv.ParseFloat(t.s, 64)
		return lit{f}, err
	case 'n':
		switch t.s {
		case "true", "True":
			return lit{true}, nil
		case "false", "False":
			return lit{false}, nil
		case "none", "None":
			return lit{nil}, nil
		}
		return name{t.s}, nil
	}
	switch t.s {
	case "(":
		if p.isOp(")") {
			p.pos++
			return listLit{}, nil
		}
		e, err := p.ternary()
		if err != nil {
			return nil, err
		}
		if p.isOp(",") { // a tuple
			items := []expr{e}
			for p.isOp(",") {
				p.pos++
				if p.isOp(")") {
					break
				}
				x, err := p.ternary()
				if err != nil {
					return nil, err
				}
				items = append(items, x)
			}
			e = listLit{items}
		}
		return e, p.expect(")")
	case "[":
		var items []expr
		for !p.isOp("]") {
			e, err := p.ternary()
			if err != nil {
				return nil, err
			}
			items = append(items, e)
			if p.isOp(",") {
				p.pos++
			} else if !p.isOp("]") {
				return nil, fmt.Errorf("expected , or ] in %q", p.src)
			}
		}
		p.pos++
		return listLit{items}, nil
	case "{":
		d := dictLit{}
		for !p.isOp("}") {
			k, err := p.ternary()
			if err != nil {
				return nil, err
			}
			if err := p.expect(":"); err != nil {
				return nil, err
			}
			v, err := p.ternary()
			if err != nil {
				return nil, err
			}
			d.keys, d.vals = append(d.keys, k), append(d.vals, v)
			if p.isOp(",") {
				p.pos++
			} else if !p.isOp("}") {
				return nil, fmt.Errorf("expected , or } in %q", p.src)
			}
		}
		p.pos++
		return d, nil
	}
	return nil, fmt.Errorf("unexpected %q in %q", t.s, p.src)
}
