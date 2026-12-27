package jinja

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Value is a template value: nil (None), Undefined, bool, int, float64,
// string, []Value, *Dict, *Namespace, or a callable.
type Value any

// Undefined is a name or key that is not there.
type Undefined struct{ Name string }

// Dict is a mapping that keeps its keys' order, as Python's. A key that is
// not a string (a literal's {512: 128}, Seed-OSS's) is looked up by its
// text and kept as itself in orig: iterated, it is the number.
type Dict struct {
	keys []string
	m    map[string]Value
	orig map[string]Value
}

// NewDict is an empty Dict.
func NewDict() *Dict { return &Dict{m: map[string]Value{}} }

// Set sets k, keeping its place when it is there.
func (d *Dict) Set(k string, v Value) {
	if _, ok := d.m[k]; !ok {
		d.keys = append(d.keys, k)
	}
	d.m[k] = v
}

// SetKey sets key, a string or another value (SetKey(512, v)).
func (d *Dict) SetKey(key, v Value) {
	k := str(key)
	d.Set(k, v)
	if _, ok := key.(string); !ok {
		if d.orig == nil {
			d.orig = map[string]Value{}
		}
		d.orig[k] = key
	}
}

// Key is the key whose text is k, as it was set.
func (d *Dict) Key(k string) Value {
	if o, ok := d.orig[k]; ok {
		return o
	}
	return k
}

// Get is k's value.
func (d *Dict) Get(k string) (Value, bool) { v, ok := d.m[k]; return v, ok }

// Keys are the keys in order.
func (d *Dict) Keys() []string { return d.keys }

// Namespace is namespace(...): the one value a loop's body may change.
type Namespace struct{ *Dict }

// Func is a function a template calls.
type Func func(args []Value, kw map[string]Value) (Value, error)

type method struct {
	recv Value
	name string
}

// macro is a macro of the template, called with the names of the frame it is
// defined in: another macro's (Muse Glimmer 1.5's), those set before it is
// called.
type macro struct {
	n  *macroNode
	r  *renderer
	in *frame
}

// FromGo turns a Go value (from JSON: map[string]any, []any, float64,
// string, bool, nil) into a template value. JSON object keys are sorted,
// as Go's maps keep no order: use FromJSON to keep the order of a text.
func FromGo(v any) Value {
	switch x := v.(type) {
	case nil, bool, string, int:
		return x
	case int64:
		return int(x)
	case float64:
		if x == math.Trunc(x) && math.Abs(x) < 1<<53 {
			return int(x)
		}
		return x
	case []any:
		out := make([]Value, len(x))
		for i, e := range x {
			out[i] = FromGo(e)
		}
		return out
	case []string:
		out := make([]Value, len(x))
		for i, e := range x {
			out[i] = e
		}
		return out
	case map[string]any:
		d := NewDict()
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			d.Set(k, FromGo(x[k]))
		}
		return d
	case *Dict, []Value, Value:
		return x
	}
	return fmt.Sprint(v)
}

// FromJSON is a JSON text as a template value, an object's keys in the order
// the text has them. False when raw is not one JSON value.
func FromJSON(raw []byte) (Value, bool) {
	if !json.Valid(raw) {
		return nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	return readJSON(dec), true
}

// readJSON reads the next value of a valid JSON text.
func readJSON(dec *json.Decoder) Value {
	t, _ := dec.Token()
	switch t {
	case json.Delim('['):
		out := []Value{}
		for dec.More() {
			out = append(out, readJSON(dec))
		}
		dec.Token()
		return out
	case json.Delim('{'):
		d := NewDict()
		for dec.More() {
			k, _ := dec.Token()
			d.Set(k.(string), readJSON(dec))
		}
		dec.Token()
		return d
	}
	return FromGo(t)
}

func truthy(v Value) bool {
	switch x := v.(type) {
	case nil, Undefined:
		return false
	case bool:
		return x
	case int:
		return x != 0
	case float64:
		return x != 0
	case string:
		return x != ""
	case []Value:
		return len(x) > 0
	case *Dict:
		return len(x.keys) > 0
	}
	return true
}

// str is Python's str(v): what {{ v }} writes.
func str(v Value) string {
	switch x := v.(type) {
	case Undefined:
		return ""
	case string:
		return x
	}
	return repr(v)
}

// repr is Python's repr(v).
func repr(v Value) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case Undefined:
		return ""
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int:
		return strconv.Itoa(x)
	case float64:
		return pyFloat(x)
	case string:
		return pyQuote(x)
	case []Value:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = repr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *Dict:
		parts := make([]string, len(x.keys))
		for i, k := range x.keys {
			parts[i] = repr(x.Key(k)) + ": " + repr(x.m[k])
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case *Namespace:
		return "<Namespace " + repr(x.Dict) + ">"
	}
	return fmt.Sprint(v)
}

func pyFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	case math.IsNaN(f):
		return "nan"
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if e := strings.IndexByte(s, 'e'); e >= 0 { // Python: 1e-05, 1e+16
		mant, exp := s[:e], s[e+1:]
		sign := exp[0]
		digits := strings.TrimLeft(exp[1:], "0")
		if len(digits) < 2 {
			digits = strings.Repeat("0", 2-len(digits)) + digits
		}
		return mant + "e" + string(sign) + digits
	}
	if !strings.ContainsAny(s, ".") {
		s += ".0"
	}
	return s
}

func pyQuote(s string) string {
	q := byte('\'')
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		q = '"'
	}
	var b strings.Builder
	b.WriteByte(q)
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case r == rune(q):
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r < 0x20 || r == 0x7f:
			fmt.Fprintf(&b, `\x%02x`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte(q)
	return b.String()
}

// toJSON is Python's json.dumps(v, ensure_ascii=False, indent=indent),
// transformers' tojson.
func toJSON(v Value, indent int, sortKeys bool) (string, error) {
	var b strings.Builder
	err := writeJSON(&b, v, indent, 0, sortKeys)
	return b.String(), err
}

func writeJSON(b *strings.Builder, v Value, indent, depth int, sortKeys bool) error {
	item, kv := ", ", ": "
	if indent > 0 {
		item = ","
	}
	nl := func(d int) {
		if indent > 0 {
			b.WriteByte('\n')
			b.WriteString(strings.Repeat(" ", indent*d))
		}
	}
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case Undefined:
		return fmt.Errorf("tojson of an undefined value (%s)", x.Name)
	case bool:
		if x {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
	case int:
		b.WriteString(strconv.Itoa(x))
	case float64:
		switch {
		case math.IsNaN(x):
			b.WriteString("NaN")
		case math.IsInf(x, 1):
			b.WriteString("Infinity")
		case math.IsInf(x, -1):
			b.WriteString("-Infinity")
		default:
			b.WriteString(pyFloat(x))
		}
	case string:
		jsonQuote(b, x)
	case []Value:
		if len(x) == 0 {
			b.WriteString("[]")
			return nil
		}
		b.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				b.WriteString(item)
			}
			nl(depth + 1)
			if err := writeJSON(b, e, indent, depth+1, sortKeys); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteByte(']')
	case *Namespace:
		return writeJSON(b, x.Dict, indent, depth, sortKeys)
	case *Dict:
		if len(x.keys) == 0 {
			b.WriteString("{}")
			return nil
		}
		keys := x.keys
		if sortKeys {
			keys = append([]string(nil), keys...)
			sort.Strings(keys)
		}
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(item)
			}
			nl(depth + 1)
			jsonQuote(b, k)
			b.WriteString(kv)
			if err := writeJSON(b, x.m[k], indent, depth+1, sortKeys); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteByte('}')
	default:
		return fmt.Errorf("tojson of %T", v)
	}
	return nil
}

func jsonQuote(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(b, `\u%04x`, r)
			} else if r == utf8.RuneError {
				b.WriteString(`�`)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

func typeName(v Value) string {
	switch v.(type) {
	case nil:
		return "NoneType"
	case Undefined:
		return "Undefined"
	case bool:
		return "bool"
	case int:
		return "int"
	case float64:
		return "float"
	case string:
		return "str"
	case []Value:
		return "list"
	case *Dict:
		return "dict"
	case *Namespace:
		return "Namespace"
	}
	return fmt.Sprintf("%T", v)
}

func equal(a, b Value) bool {
	switch x := a.(type) {
	case nil:
		return b == nil
	case Undefined:
		_, ok := b.(Undefined)
		return ok
	case bool:
		y, ok := b.(bool)
		if ok {
			return x == y
		}
		if n, ok := num(b); ok { // True == 1
			return n == map[bool]float64{true: 1, false: 0}[x]
		}
		return false
	case int, float64:
		xf, _ := num(a)
		if _, isBool := b.(bool); isBool {
			return equal(b, a)
		}
		yf, ok := num(b)
		return ok && xf == yf
	case string:
		y, ok := b.(string)
		return ok && x == y
	case []Value:
		y, ok := b.([]Value)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !equal(x[i], y[i]) {
				return false
			}
		}
		return true
	case *Dict:
		y, ok := b.(*Dict)
		if !ok || len(x.keys) != len(y.keys) {
			return false
		}
		for _, k := range x.keys {
			yv, ok := y.m[k]
			if !ok || !equal(x.m[k], yv) {
				return false
			}
		}
		return true
	}
	return a == b
}

func num(v Value) (float64, bool) {
	switch x := v.(type) {
	case int:
		return float64(x), true
	case float64:
		return x, true
	}
	return 0, false
}

func length(v Value) (int, error) {
	switch x := v.(type) {
	case string:
		return utf8.RuneCountInString(x), nil
	case []Value:
		return len(x), nil
	case *Dict:
		return len(x.keys), nil
	case *Namespace:
		return len(x.keys), nil
	}
	return 0, fmt.Errorf("length of a %s", typeName(v))
}

// items lists what a for loop runs over: a list's items, a dict's keys, a
// string's characters.
func items(v Value) ([]Value, error) {
	switch x := v.(type) {
	case []Value:
		return x, nil
	case *Dict:
		out := make([]Value, len(x.keys))
		for i, k := range x.keys {
			out[i] = x.Key(k)
		}
		return out, nil
	case string:
		var out []Value
		for _, r := range x {
			out = append(out, string(r))
		}
		return out, nil
	case Undefined:
		return nil, nil // Jinja iterates an undefined value as empty
	}
	return nil, fmt.Errorf("a %s is not iterable", typeName(v))
}
