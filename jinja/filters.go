package jinja

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

func (r *renderer) filter(x filter, f *frame) (Value, error) {
	v, err := r.eval(x.x, f)
	if err != nil {
		return nil, err
	}
	args, kw, err := r.args(x.args, x.kw, f)
	if err != nil {
		return nil, err
	}
	return r.applyFilter(x.n, v, args, kw)
}

func (r *renderer) applyFilter(n string, v Value, args []Value, kw map[string]Value) (Value, error) {
	argOr := func(i int, k string, def Value) Value {
		if i < len(args) {
			return args[i]
		}
		if a, ok := kw[k]; ok {
			return a
		}
		return def
	}
	switch n {
	case "safe", "e", "escape", "forceescape":
		if n == "safe" {
			return v, nil
		}
		s := str(v)
		return strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&#34;", "'", "&#39;").Replace(s), nil
	case "string":
		return str(v), nil
	case "trim":
		if c, ok := argOr(0, "chars", nil).(string); ok {
			return strings.Trim(str(v), c), nil
		}
		return strings.TrimFunc(str(v), unicode.IsSpace), nil
	case "length", "count":
		return length(v)
	case "tojson":
		indent := 0
		if i, ok := argOr(0, "indent", nil).(int); ok {
			indent = i
		}
		sortKeys := truthy(argOr(1, "sort_keys", false))
		return toJSON(v, indent, sortKeys)
	case "items":
		switch d := v.(type) {
		case *Dict:
			return callMethod(method{d, "items"}, nil, nil)
		case Undefined:
			return []Value{}, nil
		}
		return nil, fmt.Errorf("items of a %s", typeName(v))
	case "list":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		return append([]Value{}, l...), nil
	case "first", "last":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		if len(l) == 0 {
			return Undefined{n}, nil
		}
		if n == "first" {
			return l[0], nil
		}
		return l[len(l)-1], nil
	case "join":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		sep := str(argOr(0, "d", ""))
		attrName, _ := argOr(1, "attribute", nil).(string)
		parts := make([]string, len(l))
		for i, e := range l {
			if attrName != "" {
				if e, err = getItem(e, attrName); err != nil {
					return nil, err
				}
			}
			parts[i] = str(e)
		}
		return strings.Join(parts, sep), nil
	case "default", "d":
		def := argOr(0, "default_value", "")
		if _, undef := v.(Undefined); undef || truthy(argOr(1, "boolean", false)) && !truthy(v) {
			return def, nil
		}
		return v, nil
	case "upper":
		return strings.ToUpper(str(v)), nil
	case "lower":
		return strings.ToLower(str(v)), nil
	case "capitalize":
		return capitalize(str(v)), nil
	case "title":
		return title(str(v)), nil
	case "replace":
		a, b := str(argOr(0, "old", "")), str(argOr(1, "new", ""))
		cnt := -1
		if c, ok := argOr(2, "count", nil).(int); ok {
			cnt = c
		}
		return strings.Replace(str(v), a, b, cnt), nil
	case "int":
		switch x := v.(type) {
		case int:
			return x, nil
		case float64:
			return int(x), nil
		case bool:
			return map[bool]int{true: 1}[x], nil
		case string:
			if i, err := strconv.Atoi(strings.TrimSpace(x)); err == nil {
				return i, nil
			}
			if fl, err := strconv.ParseFloat(strings.TrimSpace(x), 64); err == nil {
				return int(fl), nil
			}
		}
		return argOr(0, "default", 0), nil
	case "float":
		switch x := v.(type) {
		case int:
			return float64(x), nil
		case float64:
			return x, nil
		case string:
			if fl, err := strconv.ParseFloat(strings.TrimSpace(x), 64); err == nil {
				return fl, nil
			}
		}
		return argOr(0, "default", 0.0), nil
	case "abs":
		switch x := v.(type) {
		case int:
			if x < 0 {
				return -x, nil
			}
			return x, nil
		case float64:
			return math.Abs(x), nil
		}
		return nil, fmt.Errorf("abs of a %s", typeName(v))
	case "round":
		fl, ok := num(v)
		if !ok {
			return nil, fmt.Errorf("round of a %s", typeName(v))
		}
		prec, _ := argOr(0, "precision", 0).(int)
		p := math.Pow(10, float64(prec))
		return math.RoundToEven(fl*p) / p, nil
	case "reverse":
		if s, ok := v.(string); ok {
			rs := []rune(s)
			for i, j := 0, len(rs)-1; i < j; i, j = i+1, j-1 {
				rs[i], rs[j] = rs[j], rs[i]
			}
			return string(rs), nil
		}
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		out := make([]Value, len(l))
		for i, e := range l {
			out[len(l)-1-i] = e
		}
		return out, nil
	case "unique":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		var out []Value
		for _, e := range l {
			seen := false
			for _, o := range out {
				seen = seen || equal(o, e)
			}
			if !seen {
				out = append(out, e)
			}
		}
		return out, nil
	case "sort", "dictsort":
		l, err := items(v)
		if n == "dictsort" {
			l, err = r.applyFilterList("items", v)
		}
		if err != nil {
			return nil, err
		}
		out := append([]Value{}, l...)
		attrName, _ := argOr(2, "attribute", nil).(string)
		key := func(e Value) Value {
			if n == "dictsort" {
				return e.([]Value)[0]
			}
			if attrName != "" {
				k, _ := getItem(e, attrName)
				return k
			}
			return e
		}
		var cmpErr error
		sort.SliceStable(out, func(i, j int) bool {
			c, err := compare(key(out[i]), key(out[j]))
			if err != nil {
				cmpErr = err
			}
			return c < 0
		})
		if truthy(argOr(0, "reverse", false)) {
			for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
				out[i], out[j] = out[j], out[i]
			}
		}
		return out, cmpErr
	case "map":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		out := make([]Value, len(l))
		if a, ok := kw["attribute"].(string); ok {
			for i, e := range l {
				if out[i], err = getItem(e, a); err != nil {
					return nil, err
				}
				if _, undef := out[i].(Undefined); undef {
					if d, ok := kw["default"]; ok {
						out[i] = d
					}
				}
			}
			return out, nil
		}
		if len(args) == 0 {
			return nil, fmt.Errorf("map with no filter or attribute")
		}
		fname := str(args[0])
		for i, e := range l {
			if out[i], err = r.applyFilter(fname, e, args[1:], nil); err != nil {
				return nil, err
			}
		}
		return out, nil
	case "select", "reject", "selectattr", "rejectattr":
		l, err := items(v)
		if err != nil {
			return nil, err
		}
		byAttr := strings.HasSuffix(n, "attr")
		rest := args
		attrName := ""
		if byAttr {
			if len(args) == 0 {
				return nil, fmt.Errorf("%s with no attribute", n)
			}
			attrName, rest = str(args[0]), args[1:]
		}
		out := []Value{}
		for _, e := range l {
			subj := e
			if byAttr {
				if subj, err = getItem(e, attrName); err != nil {
					return nil, err
				}
			}
			var ok bool
			if len(rest) == 0 {
				ok = truthy(subj)
			} else {
				if ok, err = applyTest(str(rest[0]), subj, rest[1:]); err != nil {
					return nil, err
				}
			}
			if ok == (n == "select" || n == "selectattr") {
				out = append(out, e)
			}
		}
		return out, nil
	case "indent":
		width := 4
		if w, ok := argOr(0, "width", 4).(int); ok {
			width = w
		} else if s, ok := argOr(0, "width", nil).(string); ok {
			_ = s
		}
		pad := strings.Repeat(" ", width)
		lines := strings.Split(str(v), "\n")
		first := truthy(argOr(1, "first", false))
		blank := truthy(argOr(2, "blank", false))
		for i := range lines {
			if i == 0 && !first || !blank && strings.TrimSpace(lines[i]) == "" {
				continue
			}
			lines[i] = pad + lines[i]
		}
		return strings.Join(lines, "\n"), nil
	case "wordcount":
		return len(strings.Fields(str(v))), nil
	case "center":
		return str(v), nil
	}
	return nil, fmt.Errorf("the filter %s is not one this renderer knows", n)
}

func (r *renderer) applyFilterList(n string, v Value) ([]Value, error) {
	out, err := r.applyFilter(n, v, nil, nil)
	if err != nil {
		return nil, err
	}
	l, _ := out.([]Value)
	return l, nil
}

func (r *renderer) test(x test, f *frame) (Value, error) {
	v, err := r.eval(x.x, f)
	if err != nil {
		return nil, err
	}
	args, _, err := r.args(x.args, nil, f)
	if err != nil {
		return nil, err
	}
	ok, err := applyTest(x.n, v, args)
	return ok != x.not, err
}

func applyTest(n string, v Value, args []Value) (bool, error) {
	arg := func() (Value, error) {
		if len(args) == 0 {
			return nil, fmt.Errorf("the test %s needs an argument", n)
		}
		return args[0], nil
	}
	switch n {
	case "defined":
		_, undef := v.(Undefined)
		return !undef, nil
	case "undefined":
		_, undef := v.(Undefined)
		return undef, nil
	case "none":
		return v == nil, nil
	case "string":
		_, ok := v.(string)
		return ok, nil
	case "number":
		_, ok := num(v)
		return ok, nil
	case "integer":
		_, ok := v.(int)
		return ok, nil
	case "float":
		_, ok := v.(float64)
		return ok, nil
	case "boolean":
		_, ok := v.(bool)
		return ok, nil
	case "true":
		return v == true, nil
	case "false":
		return v == false, nil
	case "mapping":
		switch v.(type) {
		case *Dict, *Namespace:
			return true, nil
		}
		return false, nil
	case "iterable":
		switch v.(type) {
		case string, []Value, *Dict:
			return true, nil
		}
		return false, nil
	case "sequence":
		switch v.(type) {
		case string, []Value, *Dict:
			return true, nil
		}
		return false, nil
	case "callable":
		switch v.(type) {
		case Func, *macro, method:
			return true, nil
		}
		return false, nil
	case "equalto", "eq", "==", "sameas":
		a, err := arg()
		return equal(v, a), err
	case "ne", "!=":
		a, err := arg()
		return !equal(v, a), err
	case "lt", "gt", "le", "ge", "lessthan", "greaterthan", "<", ">", "<=", ">=":
		a, err := arg()
		if err != nil {
			return false, err
		}
		c, err := compare(v, a)
		switch n {
		case "lt", "lessthan", "<":
			return c < 0, err
		case "gt", "greaterthan", ">":
			return c > 0, err
		case "le", "<=":
			return c <= 0, err
		}
		return c >= 0, err
	case "in":
		a, err := arg()
		if err != nil {
			return false, err
		}
		return contains(a, v)
	case "odd", "even":
		i, ok := v.(int)
		if !ok {
			return false, fmt.Errorf("%s of a %s", n, typeName(v))
		}
		return (i%2 != 0) == (n == "odd"), nil
	case "divisibleby":
		a, err := arg()
		if err != nil {
			return false, err
		}
		i, ok1 := v.(int)
		d, ok2 := a.(int)
		if !ok1 || !ok2 || d == 0 {
			return false, fmt.Errorf("divisibleby of %s by %s", repr(v), repr(a))
		}
		return i%d == 0, nil
	case "lower":
		s, ok := v.(string)
		return ok && s == strings.ToLower(s), nil
	case "upper":
		s, ok := v.(string)
		return ok && s == strings.ToUpper(s), nil
	}
	return false, fmt.Errorf("the test %s is not one this renderer knows", n)
}
