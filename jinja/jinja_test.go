package jinja

import "testing"

// What Jinja (transformers' environment: trim_blocks, lstrip_blocks)
// renders, case by case.
func TestRender(t *testing.T) {
	d := NewDict()
	d.Set("name", "get_weather")
	d.Set("args", FromGo(map[string]any{"city": "Paris", "days": 3.0}))
	msgs := []Value{}
	for _, r := range []string{"system", "user", "assistant", "user"} {
		m := NewDict()
		m.Set("role", r)
		m.Set("content", r+" text")
		msgs = append(msgs, m)
	}
	vars := map[string]Value{"messages": msgs, "tool": d, "n": 3, "s": "  padded  ", "nums": []Value{3, 1, 2}}
	for _, c := range []struct{ src, want string }{
		// trim_blocks takes the newline after a block tag; lstrip_blocks the
		// indentation before it; '-' takes all the whitespace.
		{"{% if true %}\n  yes\n{% endif %}\n", "  yes\n"},
		{"    {% if true %}x{% endif %}", "x"},
		{"a  {{- 'b' -}}  c", "abc"},
		{"a\n{#- comment -#}\nb", "ab"},
		{"{{ 'x' }}\n{{ 'y' }}", "x\ny"},
		// A string may hold a tag's close (Ministral 8B's template).
		{`{{- "}}" }}{% if "%}" %}y{% endif %}{{ '\'}}' }}`, "}}y'}}"},
		// A loop's set stays in the loop; a namespace carries out.
		{"{% set x = 1 %}{% for i in [1,2] %}{% set x = i %}{% endfor %}{{ x }}", "1"},
		{"{% set ns = namespace(x=1) %}{% for i in [1,2] %}{% set ns.x = i %}{% endfor %}{{ ns.x }}", "2"},
		{"{% for m in messages %}{{ loop.index0 }}{{ m.role[0] }}{% if not loop.last %},{% endif %}{% endfor %}", "0s,1u,2a,3u"},
		{"{% for m in messages[::-1] %}{{ m.role }} {% endfor %}", "user assistant user system "},
		{"{% for m in messages if m.role == 'user' %}{{ loop.index }}{% endfor %}", "12"},
		{"{% for m in messages %}{% if loop.previtem is defined %}{{ loop.previtem.role[0] }}{% endif %}{% endfor %}", "sua"},
		{"{{ messages|selectattr('role', 'equalto', 'user')|list|length }}", "2"},
		{"{{ messages|map(attribute='role')|join('|') }}", "system|user|assistant|user"},
		// Python's values: tojson is json.dumps(ensure_ascii=False).
		{"{{ tool|tojson }}", `{"name": "get_weather", "args": {"city": "Paris", "days": 3}}`},
		{"{{ tool.args|tojson(indent=2) }}", "{\n  \"city\": \"Paris\",\n  \"days\": 3\n}"},
		{"{{ {'a': 'é\"'}|tojson }}", `{"a": "é\""}`},
		{"{{ tool.args }}", "{'city': 'Paris', 'days': 3}"},
		{"{{ [1, 'a', none, true] }}", "[1, 'a', None, True]"},
		{"{{ 7 / 2 }} {{ 7 // 2 }} {{ -7 % 3 }} {{ 2 ** 3 }} {{ 1.5 + 1 }}", "3.5 3 2 8 2.5"},
		{"{{ n ~ 'x' }} {{ 'a' + 'b' }} {{ 'ab' * 2 }}", "3x ab abab"},
		{"{{ s|trim }}|{{ s.strip() }}|{{ s.lstrip() }}|", "padded|padded|padded  |"},
		{"{{ 'a,b,,c'.split(',') }}", "['a', 'b', '', 'c']"},
		{"{{ 'x</think>y'.split('</think>')[-1] }}", "y"},
		{"{{ 'Hello'.startswith(('He', 'X')) }} {{ 'hello' is lower }}", "True True"},
		{"{{ undefinedvar is defined }} {{ none is none }} {{ tool is mapping }} {{ nums is iterable }}", "False True True True"},
		{"{{ 'x' in undefinedvar }} {{ 'x' not in undefinedvar }}", "False True"},
		{"{{ 'a' if n > 2 else 'b' }}{{ 'c' if n > 5 }}", "a"},
		{"{{ nums|sort|join }} {{ nums|reverse|list }} {{ nums|first }}{{ nums|last }}", "123 [2, 1, 3] 32"},
		{"{% for k, v in tool.args|items %}{{ k }}={{ v }};{% endfor %}", "city=Paris;days=3;"},
		{"{% macro f(a, b='B') %}[{{ a }}{{ b }}]{% endmacro %}{{ f('x') }}{{ f('y', b='z') }}", "[xB][yz]"},
		{"{% macro g(v) %}<{{ v }}{{ w }}>{% endmacro %}{% macro f(a) %}{{ g(a)|replace('<', '(') }}{% endmacro %}{% set w = '!' %}{{ f('x') }}", "(x!>"},
		{"{% for i in range(5) %}{% if i == 1 %}{% continue %}{% endif %}{% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}", "02"},
		{"{% set c %}in {{ n }}{% endset %}[{{ c }}]", "[in 3]"},
		{"{{ 'user' in ['user', 'tool'] }} {{ 'x' not in 'abc' }}", "True True"},
		{"{% raw %}{{ kept }}{% endraw %}", "{{ kept }}"},
	} {
		tpl, err := Parse(c.src)
		if err != nil {
			t.Errorf("%q: %v", c.src, err)
			continue
		}
		got, err := tpl.Render(vars)
		if err != nil {
			t.Errorf("%q: %v", c.src, err)
			continue
		}
		if got != c.want {
			t.Errorf("%q:\ngot  %q\nwant %q", c.src, got, c.want)
		}
	}
}

func TestRaiseExceptionIsAnError(t *testing.T) {
	tpl, err := Parse("{{ raise_exception('no system') }}")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tpl.Render(nil); err == nil || err.Error() != "the chat template refuses: no system" {
		t.Fatalf("got %v", err)
	}
}

// A dict literal's number keys stay numbers: sorted and compared as
// numbers, looked up by number (Seed-OSS's thinking budget table).
func TestADictsNumberKeysStayNumbers(t *testing.T) {
	src := `{%- set d = {0: 0, 512: 128, 16384: 1024, 2048: 512} -%}{%- set ns = namespace(i=none) -%}` +
		`{%- for k, v in d | dictsort -%}{{ k }},{% if ns.i is none and b <= k %}{% set ns.i = v %}{% endif %}{%- endfor -%}` +
		`{{ ns.i }} {{ d[16384] }} {{ d.keys() | list }}`
	tpl, err := Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	got, err := tpl.Render(map[string]Value{"b": 1000})
	if err != nil {
		t.Fatal(err)
	}
	if want := "0,512,2048,16384,512 1024 [0, 512, 16384, 2048]"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// A set unpacks a tuple written without parentheses (Apriel's template).
func TestSetUnpacksABareTuple(t *testing.T) {
	tpl, err := Parse(`{%- set a, b, c = '', true, "default" -%}[{{ a }}|{{ b }}|{{ c }}]`)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tpl.Render(map[string]Value{})
	if err != nil || out != "[|True|default]" {
		t.Errorf("%q, %v", out, err)
	}
}

// DICT() OVER A MAPPING AND A SPREAD: DeepSeek V4.1's template rebuilds a
// tool's schema a key at a time, dict(d, **{k: v}), then names it,
// dict(d, name=...). The mapping's keys keep their order, the keywords
// follow, and a key given again keeps its place with the new value: the
// text jinja2 3.1.6 gives. A spread of what is no mapping is an error.
func TestDictTakesAMappingAndASpread(t *testing.T) {
	src := `{%- set s = namespace(d={}) -%}` +
		`{%- for k, v in fn.items() if k != "namespace" -%}{%- set s.d = dict(s.d, **{k: v}) -%}{%- endfor -%}` +
		`{%- set s.d = dict(s.d, name="ns::" ~ fn.name) -%}{{ s.d | tojson }}`
	tpl, err := Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	fn := NewDict()
	fn.Set("name", "get")
	fn.Set("namespace", "ns")
	fn.Set("description", "d")
	fn.Set("zeta", 1)
	got, err := tpl.Render(map[string]Value{"fn": fn})
	if want := `{"name": "ns::get", "description": "d", "zeta": 1}`; err != nil || got != want {
		t.Errorf("got %q, %v; want %q", got, err, want)
	}
	if tpl, err = Parse(`{{ dict(**3) }}`); err == nil {
		_, err = tpl.Render(nil)
	}
	if err == nil {
		t.Error("a spread of a number rendered")
	}
}
