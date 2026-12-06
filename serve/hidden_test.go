package serve

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	llm "github.com/guregodevo/memdoorllm"
)

type fakeHidden struct {
	fakeEngine
	msgs   []llm.Message
	effort string
	prefix string
}

func (f *fakeHidden) Hidden(msgs []llm.Message, effort, prefix string, layers []int, last int) (llm.HiddenStates, error) {
	f.msgs, f.effort, f.prefix = msgs, effort, prefix
	if last == 0 {
		last = 1
	}
	hs := llm.HiddenStates{Tokens: 10, Width: 2, Layers: layers}
	for p := 10 - last; p < 10; p++ {
		hs.Positions = append(hs.Positions, p)
	}
	for _, l := range layers {
		if l > 3 {
			return llm.HiddenStates{}, fmt.Errorf("hidden states: layer %d is not one of 0 to 3", l)
		}
		rows := make([][]float32, last)
		for p := range rows {
			rows[p] = []float32{float32(l), float32(hs.Positions[p])}
		}
		hs.States = append(hs.States, rows)
	}
	return hs, nil
}

const hiddenBody = `{"messages":[{"role":"user","content":"2+2?"}],"reasoning_effort":"high","prefix":"Let me","layers":[1,3],"last":2}`

func TestHiddenIsOffWithoutEdit(t *testing.T) {
	url := newEditServer(t, &fakeHidden{}, false)
	if resp, _ := post(t, url+"/v1/hidden", hiddenBody); resp.StatusCode != http.StatusNotFound {
		t.Fatalf("POST /v1/hidden without --edit: %d", resp.StatusCode)
	}
}

func TestHiddenAnswersTheStatesOfTheLastTokens(t *testing.T) {
	f := &fakeHidden{}
	url := newEditServer(t, f, true)
	resp, v := post(t, url+"/v1/hidden", hiddenBody)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/hidden: %d %v", resp.StatusCode, v)
	}
	if got := fmt.Sprint(v["tokens"], v["width"], v["layers"], v["positions"], v["states"]); got != "10 2 [1 3] [8 9] [[[1 8] [1 9]] [[3 8] [3 9]]]" {
		t.Fatalf("answer %s", got)
	}
	if len(f.msgs) != 1 || f.msgs[0].Content != "2+2?" || f.effort != "high" || f.prefix != "Let me" {
		t.Fatalf("the engine was asked %+v, effort %q, prefix %q", f.msgs, f.effort, f.prefix)
	}
}

func TestHiddenRefusesWhatItCannotRead(t *testing.T) {
	url := newEditServer(t, &fakeHidden{}, true)
	for _, c := range []struct {
		body string
		code int
		says string
	}{
		{`{"messages":[],"layers":[1]}`, http.StatusBadRequest, "messages is empty"},
		{`{"messages":[{"role":"user","content":"a"}]}`, http.StatusBadRequest, "layers is empty"},
		{`{"messages":[{"role":"user","content":"a"}],"layers":[1],"last":-1}`, http.StatusBadRequest, "last is negative"},
		{`{"messages":[{"role":"user","content":"a"}],"layers":[9]}`, http.StatusUnprocessableEntity, "layer 9 is not one of 0 to 3"},
	} {
		resp, v := post(t, url+"/v1/hidden", c.body)
		if resp.StatusCode != c.code || !strings.Contains(fmt.Sprint(v["error"]), c.says) {
			t.Errorf("%s: %d %v, want %d %q", c.body, resp.StatusCode, v["error"], c.code, c.says)
		}
	}
}

func TestHiddenOnAModelThatGivesNone(t *testing.T) {
	url := newEditServer(t, newFakeEditor(), true)
	resp, v := post(t, url+"/v1/hidden", hiddenBody)
	if resp.StatusCode != http.StatusNotImplemented || !strings.Contains(fmt.Sprint(v["error"]), "gives no hidden states") {
		t.Fatalf("%d %v", resp.StatusCode, v)
	}
}
