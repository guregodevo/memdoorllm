package deepseek41

import (
	"encoding/binary"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/gguf"
)

// reference reads a fixture's tokens and llama.cpp's logits after each.
func reference(t *testing.T, dir string, vocab int) ([]int, [][]float32) {
	t.Helper()
	text, err := os.ReadFile("testdata/tokens.txt")
	if err != nil {
		t.Fatal(err)
	}
	var tokens []int
	for _, f := range strings.Fields(string(text)) {
		id, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		tokens = append(tokens, id)
	}
	raw, err := os.ReadFile("testdata/" + dir + "/logits.f32")
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != 4*vocab*len(tokens) {
		t.Fatalf("%d bytes of logits for %d tokens of %d", len(raw), len(tokens), vocab)
	}
	rows := make([][]float32, len(tokens))
	for i := range rows {
		rows[i] = make([]float32, vocab)
		for j := range rows[i] {
			rows[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(i*vocab+j):]))
		}
	}
	return tokens, rows
}

// The pass over the window alone, token by token, is llama.cpp's: 36 tokens
// through a window of 4, so every layer drops keys.
func TestHostPassOverTheWindowIsLlamaCpps(t *testing.T) {
	set, err := gguf.OpenSet("testdata/window/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	tokens, want := reference(t, "window", m.Vocab)
	if len(tokens) <= 2*m.Window {
		t.Fatalf("%d tokens for a window of %d", len(tokens), m.Window)
	}
	cv := m.New()
	worst, span := 0.0, 0.0
	for i, tok := range tokens {
		got, err := cv.Next(tok)
		if err != nil {
			t.Fatal(err)
		}
		for j := range got {
			worst = math.Max(worst, math.Abs(float64(got[j]-want[i][j])))
			span = math.Max(span, math.Abs(float64(want[i][j])))
		}
		if a, b := argmax(got), argmax(want[i]); a != b {
			t.Errorf("token %d: the highest logit is %d, llama.cpp's %d", i, a, b)
		}
	}
	t.Logf("%d tokens: largest difference %.2g of logits within %.3g", len(tokens), worst, span)
	// llama.cpp's own logits move 1e-5 between one batch and a token at a time.
	if worst > 1e-4 {
		t.Fatalf("largest difference %.3g, over 1e-4", worst)
	}
}

func argmax(x []float32) int {
	at := 0
	for i, v := range x {
		if v > x[at] {
			at = i
		}
	}
	return at
}

func TestOpenHostRefusesThePartsNotWritten(t *testing.T) {
	set, _ := tiny(t)
	if _, err := OpenHost(set); err == nil || !strings.Contains(err.Error(), "not written") {
		t.Fatalf("the whole tiny model opened: %v", err)
	}
}
