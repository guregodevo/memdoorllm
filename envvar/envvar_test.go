package envvar

import "testing"

func TestTheNewNameWinsOverTheOldOne(t *testing.T) {
	t.Setenv("JANIS_TEST_KNOB", "old")
	t.Setenv("MEMDOORLLM_TEST_KNOB", "new")
	if got := Getenv("MEMDOORLLM_TEST_KNOB"); got != "new" {
		t.Fatalf("got %q, want new", got)
	}
}

func TestTheOldNameStillWorks(t *testing.T) {
	t.Setenv("JANIS_TEST_KNOB", "old")
	t.Setenv("MEMDOORLLM_TEST_KNOB", "")
	if got := Getenv("MEMDOORLLM_TEST_KNOB"); got != "old" {
		t.Fatalf("got %q, want old", got)
	}
	if v, ok := Lookup("MEMDOORLLM_TEST_KNOB"); !ok || v != "old" {
		t.Fatalf("Lookup got %q, %v", v, ok)
	}
}

func TestAPlainNameIsReadAsIs(t *testing.T) {
	t.Setenv("PLAIN_TEST_KNOB", "x")
	if got := Getenv("PLAIN_TEST_KNOB"); got != "x" {
		t.Fatalf("got %q, want x", got)
	}
}
