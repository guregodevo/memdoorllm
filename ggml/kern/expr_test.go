package kern

import (
	"strings"
	"testing"
)

// The gated MLP's epilogue, silu(gate) * up: one statement a value, the
// sigmoid's input read once.
func TestTheGatedEpilogueCompiles(t *testing.T) {
	ep, err := CompileEpilogue(Mul(SiLU(Acc(0)), Acc(1)), 2)
	if err != nil {
		t.Fatal(err)
	}
	want := `static __device__ __forceinline__ float mdj_epilogue(const mdj_args & a, int r, int n, float acc0, float acc1) {
	const float v0 = acc0 / (1.0f + __expf(-acc0));
	const float v1 = v0 * acc1;
	return v1;
}
`
	if ep.Source != want {
		t.Fatalf("got\n%s\nwant\n%s", ep.Source, want)
	}
	if len(ep.Sides) != 0 {
		t.Fatalf("sides %v", ep.Sides)
	}
}

// A side input read twice is one load and one source slot; a residual and
// a score a slot are two.
func TestASideInputIsReadOnce(t *testing.T) {
	res := Side("residual")
	ep, err := CompileEpilogue(Add(Mul(Acc(0), SideTok("score")), Mul(res, res)), 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(ep.Source, "a.src[SIDE1]"); got != 1 {
		t.Fatalf("the residual is loaded %d times:\n%s", got, ep.Source)
	}
	if strings.Join(ep.Sides, ",") != "score,residual" {
		t.Fatalf("sides %v", ep.Sides)
	}
}

// An epilogue reading a weight the spec does not have is refused.
func TestAnEpilogueOfTooManyWeightsIsRefused(t *testing.T) {
	if _, err := CompileEpilogue(Acc(1), 1); err == nil {
		t.Fatal("Acc(1) of one weight compiled")
	}
}
