//go:build !js

package detect

import (
	"strings"
	"testing"

	"github.com/srlehn/vulki"
)

// TestDirectionalBindingsHoldTheFamilyBoundary pins where one family's verdict
// may end another's sweep, which is a boundary with a decode on each side of
// it.
//
// The host completes both families' row processing, each with its own
// conditional vertical scan, and only then asks whether the leading family has
// settled. So the column pass answers to no other family: a quad the second
// family assembles from row and column evidence together has to survive a
// leading family that located on its rows alone. From the first retry
// direction onward the leading gate applies, because that is where the host's
// direction loop breaks - each family walks the whole frame itself, and a
// direction the leading family has already answered is not walked again.
func TestDirectionalBindingsHoldTheFamilyBoundary(t *testing.T) {
	row := &vulki.BindingSet{}
	retry := &vulki.BindingSet{}
	follower := &vulki.BindingSet{}
	resident := &gpuResidentBinarizer{
		finderDirectionalRowBindings:      row,
		finderDirectionalRetryBindings:    retry,
		finderDirectionalFollowerBindings: follower,
	}
	leading := gpuFinderResidentFamily{channel: currentFamilySeekChannel}
	following := gpuFinderResidentFamily{channel: bsiFamilySeekChannel, follows: true}
	cases := []struct {
		name   string
		family gpuFinderResidentFamily
		slot   int
		want   *vulki.BindingSet
	}{
		{"the leading family's column pass", leading, 0, row},
		{
			// The one that would silently cost decodes: a second family that
			// needs its column evidence to complete a quad.
			name:   "a following family's column pass is not gated",
			family: following,
			slot:   0,
			want:   row,
		},
		{"the leading family's first retry direction", leading, 1, retry},
		{"a following family's first retry direction", following, 1, follower},
		{
			name:   "a following family's last retry direction",
			family: following,
			slot:   gpuFinderDirectionalBatchMax - 1,
			want:   follower,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := resident.directionalBindingsFor(tc.family, tc.slot); got != tc.want {
				t.Errorf("slot %d bindings = %p, want %p", tc.slot, got, tc.want)
			}
		})
	}
}

// TestRetryControlSeparatesPreparationFromTraversal reads the two rules out of
// the retry control that keep one family from spending another's passes.
//
// Preparation is shared and its demand is the union, because a pass either
// family still wants has to be prepared for both. The traversal gate is not:
// it is written by each family's own decision and parked with the rest of that
// family's state, so nothing here may write it. A shader that wrote the union
// into it would put a family that had already settled back through the scan,
// the chain and the fold for the other family's benefit, and then credit it
// with the pass - which is a wrong coverage verdict as well as wasted work.
func TestRetryControlSeparatesPreparationFromTraversal(t *testing.T) {
	source := finderRetryControlWGSL
	if !strings.Contains(source, "preparation_demanded()") {
		t.Fatal("the retry control no longer derives preparation from both families")
	}
	for _, stage := range []string{"fn select_average", "fn select_pitch"} {
		body := wgslFunctionBody(t, source, stage)
		if !strings.Contains(body, "let active = preparation_demanded();") {
			t.Errorf("%s does not prepare on the union of both families' demands", stage)
		}
		if strings.Contains(body, "pass_indirect[") {
			t.Errorf("%s writes a family's own traversal gate", stage)
		}
	}
	admission := wgslFunctionBody(t, source, "fn capture_pass_result")
	if !strings.Contains(admission, "pass_indirect[0] == 0u") {
		t.Error("admission does not require the family's own traversal gate")
	}
	if !strings.Contains(admission, "BIN_RETRY_DEMANDED") {
		t.Error("admission does not distinguish a demanded pass from a prepared one")
	}
	// The schedule gates preparation too, and for the same reason must not
	// reach a family's traversal.
	if strings.Contains(
		wgslFunctionBody(t, pitchScheduleWGSL, "fn select_retry"), "pass_indirect[",
	) {
		t.Error("the pitch schedule writes a family's own traversal gate")
	}
}

// wgslFunctionBody returns one WGSL function's source, from its declaration to
// the closing brace in the first column.
func wgslFunctionBody(t *testing.T, source, declaration string) string {
	t.Helper()
	at := strings.Index(source, declaration)
	if at < 0 {
		t.Fatalf("WGSL function %q is absent", declaration)
	}
	rest := source[at:]
	end := strings.Index(rest, "\n}\n")
	if end < 0 {
		t.Fatalf("WGSL function %q has no end", declaration)
	}
	return rest[:end]
}
