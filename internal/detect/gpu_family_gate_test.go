//go:build !js

package detect

import (
	"strings"
	"testing"

	"github.com/srlehn/vulki"
)

// TestDirectionalSweepsAnswerOnlyTheirOwnFamily pins the seam where coverage
// and work have to agree.
//
// The batch weighs each family as the read may have to ask for it: on its own,
// because the read falls back to the second family whenever the first locates a
// quad that then fails metadata or payload. A family whose directions were cut
// short by its partner has not been searched - and since admission asks only
// about that family's own gate, the cut-short passes would still count as
// covered, the family would read as weighed, and its fallback would be removed
// without it ever having run. So no sweep answers to another family's gate.
//
// The slot split that remains is within one family: slot zero is its column
// pass, gated by its own row decision, and every later slot is a retry
// direction, gated by its own retained decision.
func TestDirectionalSweepsAnswerOnlyTheirOwnFamily(t *testing.T) {
	row := &vulki.BindingSet{}
	retry := &vulki.BindingSet{}
	scan := &gpuFinderScanStage{row: row, retry: retry}
	lane := &gpuFinderLane{bindings: &gpuFinderLaneBindings{
		chainControlRow:   row,
		chainControlRetry: retry,
	}}
	cases := []struct {
		name string
		slot int
		want *vulki.BindingSet
	}{
		{"the column pass", 0, row},
		{"the first retry direction", 1, retry},
		{"the last retry direction", gpuFinderDirectionalBatchMax - 1, retry},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := scan.bindingsFor(tc.slot); got != tc.want {
				t.Errorf("slot %d scan control = %p, want %p", tc.slot, got, tc.want)
			}
			if got := lane.bindings.chainControlFor(tc.slot); got != tc.want {
				t.Errorf("slot %d chain control = %p, want %p", tc.slot, got, tc.want)
			}
		})
	}
	// The chain control declares one gate and no way to reach another's, which
	// is what makes the rule structural rather than a convention a later change
	// could quietly drop. The scan control does read both, and must: the channel
	// mask is the union, and a direction neither family wants is not swept.
	if strings.Contains(finderChainControlWGSL, "gate_b") ||
		strings.Count(finderChainControlWGSL, "> gate:") != 1 {
		t.Error("the chain control does not read exactly its own lane's gate")
	}
	if !strings.Contains(finderScanControlWGSL, "gate_a") ||
		!strings.Contains(finderScanControlWGSL, "gate_b") {
		t.Error("the scan control cannot take the union of both families' demand")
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
