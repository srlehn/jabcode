//go:build !js

package detect

import (
	"testing"

	"github.com/srlehn/vulki"
)

// TestFinderLaneBindingsCompleteMonotonically holds the lane cache to the
// lifecycle one workspace actually sees: a materializing route takes lane zero
// before the lazy pipelines exist, then a resident batch reuses that lane. Were
// the bindings built only on the first acquisition, the batch would dispatch no
// decision at all, which is a silent wrong answer rather than a failure.
func TestFinderLaneBindingsCompleteMonotonically(t *testing.T) {
	const width, height = 192, 160
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close lane lifecycle device: %v", err)
		}
	})
	resident.mu.Lock()
	defer resident.mu.Unlock()

	// The materializing route's acquisition, before either lazy pipeline exists.
	lane, err := resident.leadLaneLocked()
	if err != nil {
		t.Fatalf("take the lead lane before the lazy pipelines: %v", err)
	}
	if lane.bindings == nil {
		t.Fatal("the lead lane was given no bindings at all")
	}
	if lane.bindings.fold == nil {
		t.Error("the fold set is not lazy and should have been built")
	}
	if lane.bindings.decision != nil {
		t.Fatal("the decision pipeline was compiled on the materializing route")
	}

	// Now the resident batch's prerequisites arrive on the same workspace.
	// Fold control first: it allocates the cursor the decision binds.
	if err := resident.ensureFinderFoldControlLocked(); err != nil {
		t.Fatalf("ensure the resident fold control: %v", err)
	}
	if err := resident.ensureFinderDecisionLocked(); err != nil {
		t.Fatalf("ensure the resident decision: %v", err)
	}
	again, err := resident.leadLaneLocked()
	if err != nil {
		t.Fatalf("take the lead lane after the lazy pipelines: %v", err)
	}
	if again != lane {
		t.Fatal("the second acquisition replaced the cached lane")
	}
	if again.bindings.decision == nil {
		t.Error("the decision set stayed nil after its kernel existed")
	}
	if again.bindings.foldControl == nil {
		t.Error("the fold control set stayed nil after its cursor existed")
	}
}
