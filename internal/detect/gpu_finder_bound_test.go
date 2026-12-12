//go:build !js

package detect

import "testing"

// TestGPUFinderFamilyPoolCoversCompleteLocate proves the pool's bound: every
// prepared pass folds its row candidates and each swept direction once, and no
// fold adds more entries than the finder list holds.
func TestGPUFinderFamilyPoolCoversCompleteLocate(t *testing.T) {
	if want := maxFinderPreparedPasses * (1 + gpuFinderDirectionalBatchMax) *
		(maxFinderPatterns - 1); gpuFinderFamilyPoolSlots != want {
		t.Fatalf("family pool slots = %d, want complete locate bound %d",
			gpuFinderFamilyPoolSlots, want)
	}
	if got := len(descreenSchedule(4, 4, 100)); got != maxFinderDescreenPasses {
		t.Fatalf("maximum descreen schedule has %d passes, bound says %d",
			got, maxFinderDescreenPasses)
	}
	if gpuFinderDirectionalBatchMax != finderScanDirectionCount {
		t.Fatalf("resident locate batch directions = %d, want column plus retries %d",
			gpuFinderDirectionalBatchMax, finderScanDirectionCount)
	}
}

func TestGPUFinderFoldCoversRowVerticalAssembly(t *testing.T) {
	want := gpuRowCompactCapacity + gpuFinderDirectionalCompactCapacity
	if gpuFinderFoldSlots < want {
		t.Fatalf("finder fold slots = %d, want at least row plus vertical bound %d",
			gpuFinderFoldSlots, want)
	}
	if gpuFinderFoldSlots&(gpuFinderFoldSlots-1) != 0 {
		t.Fatalf("finder fold slots = %d, want a power of two", gpuFinderFoldSlots)
	}
}
