//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUSecondFamilyUnfinishedTreeLeavesFamilyUnjudged holds the host to what
// a shared secondary queue can and cannot prove. A root the queue never reached
// after an earlier tree failed late, or one whose tree the result pool held by
// an earlier complete candidate cut off, is a candidate nobody judged: it
// could carry a conflicting message, so no winner may be taken from the batch.
// A root that docks nothing needs no queue and takes part as complete.
func TestGPUSecondFamilyUnfinishedTreeLeavesFamilyUnjudged(t *testing.T) {
	for _, tc := range []struct {
		name          string
		firstDocked   uint32
		firstState    uint32
		firstComplete bool
		docked        uint32
		state         uint32
		weighed       bool
		complete      bool
	}{
		{
			"an unreached root docking a secondary after a late failure",
			0x1, gpuSecondaryStateFailed, false,
			0x1, gpuSecondaryStateUnavailable, false, false,
		},
		{
			"an unreached root docking nothing after a late failure",
			0x1, gpuSecondaryStateFailed, false,
			0, gpuSecondaryStateUnavailable, true, true,
		},
		{
			"a root the pool cut off after a complete candidate",
			0, gpuSecondaryStateComplete, true,
			0x1, gpuSecondaryStateExhausted, false, false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := make([]byte, gpuPrimaryResultBatchBytes)
			put := func(index int, value uint32) {
				binary.LittleEndian.PutUint32(out[index*4:], value)
			}
			root := func(geometry int, docked, state uint32) {
				slot := gpuPrimaryResultFamilySlots + geometry*gpuSecondaryRootStride
				base := slot * gpuPrimaryResultWords
				put(base, gpuPrimaryResultMagic)
				put(base+1, gpuPrimaryResultVersion)
				put(base+gpuPrimaryResultMetaStatus, gpuMetadataStatusOK)
				put(base+gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
				put(base+gpuPrimaryResultNC, 2)
				put(base+gpuPrimaryResultColors, 8)
				put(base+gpuPrimaryResultVersionX, 1)
				put(base+gpuPrimaryResultVersionY, 1)
				put(base+gpuPrimaryResultECLX, 3)
				put(base+gpuPrimaryResultECLY, 7)
				put(base+gpuPrimaryResultPaletteLen, 8*2*3)
				put(base+gpuPrimaryResultNetBits, 3)
				put(base+gpuPrimaryResultPayload, 5)
				put(base+gpuPrimaryResultSideX, 21)
				put(base+gpuPrimaryResultSideY, 21)
				put(base+gpuPrimaryResultProfile, gpuMetadataProfile(wire.BSI))
				put(base+gpuPrimaryResultSlot, uint32(slot))
				put(base+gpuPrimaryResultGeometry, uint32(geometry))
				put(base+gpuPrimaryResultDockedPosition, docked)
				put(base+gpuPrimaryResultSecondaryState, state)
				for pattern := range 4 {
					at := base + gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
					put(at, uint32(pattern))
					put(at+2, math.Float32bits(float32(10+pattern)))
					put(at+3, math.Float32bits(float32(20+pattern)))
					put(at+4, math.Float32bits(3))
					put(at+5, 1)
				}
			}
			root(0, tc.firstDocked, tc.firstState)
			root(1, tc.docked, tc.state)

			section := gpuPrimaryResultBSIStatus
			put(section+gpuFinderDecisionHave, 1)
			put(section+gpuFinderDecisionConsistent, 1)
			put(section+gpuFinderDecisionDiagnostic,
				gpuFinderDiagnosticGeometrySeen|gpuFinderDiagnosticGeometryValid|
					1<<gpuFinderDiagnosticAdmittedShift|1<<gpuFinderDiagnosticLocatedShift)
			for pattern := range 4 {
				at := section + gpuFinderDecisionPatterns + pattern*gpuFinderFoldPatternWords
				put(at, uint32(pattern))
				put(at+2, math.Float32bits(float32(10+pattern)))
				put(at+3, math.Float32bits(float32(20+pattern)))
				put(at+4, math.Float32bits(3))
				put(at+5, 1)
			}

			family, err := gpuPrimaryBatchSecondFamily(out, []wire.Variant{wire.BSI})
			if err != nil {
				t.Fatal(err)
			}
			if len(family.Attempts) != 2 {
				t.Fatalf("attempts = %d, want 2", len(family.Attempts))
			}
			if family.Weighed != tc.weighed {
				t.Errorf("family weighed = %v, want %v", family.Weighed, tc.weighed)
			}
			if got := family.Attempts[0].Result.SecondariesComplete; got != tc.firstComplete {
				t.Errorf("first root complete = %v, want %v", got, tc.firstComplete)
			}
			if got := family.Attempts[1].Result.SecondariesComplete; got != tc.complete {
				t.Errorf("second root complete = %v, want %v", got, tc.complete)
			}
		})
	}
}
