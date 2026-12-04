//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUSecondFamilyUnfinishedTreeLeavesFamilyUnjudged holds the host to what
// a shared secondary queue that ran out can and cannot prove. Here the first
// geometry's tree failed late and the queue never reached the second root. A
// second root that docks secondaries is a candidate nobody judged, so no
// winner may be taken from the batch; one that docks nothing needs no queue and
// takes part as a complete candidate.
func TestGPUSecondFamilyUnfinishedTreeLeavesFamilyUnjudged(t *testing.T) {
	for _, tc := range []struct {
		name     string
		docked   uint32
		weighed  bool
		complete bool
	}{
		{"an unreached root docking a secondary", 0x1, false, false},
		{"an unreached root docking nothing", 0, true, true},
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
			root(0, 0x1, gpuSecondaryStateFailed)
			root(1, tc.docked, gpuSecondaryStateUnavailable)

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
			if family.Attempts[0].Result.SecondariesComplete {
				t.Error("the root whose tree failed reports a complete tree")
			}
			if got := family.Attempts[1].Result.SecondariesComplete; got != tc.complete {
				t.Errorf("unreached root complete = %v, want %v", got, tc.complete)
			}
		})
	}
}
