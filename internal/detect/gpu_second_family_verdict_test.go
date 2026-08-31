//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"encoding/binary"
	"math"
	"reflect"
	"testing"
)

// secondFamilySection builds a fixed result batch carrying one second-family
// decision, so the verdict can be exercised without a device.
func secondFamilySection(
	have, consistent, declined, diagnostic uint32,
) []byte {
	out := make([]byte, gpuPrimaryResultBatchBytes)
	section := out[gpuPrimaryResultBSIStatus*4:]
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(section[index*4:], value)
	}
	put(gpuFinderDecisionHave, have)
	put(gpuFinderDecisionConsistent, consistent)
	put(gpuFinderDecisionDeclined, declined)
	put(gpuFinderDecisionDiagnostic, diagnostic)
	if have != 0 {
		for pattern := range 4 {
			base := gpuFinderDecisionPatterns + pattern*gpuFinderFoldPatternWords
			put(base, uint32(pattern))
			put(base+2, math.Float32bits(float32(10+pattern*40)))
			put(base+3, math.Float32bits(10))
			put(base+4, math.Float32bits(4))
			put(base+5, 1)
		}
	}
	return out
}

// TestSecondFamilyVerdictIsItsOwn holds the second family's coverage verdict to
// the same standard as the current family's, and to nothing the current family
// did. The batch weighs both in one command graph over one workspace, so the
// failure this excludes is the second family inheriting a verdict: a decline or
// a graph it did not cover has to read as unweighed, because the caller drops
// the family from the level's own locate on the strength of it, and a family
// dropped on incomplete evidence is a decoder family silently lost.
func TestSecondFamilyVerdictIsItsOwn(t *testing.T) {
	const every = uint32(gpuFinderDiagnosticPassSet)
	admitted := func(passes uint32) uint32 {
		return passes << gpuFinderDiagnosticAdmittedShift
	}
	cases := []struct {
		name        string
		have        uint32
		consistent  uint32
		declined    uint32
		diagnostic  uint32
		wantWeighed bool
	}{
		{
			name:        "every prepared pass weighed with nothing found",
			diagnostic:  admitted(every),
			wantWeighed: true,
		},
		{
			name:        "a consistent quad stops its own traversal",
			have:        1,
			consistent:  1,
			diagnostic:  admitted(1),
			wantWeighed: true,
		},
		{
			name:        "part of the graph is not a verdict",
			diagnostic:  admitted(every >> 1),
			wantWeighed: false,
		},
		{
			name:        "the first pass alone is not a verdict",
			diagnostic:  admitted(1),
			wantWeighed: false,
		},
		{
			name:        "nothing weighed at all",
			wantWeighed: false,
		},
		{
			// An invalid or deferred assembly is missing evidence, so the
			// family keeps its fallback however much of the graph ran.
			name:        "a decline outranks a complete graph",
			declined:    gpuFinderDeclineAssemblyDeferred,
			diagnostic:  admitted(every),
			wantWeighed: false,
		},
		{
			name:        "a decline outranks a quad",
			have:        1,
			consistent:  1,
			declined:    gpuFinderDeclineFamilyPoolDropped,
			diagnostic:  admitted(1),
			wantWeighed: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			family, err := gpuPrimaryBatchSecondFamily(
				secondFamilySection(tc.have, tc.consistent, tc.declined, tc.diagnostic),
				nil,
			)
			if err != nil {
				t.Fatalf("read the second family section: %v", err)
			}
			if family.Weighed != tc.wantWeighed {
				t.Errorf("weighed = %v, want %v (admitted %#x, declined %#x)",
					family.Weighed, tc.wantWeighed, family.Admitted, family.Declined)
			}
			if family.Have != (tc.have != 0) {
				t.Errorf("have = %v, want %v", family.Have, tc.have != 0)
			}
		})
	}
}

// TestSecondFamilySectionIgnoresTheCurrentFamilyStatus holds the two sections
// of one batch apart. They are adjacent words in a single transfer, so a reader
// that drifted by one section would answer for the wrong family without any
// symptom but a wrong decode.
func TestSecondFamilySectionIgnoresTheCurrentFamilyStatus(t *testing.T) {
	const every = uint32(gpuFinderDiagnosticPassSet)
	out := secondFamilySection(0, 0, 0, every<<gpuFinderDiagnosticAdmittedShift)
	before, err := gpuPrimaryBatchSecondFamily(out, nil)
	if err != nil {
		t.Fatalf("read the second family section: %v", err)
	}
	if !before.Weighed || before.Have {
		t.Fatalf("second family = %+v, want weighed with nothing found", before)
	}
	// Fill the current family's status with a located, declined, inconsistent
	// state. None of it is the second family's.
	status := out[gpuPrimaryResultBatchStatus*4:]
	for word := range gpuPrimaryBatchStateWords {
		binary.LittleEndian.PutUint32(status[word*4:], 1)
	}
	after, err := gpuPrimaryBatchSecondFamily(out, nil)
	if err != nil {
		t.Fatalf("read the second family section again: %v", err)
	}
	if !reflect.DeepEqual(after, before) {
		t.Errorf("second family moved with the current family's status: %+v, was %+v",
			after, before)
	}
}
