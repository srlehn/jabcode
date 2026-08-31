//go:build !js

package detect

import (
	"strings"
	"testing"

	"github.com/srlehn/vulki"
)

// laneWithDistinctBuffers builds a lane whose every writable buffer is its own
// allocation. The check compares identity, so distinct pointers suffice and no
// device is needed. A field added and not set here arrives nil, which
// finderLaneAliases reports by name.
func laneWithDistinctBuffers() *gpuFinderLane {
	lane := &gpuFinderLane{}
	for _, into := range []**vulki.Buffer{
		&lane.familySelect, &lane.decision, &lane.decisionIndirect,
		&lane.rowIndirect, &lane.foldCursor,
		&lane.familyPool, &lane.familyPoolRecord,
		&lane.contextualGroups, &lane.contextualGroupsRecord,
		&lane.contextualPool, &lane.contextualPoolRecord, &lane.cornerRecord,
		&lane.foldParams, &lane.assemblyParams, &lane.cornerParams,
		&lane.familyPoolParams, &lane.groupParams, &lane.contextualParams,
		&lane.foldCandidates, &lane.foldPatterns, &lane.foldRecord,
		&lane.foldSelection, &lane.foldWeak, &lane.assemblyRecord,
		&lane.chainParams, &lane.chainArgs, &lane.chainOutcomes,
		&lane.chainSummary, &lane.batchOutcomes, &lane.batchSummary,
	} {
		*into = &vulki.Buffer{}
	}
	return lane
}

// aliasWritable points one named writable buffer of a lane at another's, which
// is the aliasing the check has to catch. It rebuilds the lane from the audit
// rather than assigning through a second field list.
func aliasWritable(
	t *testing.T, lane *gpuFinderLane, name string, buffer *vulki.Buffer,
) *gpuFinderLane {
	t.Helper()
	swapped := *lane
	for field, into := range map[string]**vulki.Buffer{
		"familySelect": &swapped.familySelect, "decision": &swapped.decision,
		"decisionIndirect":       &swapped.decisionIndirect,
		"rowIndirect":            &swapped.rowIndirect,
		"foldCursor":             &swapped.foldCursor,
		"familyPool":             &swapped.familyPool,
		"familyPoolRecord":       &swapped.familyPoolRecord,
		"contextualGroups":       &swapped.contextualGroups,
		"contextualGroupsRecord": &swapped.contextualGroupsRecord,
		"contextualPool":         &swapped.contextualPool,
		"contextualPoolRecord":   &swapped.contextualPoolRecord,
		"cornerRecord":           &swapped.cornerRecord,
		"foldParams":             &swapped.foldParams,
		"assemblyParams":         &swapped.assemblyParams,
		"cornerParams":           &swapped.cornerParams,
		"familyPoolParams":       &swapped.familyPoolParams,
		"groupParams":            &swapped.groupParams,
		"contextualParams":       &swapped.contextualParams,
		"foldCandidates":         &swapped.foldCandidates,
		"foldPatterns":           &swapped.foldPatterns,
		"foldRecord":             &swapped.foldRecord,
		"foldSelection":          &swapped.foldSelection,
		"foldWeak":               &swapped.foldWeak,
		"assemblyRecord":         &swapped.assemblyRecord,
		"chainParams":            &swapped.chainParams,
		"chainArgs":              &swapped.chainArgs,
		"chainOutcomes":          &swapped.chainOutcomes,
		"chainSummary":           &swapped.chainSummary,
		"batchOutcomes":          &swapped.batchOutcomes,
		"batchSummary":           &swapped.batchSummary,
	} {
		if field == name {
			*into = buffer
			return &swapped
		}
	}
	t.Fatalf("writable buffer %q has no field here; classify it", name)
	return nil
}

// TestFinderLanesWriteNothingInCommon is the executable form of the lane audit.
// The failure it guards is not a wrong algorithm but an omission: a field added
// to gpuFinderLane and left pointing at the workspace for both lanes.
func TestFinderLanesWriteNothingInCommon(t *testing.T) {
	t.Run("distinct lanes pass", func(t *testing.T) {
		if err := finderLaneAliases(
			laneWithDistinctBuffers(), laneWithDistinctBuffers(),
		); err != nil {
			t.Errorf("two independently allocated lanes reported an alias: %v", err)
		}
	})
	t.Run("a nil lane is skipped", func(t *testing.T) {
		if err := finderLaneAliases(laneWithDistinctBuffers(), nil); err != nil {
			t.Errorf("an absent second lane reported an alias: %v", err)
		}
	})
	t.Run("an unallocated buffer fails", func(t *testing.T) {
		lane := laneWithDistinctBuffers()
		lane.cornerRecord = nil
		err := finderLaneAliases(lane)
		if err == nil || !strings.Contains(err.Error(), "cornerRecord") {
			t.Errorf("a lane missing its corner record reported %v", err)
		}
	})
	// Every writable field, one at a time, so the check cannot pass by covering
	// only the buffers somebody thought to test.
	t.Run("every shared buffer fails", func(t *testing.T) {
		first := laneWithDistinctBuffers()
		names := first.writable()
		if len(names) == 0 {
			t.Fatal("the lane audit classified no buffers at all")
		}
		for name, shared := range names {
			second := aliasWritable(t, laneWithDistinctBuffers(), name, shared)
			err := finderLaneAliases(first, second)
			if err == nil || !strings.Contains(err.Error(), name) {
				t.Errorf("lanes sharing one %s reported %v", name, err)
			}
		}
	})
	// Holding the list to the declared fields is what makes it impossible to
	// add a lane buffer no check ever looks at.
	t.Run("classification is exhaustive", func(t *testing.T) {
		classified := (&gpuFinderLane{}).writable()
		for field, lanelocal := range finderLaneWritableFields() {
			_, audited := classified[field]
			switch {
			case lanelocal && !audited:
				t.Errorf("lane buffer %s is neither audited nor tagged shared", field)
			case !lanelocal && audited:
				t.Errorf("lane buffer %s is tagged shared but audited as lane-local", field)
			}
		}
	})
}

// TestFinderLaneManifestRejectsAnotherLanesState is the check the alias audit
// cannot make. The assembly is where it mattered: it bound the workspace's
// parameters and candidates while its lane's fold control configured the
// lane's, so lane one would have filled lane zero's candidates.
func TestFinderLaneManifestRejectsAnotherLanesState(t *testing.T) {
	first := laneWithDistinctBuffers()
	second := laneWithDistinctBuffers()
	outcomes, counts := &vulki.Buffer{}, &vulki.Buffer{}
	shared := []*vulki.Buffer{outcomes, counts}
	sources := func(lane *gpuFinderLane) []*vulki.Buffer {
		return []*vulki.Buffer{
			lane.assemblyParams, outcomes, lane.foldCandidates,
			lane.foldParams, lane.assemblyRecord, counts,
		}
	}
	t.Run("a lane's own state passes", func(t *testing.T) {
		if err := finderLaneManifest(
			second, "assembly", shared, sources(second)...,
		); err != nil {
			t.Errorf("a lane's own assembly sources were refused: %v", err)
		}
	})
	t.Run("a shared input passes", func(t *testing.T) {
		if err := finderLaneManifest(
			second, "assembly", shared, outcomes, counts,
		); err != nil {
			t.Errorf("the declared shared inputs were refused: %v", err)
		}
	})
	t.Run("an undeclared buffer fails", func(t *testing.T) {
		if err := finderLaneManifest(
			second, "assembly", nil, outcomes,
		); err == nil {
			t.Error("an undeclared shared input was accepted")
		}
	})
	// One substitution at a time, so the check cannot pass by catching only the
	// buffer somebody happened to try.
	t.Run("another lane's state fails", func(t *testing.T) {
		for index, borrowed := range sources(first) {
			if borrowed == outcomes || borrowed == counts {
				continue
			}
			swapped := sources(second)
			swapped[index] = borrowed
			if err := finderLaneManifest(
				second, "assembly", shared, swapped...,
			); err == nil {
				t.Errorf("binding %d took the other lane's buffer and was accepted", index)
			}
		}
	})
}
