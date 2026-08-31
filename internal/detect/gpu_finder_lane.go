//go:build !js

package detect

import (
	"fmt"
	"reflect"

	"github.com/srlehn/vulki"
)

// gpuFinderLane is one finder family's private traversal state.
//
// The stage-major recording dispatches both families between one pair of
// barriers, and dispatches that may overlap cannot share anything they write.
// Only the prepared image and the packed masks stay shared, read-only by then.
// This replaces a park area and a pair of copies per pass, which imposed an
// order whatever the buffers underneath them were.
type gpuFinderLane struct {
	// familySelect is where this lane's control kernels read the seek channel
	// and verdict rule. Per lane because both lanes' kernels are eligible at
	// once and one copy would answer the wrong one.
	// slot is this lane's fixed index. Descriptor entry, bound gate, record
	// region, chain control and result section are all keyed on it, so a locate
	// that runs one lane cannot hand that lane another's gate by being compacted
	// into position zero.
	slot         int
	family       gpuFinderResidentFamily
	familySelect *vulki.Buffer

	// The accumulation carried across prepared passes. The direction cursor is
	// deliberately absent: it allocates the direction slot, and a combined scan
	// gives both families one basis and one slot.
	decision         *vulki.Buffer
	decisionIndirect *vulki.Buffer
	rowIndirect      *vulki.Buffer
	foldCursor       *vulki.Buffer

	familyPool             *vulki.Buffer
	familyPoolRecord       *vulki.Buffer
	contextualGroups       *vulki.Buffer
	contextualGroupsRecord *vulki.Buffer
	contextualPool         *vulki.Buffer
	contextualPoolRecord   *vulki.Buffer
	cornerRecord           *vulki.Buffer

	// Written during recording like everything else, and two carry values that
	// differ by family: the assembly block holds the source-verdict rule, the
	// fold block the pass and contextual types asked of this family.
	foldParams       *vulki.Buffer
	assemblyParams   *vulki.Buffer
	cornerParams     *vulki.Buffer
	familyPoolParams *vulki.Buffer
	groupParams      *vulki.Buffer
	contextualParams *vulki.Buffer

	foldCandidates *vulki.Buffer
	foldPatterns   *vulki.Buffer
	foldRecord     *vulki.Buffer
	foldSelection  *vulki.Buffer
	foldWeak       *vulki.Buffer
	assemblyRecord *vulki.Buffer

	// This family's half of the directional sweep: the chain's configuration and
	// indirect dims, what it writes, and the per-direction regions the batched
	// retry preserves. The scan they read from is shared; everything downstream
	// of it is not.
	chainParams   *vulki.Buffer
	chainArgs     *vulki.Buffer
	chainOutcomes *vulki.Buffer
	chainSummary  *vulki.Buffer
	batchOutcomes *vulki.Buffer
	batchSummary  *vulki.Buffer

	bindings *gpuFinderLaneBindings

	// owned is what this lane allocated and so what it closes. Lane zero borrows
	// the workspace, so a single-family locate allocates nothing extra.
	owned []*vulki.Buffer
}

// writable names every buffer this lane's recording writes, keyed by field name
// so finderLaneWritableFields can hold the list to the struct.
//
// familySelect counts even though no kernel writes it: the recording fills it,
// and a fill between two eligible dispatches would make one lane's control
// kernels read the other's channel.
func (lane *gpuFinderLane) writable() map[string]*vulki.Buffer {
	return map[string]*vulki.Buffer{
		"familySelect":           lane.familySelect,
		"decision":               lane.decision,
		"decisionIndirect":       lane.decisionIndirect,
		"rowIndirect":            lane.rowIndirect,
		"foldCursor":             lane.foldCursor,
		"familyPool":             lane.familyPool,
		"familyPoolRecord":       lane.familyPoolRecord,
		"contextualGroups":       lane.contextualGroups,
		"contextualGroupsRecord": lane.contextualGroupsRecord,
		"contextualPool":         lane.contextualPool,
		"contextualPoolRecord":   lane.contextualPoolRecord,
		"cornerRecord":           lane.cornerRecord,
		"foldParams":             lane.foldParams,
		"assemblyParams":         lane.assemblyParams,
		"cornerParams":           lane.cornerParams,
		"familyPoolParams":       lane.familyPoolParams,
		"groupParams":            lane.groupParams,
		"contextualParams":       lane.contextualParams,
		"foldCandidates":         lane.foldCandidates,
		"foldPatterns":           lane.foldPatterns,
		"foldRecord":             lane.foldRecord,
		"foldSelection":          lane.foldSelection,
		"foldWeak":               lane.foldWeak,
		"assemblyRecord":         lane.assemblyRecord,
		"chainParams":            lane.chainParams,
		"chainArgs":              lane.chainArgs,
		"chainOutcomes":          lane.chainOutcomes,
		"chainSummary":           lane.chainSummary,
		"batchOutcomes":          lane.batchOutcomes,
		"batchSummary":           lane.batchSummary,
	}
}

// finderLaneWritableFields names every buffer field the lane declares, marking
// the deliberately shared ones false. Reading the type rather than the values
// avoids the unexported-field access reflection cannot do.
func finderLaneWritableFields() map[string]bool {
	fields := reflect.TypeFor[gpuFinderLane]()
	declared := make(map[string]bool, fields.NumField())
	for index := range fields.NumField() {
		field := fields.Field(index)
		if field.Type != reflect.TypeFor[*vulki.Buffer]() {
			continue
		}
		declared[field.Name] = field.Tag.Get("lane") != "shared"
	}
	return declared
}

// finderLaneAliases reports any buffer two active lanes write in common, and
// any a lane left unallocated. An alias is two kernels writing one buffer with
// no ordering between them, which corrupts both families rather than slowing
// one.
func finderLaneAliases(lanes ...*gpuFinderLane) error {
	seen := make(map[*vulki.Buffer]int)
	for index, lane := range lanes {
		if lane == nil {
			continue
		}
		for what, buffer := range lane.writable() {
			if buffer == nil {
				return fmt.Errorf(
					"jabcode: resident GPU finder lane %d has no %s", index, what,
				)
			}
			if owner, ok := seen[buffer]; ok {
				return fmt.Errorf(
					"jabcode: resident GPU finder lanes %d and %d share one %s",
					owner, index, what,
				)
			}
			seen[buffer] = index
		}
	}
	return nil
}

// leadFinderLane borrows the resident workspace's own finder buffers, so the
// common single-family locate allocates no lane state at all.
func (resident *gpuResidentBinarizer) leadFinderLane(
	family gpuFinderResidentFamily,
) *gpuFinderLane {
	return &gpuFinderLane{
		family:                 family,
		familySelect:           resident.finderFamilySelect,
		decision:               resident.finderDecision,
		decisionIndirect:       resident.finderDecisionIndirect,
		rowIndirect:            resident.finderRowIndirect,
		foldCursor:             resident.finderFoldCursor,
		familyPool:             resident.familyPool,
		familyPoolRecord:       resident.familyPoolRecord,
		contextualGroups:       resident.contextualGroups,
		contextualGroupsRecord: resident.contextualGroupsRecord,
		contextualPool:         resident.contextualPool,
		contextualPoolRecord:   resident.contextualPoolRecord,
		cornerRecord:           resident.cornerRecord,
		foldParams:             resident.foldParams,
		assemblyParams:         resident.assemblyParams,
		cornerParams:           resident.cornerParams,
		familyPoolParams:       resident.familyPoolParams,
		groupParams:            resident.groupParams,
		contextualParams:       resident.contextualParams,
		foldCandidates:         resident.foldCandidates,
		foldPatterns:           resident.foldPatterns,
		foldRecord:             resident.foldRecord,
		foldSelection:          resident.foldSelection,
		foldWeak:               resident.foldWeak,
		assemblyRecord:         resident.assemblyRecord,
		chainParams:            binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirChainParams }),
		chainArgs:              binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirArgs }),
		chainOutcomes:          binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirChainOutcomes }),
		chainSummary:           binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirSummary }),
		batchOutcomes:          binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirBatchOutcomes }),
		batchSummary:           binarizerBuffer(resident, func(b *gpuBinarizer) *vulki.Buffer { return b.dirBatchSummary }),
	}
}

// binarizerBuffer reads one of the binarizer's directional buffers, which the
// lead lane borrows and which are allocated lazily with the sweep.
func binarizerBuffer(
	resident *gpuResidentBinarizer, pick func(*gpuBinarizer) *vulki.Buffer,
) *vulki.Buffer {
	if resident.binarizer == nil {
		return nil
	}
	return pick(resident.binarizer)
}

// reborrowFinderLane refreshes a borrowing lane's view of the workspace.
//
// leadFinderLane snapshots the buffers, and the fold and direction cursors are
// created lazily, so a lane taken before they exist would hold nil for the life
// of the workspace. A lane that owns its buffers has nothing to re-borrow.
func (resident *gpuResidentBinarizer) reborrowFinderLane(lane *gpuFinderLane) {
	if lane == nil || len(lane.owned) > 0 {
		return
	}
	family, bindings, slot := lane.family, lane.bindings, lane.slot
	*lane = *resident.leadFinderLane(family)
	lane.bindings = bindings
	lane.slot = slot
}

// newFinderLane allocates a second family's traversal state. The sizes match
// the workspace's own: both lanes run the same kernels.
func (resident *gpuResidentBinarizer) newFinderLane(
	family gpuFinderResidentFamily,
) (*gpuFinderLane, error) {
	lane := &gpuFinderLane{family: family}
	for _, want := range []struct {
		into *(*vulki.Buffer)
		size uint64
		what string
	}{
		{&lane.familySelect, gpuFinderFamilySelectWords * 4, "family select"},
		{&lane.decision, gpuFinderDecisionWords * 4, "decision"},
		{&lane.decisionIndirect, gpuFinderDecisionIndirectWords * 4, "decision control"},
		{&lane.rowIndirect, gpuFinderDecisionIndirectWords * 4, "row decision control"},
		{&lane.foldCursor, 4, "fold cursor"},
		{
			&lane.familyPool,
			gpuFinderFamilyPoolSlots * gpuFinderFoldPatternWords * 4, "family pool",
		},
		{&lane.familyPoolRecord, gpuFinderPoolWords * 4, "family pool record"},
		{
			&lane.contextualGroups,
			maxContextualFinderSeeds * gpuFinderFoldPatternWords * 4, "seed groups",
		},
		{&lane.contextualGroupsRecord, gpuFinderPoolWords * 4, "seed group record"},
		{
			&lane.contextualPool,
			maxContextualFinderCandidates * gpuFinderFoldPatternWords * 4,
			"contextual pool",
		},
		{&lane.contextualPoolRecord, gpuFinderPoolWords * 4, "contextual pool record"},
		{&lane.cornerRecord, gpuFinderCornerWords * 4, "corner record"},
		{&lane.foldParams, gpuFinderFoldParamWords * 4, "fold parameters"},
		{&lane.assemblyParams, gpuFinderAssemblyParamWords * 4, "assembly parameters"},
		{&lane.cornerParams, gpuFinderCornerParamWords * 4, "corner parameters"},
		{&lane.familyPoolParams, gpuFinderPoolParamWords * 4, "family pool parameters"},
		{&lane.groupParams, gpuFinderPoolParamWords * 4, "seed group parameters"},
		{&lane.contextualParams, gpuFinderPoolParamWords * 4, "contextual parameters"},
		{
			&lane.foldCandidates,
			gpuFinderFoldSlots * gpuFinderFoldCandidateWords * 4, "fold candidates",
		},
		{
			&lane.foldPatterns,
			maxFinderPatterns * gpuFinderFoldPatternWords * 4, "fold patterns",
		},
		{&lane.foldRecord, gpuFinderFoldRecordWords * 4, "fold record"},
		{&lane.foldSelection, gpuFinderSelectWords * 4, "selection"},
		{
			&lane.foldWeak,
			maxContextualFinderSeeds * gpuFinderFoldPatternWords * 4, "weak seeds",
		},
		{&lane.assemblyRecord, gpuFinderAssemblyRecordWords * 4, "assembly record"},
		{&lane.chainParams, gpuFinderDirectionalChainParamsBytes, "chain parameters"},
		{&lane.chainArgs, gpuFinderDirectionalArgsBytes, "chain arguments"},
		{&lane.chainOutcomes, gpuFinderDirectionalOutcomeBytes, "chain outcomes"},
		{&lane.chainSummary, gpuFinderDirectionalSummaryBytes, "chain summary"},
		{
			&lane.batchOutcomes,
			gpuFinderDirectionalBatchMax * gpuFinderDirectionalOutcomeBytes,
			"retained direction outcomes",
		},
		{
			&lane.batchSummary,
			gpuFinderDirectionalBatchMax * gpuFinderDirectionalSummaryBytes,
			"retained direction summaries",
		},
	} {
		buffer, err := resident.device.NewBuffer(want.size)
		if err != nil {
			lane.close()
			return nil, fmt.Errorf(
				"jabcode: allocate resident GPU finder lane %s: %w", want.what, err,
			)
		}
		*want.into = buffer
		lane.owned = append(lane.owned, buffer)
		if resident.binarizer != nil && resident.binarizer.onRetainedAllocation != nil {
			resident.binarizer.onRetainedAllocation(want.size)
		}
	}
	return lane, nil
}

// ensureFinderLanesLocked returns the lanes this locate traverses, allocating
// the second family's on first use. Any alias check belongs here: it is the
// last point where a shared buffer is a returnable error rather than a race.
func (resident *gpuResidentBinarizer) ensureFinderLanesLocked(
	second bool,
) ([]*gpuFinderLane, error) {
	if resident.finderLanes[0] == nil {
		lane := resident.leadFinderLane(gpuFinderCurrentResidentFamily)
		lane.slot = 0
		resident.finderLanes[0] = lane
	}
	resident.reborrowFinderLane(resident.finderLanes[0])
	lanes := resident.finderLanes[:1]
	if second {
		if resident.finderLanes[1] == nil {
			lane, err := resident.newFinderLane(gpuFinderBSIResidentFamily)
			if err != nil {
				return nil, err
			}
			lane.slot = 1
			resident.finderLanes[1] = lane
		}
		resident.reborrowFinderLane(resident.finderLanes[1])
		lanes = resident.finderLanes[:2]
	}
	// Every acquisition: a lane cached before the lazy pipelines existed is
	// still missing their sets.
	for _, lane := range lanes {
		bindings, err := resident.ensureFinderLaneBindings(lane)
		if err != nil {
			return nil, err
		}
		lane.bindings = bindings
	}
	if len(lanes) > 1 {
		if err := finderLaneAliases(lanes...); err != nil {
			return nil, err
		}
	}
	return lanes, nil
}

// leadLaneLocked is the single-lane wrapper for the materializing routes, which
// weigh one family and have no lane of their own. Lane zero borrows, so it
// costs them no allocation.
func (resident *gpuResidentBinarizer) leadLaneLocked() (*gpuFinderLane, error) {
	lanes, err := resident.ensureFinderLanesLocked(false)
	if err != nil {
		return nil, err
	}
	return lanes[0], nil
}

func (lane *gpuFinderLane) close() {
	if lane == nil {
		return
	}
	lane.bindings.close()
	lane.bindings = nil
	for _, buffer := range lane.owned {
		_ = buffer.Close()
	}
	lane.owned = nil
}

// finderLaneManifest checks that every buffer a stage binds belongs to its lane
// or is a declared shared input.
//
// finderLaneAliases proves two lanes allocated different buffers; it cannot see
// which a binding set took, and the two can disagree while every buffer is
// valid. That is how the second family was lost silently once already.
func finderLaneManifest(
	lane *gpuFinderLane, stage string, shared []*vulki.Buffer, sources ...*vulki.Buffer,
) error {
	if lane == nil {
		return fmt.Errorf("jabcode: resident GPU finder %s needs a lane", stage)
	}
	own := make(map[*vulki.Buffer]bool, len(lane.writable()))
	for _, buffer := range lane.writable() {
		own[buffer] = true
	}
	allowed := make(map[*vulki.Buffer]bool, len(shared))
	for _, buffer := range shared {
		allowed[buffer] = true
	}
	for index, source := range sources {
		switch {
		case source == nil:
			return fmt.Errorf(
				"jabcode: resident GPU finder %s binding %d has no buffer", stage, index,
			)
		case own[source] || allowed[source]:
		default:
			return fmt.Errorf(
				"jabcode: resident GPU finder %s binding %d is neither this lane's"+
					" nor a declared shared input", stage, index,
			)
		}
	}
	return nil
}
