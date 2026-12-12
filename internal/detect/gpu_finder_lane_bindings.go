//go:build !js

package detect

import (
	"fmt"

	"github.com/srlehn/vulki"
)

// gpuFinderLaneBindings owns the binding sets one family's stages dispatch
// under, and their lifetime. A stage whose writable state is not yet lane-local
// is absent rather than bound over shared buffers.
type gpuFinderLaneBindings struct {
	decision          *vulki.BindingSet
	fold              *vulki.BindingSet
	sort              *vulki.BindingSet
	selection         *vulki.BindingSet
	familyPool        *vulki.BindingSet
	group             *vulki.BindingSet
	contextualPool    *vulki.BindingSet
	corner            *vulki.BindingSet
	seek              *vulki.BindingSet
	foldControl       *vulki.BindingSet
	chainControlRow   *vulki.BindingSet
	chainControlRetry *vulki.BindingSet
	chain             *vulki.BindingSet

	owned []*vulki.BindingSet
}

// chainControlFor mirrors the scan stage's split: slot zero is this lane's
// column pass, gated by its row decision, and every later slot a retry
// direction gated by its retained one.
func (bindings *gpuFinderLaneBindings) chainControlFor(slot int) *vulki.BindingSet {
	if slot == 0 {
		return bindings.chainControlRow
	}
	return bindings.chainControlRetry
}

// laneChainControl binds one lane's chain configuration under one of its gates.
// Only the image parameters, the shared scan parameters and the scan's counters
// come from outside the lane, and none is written here.
func laneChainControl(
	resident *gpuResidentBinarizer, lane *gpuFinderLane, gate *vulki.Buffer,
) (*vulki.BindingSet, error) {
	// The select buffer arrives with the directional control, so a route that
	// folds without one has no chain control either.
	if lane.chainParams == nil || lane.familySelect == nil {
		return nil, nil
	}
	control, err := resident.kernels.finderChainControl()
	if err != nil {
		return nil, err
	}
	return control.NewBindings(
		vulki.BindBuffer(0, resident.binarizer.params),
		vulki.BindBuffer(1, gate),
		vulki.BindBuffer(2, resident.binarizer.dirParams),
		vulki.BindBuffer(3, lane.chainParams),
		vulki.BindBuffer(4, lane.chainArgs),
		vulki.BindBuffer(5, lane.familySelect),
		vulki.BindBuffer(6, resident.binarizer.dirCounters),
		vulki.BindBuffer(7, lane.chainSummary),
	)
}

func (bindings *gpuFinderLaneBindings) close() {
	if bindings == nil {
		return
	}
	for _, set := range bindings.owned {
		_ = set.Close()
	}
	bindings.owned = nil
}

// validateFinderLaneBindingSources keeps the opaque Vulkan binding sets tied
// to the lane whose stages dispatch them. Buffer alias validation cannot see a
// set accidentally built from another lane, so every constructor source is
// classified before a set is created or reused in production.
func validateFinderLaneBindingSources(
	resident *gpuResidentBinarizer, lane *gpuFinderLane,
) error {
	type stageSources struct {
		name    string
		shared  []*vulki.Buffer
		sources []*vulki.Buffer
	}
	stages := []stageSources{
		{"corner", nil, []*vulki.Buffer{
			lane.cornerParams, lane.foldSelection, lane.familyPool,
			lane.familyPoolRecord, lane.cornerRecord, lane.contextualPool,
			lane.contextualPoolRecord,
		}},
		{"seek", []*vulki.Buffer{resident.balanced}, []*vulki.Buffer{
			lane.cornerParams, lane.cornerRecord, resident.balanced,
		}},
		{"family pool", nil, []*vulki.Buffer{
			lane.familyPoolParams, lane.foldPatterns, lane.foldRecord,
			lane.familyPool, lane.familyPoolRecord,
		}},
		{"seed grouping", nil, []*vulki.Buffer{
			lane.groupParams, lane.foldWeak, lane.foldRecord,
			lane.contextualGroups, lane.contextualGroupsRecord,
		}},
		{"contextual pool", nil, []*vulki.Buffer{
			lane.contextualParams, lane.contextualGroups,
			lane.contextualGroupsRecord, lane.contextualPool,
			lane.contextualPoolRecord,
		}},
		{"order", nil, []*vulki.Buffer{lane.foldParams, lane.foldCandidates}},
		{"selection", nil, []*vulki.Buffer{
			lane.foldParams, lane.foldPatterns, lane.foldRecord,
			lane.foldSelection, lane.contextualPoolRecord,
		}},
		{"fold", nil, []*vulki.Buffer{
			lane.foldParams, lane.foldCandidates, lane.foldPatterns,
			lane.foldRecord, lane.foldWeak,
		}},
	}
	if resident.finderDecisionKernel != nil {
		stages = append(stages, stageSources{"decision", nil, []*vulki.Buffer{
			lane.foldSelection, lane.foldRecord, lane.assemblyRecord,
			lane.familyPoolRecord, lane.contextualPoolRecord, lane.cornerRecord,
			lane.decision, lane.decisionIndirect, lane.rowIndirect,
			lane.foldCursor, lane.foldParams,
		}})
	}
	if lane.foldCursor != nil {
		stages = append(stages, stageSources{
			"fold control",
			[]*vulki.Buffer{resident.binarizer.params},
			[]*vulki.Buffer{
				resident.binarizer.params, lane.foldCursor, lane.foldParams,
				lane.assemblyParams, lane.familyPoolParams, lane.groupParams,
				lane.contextualParams, lane.cornerParams, lane.familySelect,
			},
		})
	}
	if lane.chainParams != nil && lane.familySelect != nil {
		colorSource := resident.binarizer.colorSource
		if colorSource == nil {
			colorSource = resident.binarizer.packedMasks
		}
		sharedControl := []*vulki.Buffer{
			resident.binarizer.params, resident.binarizer.dirParams,
			resident.binarizer.dirCounters,
		}
		for _, gate := range []struct {
			name   string
			buffer *vulki.Buffer
		}{
			{"column chain control", lane.rowIndirect},
			{"retry chain control", lane.decisionIndirect},
		} {
			stages = append(stages, stageSources{
				gate.name,
				sharedControl,
				[]*vulki.Buffer{
					resident.binarizer.params, gate.buffer,
					resident.binarizer.dirParams, lane.chainParams,
					lane.chainArgs, lane.familySelect,
					resident.binarizer.dirCounters, lane.chainSummary,
				},
			})
		}
		sharedChain := []*vulki.Buffer{
			resident.binarizer.packedMasks, resident.binarizer.dirRecords,
			colorSource, resident.binarizer.seedHistogram,
		}
		stages = append(stages, stageSources{
			"directional chain",
			sharedChain,
			[]*vulki.Buffer{
				resident.binarizer.packedMasks, resident.binarizer.dirRecords,
				lane.chainOutcomes, lane.chainParams, colorSource,
				lane.chainSummary, lane.chainArgs, resident.binarizer.seedHistogram,
			},
		})
	}
	for _, stage := range stages {
		if err := finderLaneManifest(
			lane, stage.name, stage.shared, stage.sources...,
		); err != nil {
			return err
		}
	}
	return nil
}

// ensureFinderLaneBindings builds the family-state binding sets one lane is
// missing, and returns the set it now has.
//
// Every buffer bound here comes from the lane, which is what makes a stage that
// reaches for the workspace awkward to write.
//
// Monotonic rather than one-shot: a set whose kernel or buffer was not ready is
// built on a later acquisition. A materializing route can create lane zero
// before the lazy pipelines exist, and a resident batch then reuses that lane.
func (resident *gpuResidentBinarizer) ensureFinderLaneBindings(
	lane *gpuFinderLane,
) (*gpuFinderLaneBindings, error) {
	if lane == nil {
		return nil, fmt.Errorf("jabcode: resident GPU finder lane bindings need a lane")
	}
	bindings := lane.bindings
	if bindings == nil {
		bindings = &gpuFinderLaneBindings{}
	}
	if err := validateFinderLaneBindingSources(resident, lane); err != nil {
		return nil, err
	}
	for _, want := range []struct {
		what string
		into **vulki.BindingSet
		bind func() (*vulki.BindingSet, error)
	}{
		// Lazy: compiling it here would put a pipeline and a retained allocation
		// back on the materializing route, which never dispatches a decision.
		{"decision", &bindings.decision, func() (*vulki.BindingSet, error) {
			if resident.finderDecisionKernel == nil {
				return nil, nil
			}
			return resident.finderDecisionKernel.NewBindings(
				vulki.BindBuffer(0, lane.foldSelection),
				vulki.BindBuffer(1, lane.foldRecord),
				vulki.BindBuffer(2, lane.assemblyRecord),
				vulki.BindBuffer(3, lane.familyPoolRecord),
				vulki.BindBuffer(4, lane.contextualPoolRecord),
				vulki.BindBuffer(5, lane.cornerRecord),
				vulki.BindBuffer(6, lane.decision),
				vulki.BindBuffer(7, lane.decisionIndirect),
				vulki.BindBuffer(8, lane.rowIndirect),
				vulki.BindBuffer(9, lane.foldCursor),
				vulki.BindBuffer(10, lane.foldParams),
			)
		}},
		{"corner", &bindings.corner, func() (*vulki.BindingSet, error) {
			return resident.cornerKernel.NewBindings(
				vulki.BindBuffer(0, lane.cornerParams),
				vulki.BindBuffer(1, lane.foldSelection),
				vulki.BindBuffer(2, lane.familyPool),
				vulki.BindBuffer(3, lane.familyPoolRecord),
				vulki.BindBuffer(4, lane.cornerRecord),
				vulki.BindBuffer(5, lane.contextualPool),
				vulki.BindBuffer(6, lane.contextualPoolRecord),
			)
		}},
		{"seek", &bindings.seek, func() (*vulki.BindingSet, error) {
			return resident.seekKernel.NewBindings(
				vulki.BindBuffer(0, lane.cornerParams),
				vulki.BindBuffer(1, lane.cornerRecord),
				vulki.BindBuffer(2, resident.balanced),
			)
		}},
		{"family pool", &bindings.familyPool, func() (*vulki.BindingSet, error) {
			return resident.poolKernel.NewBindings(
				vulki.BindBuffer(0, lane.familyPoolParams),
				vulki.BindBuffer(1, lane.foldPatterns),
				vulki.BindBuffer(2, lane.foldRecord),
				vulki.BindBuffer(3, lane.familyPool),
				vulki.BindBuffer(4, lane.familyPoolRecord),
			)
		}},
		{"seed grouping", &bindings.group, func() (*vulki.BindingSet, error) {
			return resident.poolKernel.NewBindings(
				vulki.BindBuffer(0, lane.groupParams),
				vulki.BindBuffer(1, lane.foldWeak),
				vulki.BindBuffer(2, lane.foldRecord),
				vulki.BindBuffer(3, lane.contextualGroups),
				vulki.BindBuffer(4, lane.contextualGroupsRecord),
			)
		}},
		{"contextual pool", &bindings.contextualPool, func() (*vulki.BindingSet, error) {
			return resident.poolKernel.NewBindings(
				vulki.BindBuffer(0, lane.contextualParams),
				vulki.BindBuffer(1, lane.contextualGroups),
				vulki.BindBuffer(2, lane.contextualGroupsRecord),
				vulki.BindBuffer(3, lane.contextualPool),
				vulki.BindBuffer(4, lane.contextualPoolRecord),
			)
		}},
		{"order", &bindings.sort, func() (*vulki.BindingSet, error) {
			return resident.sortKernel.NewBindings(
				vulki.BindBuffer(0, lane.foldParams),
				vulki.BindBuffer(1, lane.foldCandidates),
			)
		}},
		{"selection", &bindings.selection, func() (*vulki.BindingSet, error) {
			return resident.selectKernel.NewBindings(
				vulki.BindBuffer(0, lane.foldParams),
				vulki.BindBuffer(1, lane.foldPatterns),
				vulki.BindBuffer(2, lane.foldRecord),
				vulki.BindBuffer(3, lane.foldSelection),
				vulki.BindBuffer(4, lane.contextualPoolRecord),
			)
		}},
		// Lazy likewise: the materializing route folds without device fold
		// control, so its cursor is never allocated there.
		{"fold control", &bindings.foldControl, func() (*vulki.BindingSet, error) {
			if lane.foldCursor == nil {
				return nil, nil
			}
			control, err := resident.kernels.finderFoldControl()
			if err != nil {
				return nil, err
			}
			return control.NewBindings(
				vulki.BindBuffer(0, resident.binarizer.params),
				vulki.BindBuffer(1, lane.foldCursor),
				vulki.BindBuffer(2, lane.foldParams),
				vulki.BindBuffer(3, lane.assemblyParams),
				vulki.BindBuffer(4, lane.familyPoolParams),
				vulki.BindBuffer(5, lane.groupParams),
				vulki.BindBuffer(6, lane.contextualParams),
				vulki.BindBuffer(7, lane.cornerParams),
				vulki.BindBuffer(8, lane.familySelect),
			)
		}},
		// Lazy with the directional sweep, which allocates the chain buffers on
		// first use. The scan they read is shared; the rest is this lane's.
		{"column chain control", &bindings.chainControlRow, func() (*vulki.BindingSet, error) {
			return laneChainControl(resident, lane, lane.rowIndirect)
		}},
		{"retry chain control", &bindings.chainControlRetry, func() (*vulki.BindingSet, error) {
			return laneChainControl(resident, lane, lane.decisionIndirect)
		}},
		{"chain", &bindings.chain, func() (*vulki.BindingSet, error) {
			if lane.chainOutcomes == nil {
				return nil, nil
			}
			kernel, err := resident.kernels.finderChainDirectionalFor(lane.family.channel)
			if err != nil {
				return nil, err
			}
			return kernel.NewBindings(lane.directionalBindings(resident.binarizer)...)
		}},
		{"fold", &bindings.fold, func() (*vulki.BindingSet, error) {
			return resident.foldKernel.NewBindings(
				vulki.BindBuffer(0, lane.foldParams),
				vulki.BindBuffer(1, lane.foldCandidates),
				vulki.BindBuffer(2, lane.foldPatterns),
				vulki.BindBuffer(3, lane.foldRecord),
				vulki.BindBuffer(4, lane.foldWeak),
			)
		}},
	} {
		if *want.into != nil {
			continue
		}
		set, err := want.bind()
		if err != nil {
			bindings.close()
			return nil, fmt.Errorf(
				"jabcode: bind resident GPU finder lane %s: %w", want.what, err,
			)
		}
		if set == nil {
			continue
		}
		*want.into = set
		bindings.owned = append(bindings.owned, set)
	}
	return bindings, nil
}

func (lane *gpuFinderLane) directionalBindings(binarizer *gpuBinarizer) []vulki.BufferBinding {
	// Without balanced pixels the colour test is disabled. The masks still
	// give the colour slot a valid buffer binding.
	colorSource := binarizer.colorSource
	if colorSource == nil {
		colorSource = binarizer.packedMasks
	}
	return []vulki.BufferBinding{
		vulki.BindBuffer(0, binarizer.packedMasks),
		vulki.BindBuffer(1, binarizer.dirRecords),
		vulki.BindBuffer(2, lane.chainOutcomes),
		vulki.BindBuffer(3, lane.chainParams),
		vulki.BindBuffer(4, colorSource),
		vulki.BindBuffer(5, lane.chainSummary),
		vulki.BindBuffer(6, lane.chainArgs),
		vulki.BindBuffer(7, binarizer.seedHistogram),
	}
}
