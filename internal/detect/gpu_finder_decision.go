//go:build !js

package detect

import (
	"fmt"
	"slices"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

const (
	gpuFinderDecisionHave         = 0
	gpuFinderDecisionConsistent   = 1
	gpuFinderDecisionDeclined     = 2
	gpuFinderDecisionMissing      = 3
	gpuFinderDecisionCornerSource = 4
	gpuFinderDecisionCornerMiss   = 5
	gpuFinderDecisionAlternatives = 6
	gpuFinderDecisionMode         = 7
	gpuFinderDecisionPatterns     = 8
	gpuFinderDecisionAltPatterns  = 32
	gpuFinderDecisionMaxAlts      = 8
	gpuFinderDecisionScan         = gpuFinderDecisionAltPatterns +
		gpuFinderDecisionMaxAlts*gpuFinderFoldPatternWords
	gpuFinderDecisionGeometry   = gpuFinderDecisionScan + 1
	gpuFinderDecisionPrint      = gpuFinderDecisionGeometry + 1
	gpuFinderDecisionDiagnostic = gpuFinderDecisionPrint + 1
	gpuFinderDecisionPassInput  = gpuFinderDecisionDiagnostic + 1
	gpuFinderDecisionWords      = gpuFinderDecisionPassInput + 1

	gpuFinderDecisionIndirectWords = 3
	gpuFinderDecisionRetainedBytes = (gpuFinderDecisionWords +
		2*gpuFinderDecisionIndirectWords) * 4

	gpuFinderDecisionModeRetry       = 0
	gpuFinderDecisionModeRow         = 1
	gpuFinderDecisionModeRowVertical = 2
)

const (
	gpuFinderDiagnosticPassMask         = 0xff
	gpuFinderDiagnosticGeometrySeen     = 1 << 8
	gpuFinderDiagnosticSideInvalid      = 1 << 9
	gpuFinderDiagnosticFrameInvalid     = 1 << 10
	gpuFinderDiagnosticTransformInvalid = 1 << 11
	gpuFinderDiagnosticModuleInvalid    = 1 << 12
	gpuFinderDiagnosticGeometryValid    = 1 << 13
	// gpuFinderDiagnosticRowRepaired marks a decision the row-mode consensus
	// settled, which stopped the directional folds the host would still run
	// if that quad does not decode.
	gpuFinderDiagnosticRowRepaired   = 1 << 14
	gpuFinderDiagnosticAdmittedShift = 16
	gpuFinderDiagnosticLocatedShift  = 24
	gpuFinderDiagnosticPassSet       = (1 << maxFinderPreparedPasses) - 1
	gpuFinderRawPass                 = 1 << 0
	gpuFinderDiagnosticAdmittedMask  = gpuFinderDiagnosticPassSet << gpuFinderDiagnosticAdmittedShift
	gpuFinderDiagnosticLocatedMask   = gpuFinderDiagnosticPassSet << gpuFinderDiagnosticLocatedShift
	gpuFinderDiagnosticGeometryMask  = gpuFinderDiagnosticGeometrySeen |
		gpuFinderDiagnosticSideInvalid |
		gpuFinderDiagnosticFrameInvalid |
		gpuFinderDiagnosticTransformInvalid |
		gpuFinderDiagnosticModuleInvalid |
		gpuFinderDiagnosticGeometryValid
	gpuFinderDiagnosticMask = gpuFinderDiagnosticPassMask |
		gpuFinderDiagnosticGeometryMask |
		gpuFinderDiagnosticRowRepaired |
		gpuFinderDiagnosticAdmittedMask |
		gpuFinderDiagnosticLocatedMask
)

const (
	gpuFinderDeclineAssemblyInvalid = 1 << iota
	gpuFinderDeclineAssemblyDeferred
	gpuFinderDeclineFoldDropped
	gpuFinderDeclineFamilyPoolDropped
	gpuFinderDeclineContextualPoolDropped
	gpuFinderDeclineMask = gpuFinderDeclineAssemblyInvalid |
		gpuFinderDeclineAssemblyDeferred |
		gpuFinderDeclineFoldDropped |
		gpuFinderDeclineFamilyPoolDropped |
		gpuFinderDeclineContextualPoolDropped
)

// ensureFinderDecisionLocked creates the control only when a resident batch is
// ready to consume it. Keeping this lazy avoids adding a pipeline compilation
// and retained allocation to the existing materializing route.
func (resident *gpuResidentBinarizer) ensureFinderDecisionLocked() error {
	if resident.finderDecisionKernel != nil {
		return nil
	}
	if resident.finderFoldCursor == nil {
		return fmt.Errorf("jabcode: resident GPU finder decision has no traversal cursor")
	}
	// The buffers are allocated with the rest of the resident workspace, because
	// other stages bind them before anything asks for a decision: the pitch
	// schedule takes finderDecisionIndirect, and a nil buffer there fails as a
	// cross-device binding rather than as the missing dependency it is.
	decision := resident.finderDecision
	indirect := resident.finderDecisionIndirect
	rowIndirect := resident.finderRowIndirect
	if decision == nil || indirect == nil || rowIndirect == nil {
		return fmt.Errorf("jabcode: resident GPU finder decision has no control buffers")
	}
	kernel, err := resident.kernels.finderDecision()
	if err != nil {
		return err
	}
	resident.finderDecisionKernel = kernel
	return nil
}

func (resident *gpuResidentBinarizer) ensureFinderDirectionalControlLocked() error {
	if resident.finderDirectionalCursor != nil {
		return nil
	}
	if resident.binarizer == nil || resident.binarizer.colorSource == nil {
		return fmt.Errorf("jabcode: resident GPU directional control has no source image")
	}
	scanKernel, err := resident.kernels.finderWindows(finderScanInterleaved)
	if err != nil {
		return err
	}
	if err := resident.binarizer.ensureDirectionalBuffers(scanKernel); err != nil {
		return err
	}
	if err := resident.binarizer.ensureDirectionalChainBuffers(); err != nil {
		return err
	}
	if err := resident.binarizer.ensureDirectionalBatchBuffers(); err != nil {
		return err
	}
	if err := resident.ensureFinderFamilySelectLocked(); err != nil {
		return err
	}
	cursor, err := resident.device.NewBuffer(4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU directional cursor: %w", err)
	}
	resident.finderDirectionalCursor = cursor
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(4)
	}
	return nil
}

// The resident traversal's family words: the seek channel it scans and folds
// on, and whether that family's chain stamps a source-RGB verdict.
const (
	gpuFinderFamilySelectChannel = 0
	gpuFinderFamilySelectNoColor = 1
	gpuFinderFamilySelectWords   = 2
)

// ensureFinderFamilySelectLocked allocates the one block both control kernels
// read to learn which family the recorded traversal is for. It is written once
// per traversal, so the same command sequence serves either family.
func (resident *gpuResidentBinarizer) ensureFinderFamilySelectLocked() error {
	if resident.finderFamilySelect != nil {
		return nil
	}
	buffer, err := resident.device.NewBuffer(gpuFinderFamilySelectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder family select: %w", err)
	}
	resident.finderFamilySelect = buffer
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(gpuFinderFamilySelectWords * 4)
	}
	return nil
}

// recordFinderFamilySelectOne is barrier-free so the multi-lane orchestrator
// can configure every family before one shared dependency.
func (resident *gpuResidentBinarizer) recordFinderFamilySelectOne(
	recorder *vulki.Recorder,
	lane *gpuFinderLane,
) error {
	if err := recorder.Fill(
		lane.familySelect, gpuFinderFamilySelectChannel*4, 4,
		uint32(lane.family.channel),
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU finder family channel: %w", err)
	}
	var noColor uint32
	if lane.family.noSourceColorVerdict {
		noColor = 1
	}
	if err := recorder.Fill(
		lane.familySelect, gpuFinderFamilySelectNoColor*4, 4, noColor,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU finder family verdict rule: %w", err)
	}
	return nil
}

// gpuFinderResidentFamily is one wire family's resident traversal identity: the
// mask channel its signature seeks on, and whether its chain leaves FP1 and FP2
// candidates without a source-RGB verdict for the assembly to judge.
type gpuFinderResidentFamily struct {
	channel              int
	noSourceColorVerdict bool
}

var gpuFinderCurrentResidentFamily = gpuFinderResidentFamily{
	channel: currentFamilySeekChannel,
}

func (resident *gpuResidentBinarizer) ensureFinderFoldControlLocked() error {
	if resident.finderFoldCursor != nil {
		return nil
	}
	// Compile it here so a lane binding built later cannot be the first thing
	// that discovers the pipeline is missing.
	if _, err := resident.kernels.finderFoldControl(); err != nil {
		return err
	}
	if err := resident.ensureFinderFamilySelectLocked(); err != nil {
		return err
	}
	cursor, err := resident.device.NewBuffer(4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold cursor: %w", err)
	}
	resident.finderFoldCursor = cursor
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(4)
	}
	return nil
}

func (resident *gpuResidentBinarizer) resetFinderLaneDecisions(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
) error {
	written := make([]*vulki.Buffer, 0, 3*len(lanes))
	for _, lane := range lanes {
		if err := recorder.Fill(lane.decision, 0, gpuFinderDecisionWords*4, 0); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU finder lane decision: %w", err)
		}
		if err := recorder.Fill(
			lane.decisionIndirect, 0, gpuFinderDecisionIndirectWords*4, 1,
		); err != nil {
			return fmt.Errorf("jabcode: start resident GPU finder lane decision: %w", err)
		}
		if err := recorder.Fill(
			lane.rowIndirect, 0, gpuFinderDecisionIndirectWords*4, 0,
		); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU finder lane row decision: %w", err)
		}
		written = append(written, lane.decision, lane.decisionIndirect, lane.rowIndirect)
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder lane reset: %w", err)
	}
	return nil
}

func (resident *gpuResidentBinarizer) recordFinderDecisionLanes(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
	indirect []*vulki.Buffer,
) error {
	if len(lanes) == 0 || len(indirect) != len(lanes) {
		return fmt.Errorf("jabcode: resident GPU finder decision lane shape is invalid")
	}
	written := make([]*vulki.Buffer, 0, 3*len(lanes))
	for index, lane := range lanes {
		var err error
		if indirect[index] == nil {
			err = recorder.Dispatch(
				resident.finderDecisionKernel, lane.bindings.decision,
				vulki.Workgroups{X: 1, Y: 1, Z: 1},
			)
		} else {
			err = recorder.DispatchIndirect(
				resident.finderDecisionKernel, lane.bindings.decision,
				indirect[index], 0,
			)
		}
		if err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU finder lane decision: %w", err)
		}
		written = append(written, lane.decision, lane.decisionIndirect, lane.rowIndirect)
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder lane decisions: %w", err)
	}
	return nil
}

func (resident *gpuResidentBinarizer) setFinderDecisionModeLanes(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
	mode uint32,
) error {
	written := make([]*vulki.Buffer, 0, len(lanes))
	for _, lane := range lanes {
		if err := recorder.Fill(lane.decision, gpuFinderDecisionMode*4, 4, mode); err != nil {
			return fmt.Errorf("jabcode: set resident GPU finder lane decision mode: %w", err)
		}
		written = append(written, lane.decision)
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder lane modes: %w", err)
	}
	return nil
}

func gpuDirectionalFoldSource(
	bindings *vulki.BindingSet,
	slot, capacity int,
) gpuFinderFoldSource {
	return gpuFinderFoldSource{
		Bindings:    bindings,
		Base:        slot * gpuFinderDirectionalCompactCapacity,
		Count:       gpuFinderDirectionalCompactCapacity,
		Stride:      gpuFinderChainOutcomeWords,
		DeviceCount: true,
		CountOffset: slot*gpuFinderDirectionalSummaryWords +
			gpuFinderDirectionalSummaryCompacted,
		RequiredAt: slot*gpuFinderDirectionalSummaryWords +
			gpuFinderDirectionalSummaryRequired,
		RequiredMax: capacity,
	}
}

// recordFinderImageDecisionLanes records one prepared pass by dependency stage
// across all requested physical finder families. The image preparation and
// directional scan are shared; every family-local consumer, fold and decision
// is dispatched for all lanes before the next barrier. afterDecision, if set,
// follows every fold's decisions.
func (resident *gpuResidentBinarizer) recordFinderImageDecisionLanes(
	recorder *vulki.Recorder,
	stage *gpuFinderScanStage,
	lanes []*gpuFinderLane,
	rowBindings []*vulki.BindingSet,
	directionalBindings []*vulki.BindingSet,
	pass uint32,
	capture *gpuPassCapture,
	afterDecision func(*vulki.Recorder) error,
	afterRow func(*vulki.Recorder) error,
	afterPass func(*vulki.Recorder) error,
) error {
	decide := func(indirect []*vulki.Buffer) error {
		if err := resident.recordFinderDecisionLanes(recorder, lanes, indirect); err != nil {
			return err
		}
		if afterDecision != nil {
			return afterDecision(recorder)
		}
		return nil
	}
	if len(lanes) == 0 || len(rowBindings) != len(lanes) ||
		len(directionalBindings) != len(lanes) {
		return fmt.Errorf("jabcode: resident GPU finder pass lane shape is invalid")
	}
	if err := stage.recordLanes(recorder, lanes); err != nil {
		return err
	}
	configured := make([]*vulki.Buffer, 0, len(lanes))
	for _, lane := range lanes {
		if err := resident.recordFinderFamilySelectOne(recorder, lane); err != nil {
			return err
		}
		configured = append(configured, lane.familySelect)
	}
	if err := recorder.Barrier(configured...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder families: %w", err)
	}

	if err := recorder.Fill(resident.finderDirectionalCursor, 0, 4, 0); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU directional cursor: %w", err)
	}
	reset := []*vulki.Buffer{resident.finderDirectionalCursor}
	for _, lane := range lanes {
		if err := recorder.Fill(lane.foldCursor, 0, 4, 0); err != nil {
			return fmt.Errorf("jabcode: reset resident GPU finder lane fold cursor: %w", err)
		}
		if err := recorder.Fill(
			lane.decision, gpuFinderDecisionPassInput*4, 4, pass,
		); err != nil {
			return fmt.Errorf("jabcode: select resident GPU finder lane pass: %w", err)
		}
		if err := recorder.Fill(
			lane.rowIndirect, 0, gpuFinderDecisionIndirectWords*4, 0,
		); err != nil {
			return fmt.Errorf("jabcode: reset resident GPU finder lane row decision: %w", err)
		}
		reset = append(reset, lane.foldCursor, lane.rowIndirect, lane.decision)
	}
	if err := recorder.Barrier(reset...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder pass reset: %w", err)
	}

	indirect := make([]*vulki.Buffer, len(lanes))
	if pass != 0 {
		for index, lane := range lanes {
			indirect[index] = lane.decisionIndirect
		}
	}
	rowSources := make([][]*vulki.BindingSet, len(lanes))
	for index := range lanes {
		rowSources[index] = []*vulki.BindingSet{rowBindings[index]}
	}
	if err := resident.setFinderDecisionModeLanes(
		recorder, lanes, gpuFinderDecisionModeRow,
	); err != nil {
		return err
	}
	if err := resident.recordResidentFinderOutcomesLanes(
		recorder, lanes, rowSources, indirect,
	); err != nil {
		return err
	}
	if capture != nil {
		if err := capture.recordFinderScan(recorder, int(pass), 0, lanes, indirect); err != nil {
			return err
		}
	}
	if err := decide(indirect); err != nil {
		return err
	}

	if err := resident.setFinderDecisionModeLanes(
		recorder, lanes, gpuFinderDecisionModeRowVertical,
	); err != nil {
		return err
	}
	if err := resident.recordDirectionalSweepLanes(recorder, stage, lanes, 0, pass, nil); err != nil {
		return err
	}
	verticalSources := make([][]*vulki.BindingSet, len(lanes))
	verticalIndirect := make([]*vulki.Buffer, len(lanes))
	for index, lane := range lanes {
		verticalSources[index] = []*vulki.BindingSet{
			rowBindings[index], directionalBindings[index],
		}
		verticalIndirect[index] = lane.rowIndirect
	}
	if err := resident.recordResidentFinderOutcomesLanes(
		recorder, lanes, verticalSources, verticalIndirect,
	); err != nil {
		return err
	}
	if capture != nil {
		if err := capture.recordFinderScan(recorder, int(pass), 1, lanes, verticalIndirect); err != nil {
			return err
		}
	}
	if err := decide(verticalIndirect); err != nil {
		return err
	}
	if afterRow != nil {
		if err := afterRow(recorder); err != nil {
			return err
		}
	}

	if err := resident.setFinderDecisionModeLanes(
		recorder, lanes, gpuFinderDecisionModeRetry,
	); err != nil {
		return err
	}
	retrySources := make([][]*vulki.BindingSet, len(lanes))
	retryIndirect := make([]*vulki.Buffer, len(lanes))
	for index, lane := range lanes {
		retrySources[index] = []*vulki.BindingSet{directionalBindings[index]}
		retryIndirect[index] = lane.decisionIndirect
	}
	for slot := 1; slot < gpuFinderDirectionalBatchMax; slot++ {
		if err := resident.recordDirectionalSweepLanes(recorder, stage, lanes, slot, pass, capture); err != nil {
			return err
		}
		if err := resident.recordResidentFinderOutcomesLanes(
			recorder, lanes, retrySources, retryIndirect,
		); err != nil {
			return err
		}
		if capture != nil {
			if err := capture.recordFinderScan(recorder, int(pass), slot+1, lanes, retryIndirect); err != nil {
				return err
			}
		}
		if err := decide(retryIndirect); err != nil {
			return err
		}
	}
	if afterPass != nil {
		return afterPass(recorder)
	}
	return nil
}

// foldLocateBatchResidentInto records one level's fixed batch into the
// caller's recorder, leaving its result in a shared device allocation. The
// pyramid joins all level sections before its only host-facing result
// transfer. The caller submits the recording and reports the outcome through
// settleFoldLocateBatch.
func (resident *gpuResidentBinarizer) foldLocateBatchResidentInto(
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	quit func() bool,
	preparer *gpuFinderPassPreparer,
	destination *vulki.Buffer,
	offset uint64,
	into *vulki.Recorder,
) error {
	if into == nil || destination == nil {
		return fmt.Errorf("jabcode: resident GPU pyramid batch needs the caller's recorder and result buffer")
	}
	_, err := resident.foldLocateBatchResident(
		variants, secondVariants, families, quit, preparer, destination, offset, into, nil, gpuBatchPart{},
	)
	return err
}

// settleFoldLocateBatch records whether a fold recorded into a caller's
// recorder ran to completion. The caller calls it once that recording has
// completed or been discarded, including after the fold itself failed.
func (resident *gpuResidentBinarizer) settleFoldLocateBatch(ok bool) {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	resident.settleFoldLocateBatchLocked(ok)
}

// takeFoldTemporaries hands the binding sets of a fold recorded into a
// reusable recording to that recording's owner, who releases them when the
// recording closes instead of when one submission settles.
func (resident *gpuResidentBinarizer) takeFoldTemporaries() []func() {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	temporaries := resident.foldTemporaries
	resident.foldTemporaries = nil
	return temporaries
}

// LazyChannels returns fresh shape-only masks of the last binarization and
// what fills them from the device, for a detector built over a replayed
// recording, whose masks change with every submission.
func (resident *gpuResidentBinarizer) LazyChannels(width, height int) ([3]*core.Bitmap, func() error) {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	return resident.lazyChannelsLocked(width, height)
}

func (resident *gpuResidentBinarizer) settleFoldLocateBatchLocked(ok bool) {
	for _, release := range resident.foldTemporaries {
		release()
	}
	resident.foldTemporaries = nil
	if !ok {
		resident.permutationCacheDirty = true
		resident.ldpcMatrixCacheDirty = true
		return
	}
	resident.permutationCacheDirty = false
	resident.ldpcMatrixCacheDirty = false
	resident.metadataRowsReady = true
}

// foldLocateBatchResident runs the row preview, its conditional row-plus-column
// fold, and the five retry folds in host traversal order without exposing an
// intermediate selection. The row decision suppresses the column scan itself
// when its type counts do not call for one, while the retained consistency
// decision suppresses each later retry scan, chain and fold. Every retained
// geometry and wire interpretation then reaches primary admission before one
// fixed result batch crosses to the host. part selects what of that a
// recording holds; every part ends with the same result download.
func (resident *gpuResidentBinarizer) foldLocateBatchResident(
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	quit func() bool,
	preparer *gpuFinderPassPreparer,
	destination *vulki.Buffer,
	offset uint64,
	into *vulki.Recorder,
	capture *gpuPassCapture,
	part gpuBatchPart,
) ([]byte, error) {
	// A batch without the current family traverses the second family alone:
	// the historical pass that runs only after the current pyramid failed.
	current := families.Has(FinderFamilyCurrent)
	if current && (len(variants) < 1 || len(variants) > 2) ||
		!current && (len(variants) != 0 || len(secondVariants) == 0) {
		return nil, fmt.Errorf("jabcode: resident GPU primary batch needs one or two wire variants of a family it weighs")
	}
	for _, variant := range variants {
		switch variant {
		case wire.ISO23634, wire.ISOHighColor, wire.CurrentC:
		default:
			return nil, fmt.Errorf("jabcode: resident GPU primary batch does not cover variant %d", variant)
		}
	}
	if len(secondVariants) > 2 {
		return nil, fmt.Errorf("jabcode: resident GPU second family batch needs at most two wire variants")
	}
	compact := destination != nil && len(secondVariants) == 0 &&
		families == FinderFamilyCurrent.Mask()
	for _, variant := range secondVariants {
		switch variant {
		case wire.BSI, wire.PreV2C:
		default:
			return nil, fmt.Errorf("jabcode: resident GPU second family batch does not cover variant %d", variant)
		}
	}
	if resident == nil {
		return nil, fmt.Errorf("jabcode: resident GPU finder decision needs a complete locate batch")
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || resident.device == nil || resident.device.Closed() ||
		resident.binarizer == nil || resident.binarizer.seedHistogram == nil {
		return nil, fmt.Errorf("jabcode: resident GPU finder decision is unavailable")
	}
	passCount := 1
	if preparer != nil {
		passCount = maxFinderPreparedPasses
	}
	if passCount*gpuFinderPoolSharesPerPass > gpuFinderFamilyPoolMaxShares {
		return nil, fmt.Errorf("jabcode: GPU finder pool takes up to %d folds per locate",
			gpuFinderFamilyPoolMaxShares)
	}
	rowOutcomes := resident.binarizer.rowCompacted
	rowSummaries := resident.binarizer.rowSummary
	if rowOutcomes == nil || rowSummaries == nil {
		return nil, fmt.Errorf("jabcode: resident GPU finder decision has no batch outcomes")
	}
	if err := resident.ensureFinderFoldControlLocked(); err != nil {
		return nil, err
	}
	if err := resident.ensureFinderDecisionLocked(); err != nil {
		return nil, err
	}
	// The caller's family set, not the build tag alone, decides whether the
	// second lane exists. An excluded family must not widen preparation demand
	// or move masks that the included family's answer is read from.
	second := bsiFamilyFinderEnabled && families.Has(FinderFamilyBSI)
	if len(secondVariants) != 0 && !second {
		return nil, fmt.Errorf("jabcode: resident GPU second-family variants require their finder family")
	}
	if part != (gpuBatchPart{}) && (!current || second || destination != nil || capture != nil ||
		part.geometryTail && (part.passHead || part.geometryHead)) {
		return nil, fmt.Errorf("jabcode: only a current-family replay is recorded in parts")
	}
	if err := resident.ensureFinderDirectionalControlLocked(); err != nil {
		return nil, err
	}
	if err := resident.ensureFinderGeometryLocked(); err != nil {
		return nil, err
	}
	// After the directional control, which is what allocates the traversal
	// cursor a lane borrows.
	lanes, err := resident.ensureFinderLanesLocked(second)
	if err != nil {
		return nil, err
	}
	// The shared retry stages read the first lane's selection and both lanes'
	// decisions; without the current lane they read the second lane alone.
	sharedSlot := 0
	if !current {
		lanes = lanes[1:]
		sharedSlot = gpuFinderRetrySecondAlone
	}
	sharedRetryControl := func(recorder *vulki.Recorder, stage uint32) error {
		return preparer.recordRetryControlSlots(recorder, stage, sharedSlot)
	}
	scanStage, err := resident.ensureFinderScanStageLocked(lanes)
	if err != nil {
		return nil, err
	}
	geometrySources := make([]gpuFinderGeometrySource, len(lanes))
	// One pair per lane. Outcomes and counts are the shared inputs; everything
	// else the assembly touches is the lane's.
	laneAssembly := make([]struct{ row, directional *vulki.BindingSet }, len(lanes))
	defer func() {
		release := func() {
			for index := range geometrySources {
				geometrySources[index].close()
			}
			for _, sets := range laneAssembly {
				if sets.row != nil {
					_ = sets.row.Close()
				}
				if sets.directional != nil {
					_ = sets.directional.Close()
				}
			}
		}
		if into != nil {
			resident.foldTemporaries = append(resident.foldTemporaries, release)
			return
		}
		release()
	}()
	for index, lane := range lanes {
		source, err := resident.finderGeometrySourceLocked(lane.decision)
		if err != nil {
			return nil, err
		}
		geometrySources[index] = source
	}
	if preparer != nil {
		if preparer.resident != resident || preparer.width <= 0 || preparer.height <= 0 {
			return nil, fmt.Errorf("jabcode: resident GPU primary batch has no retry preparer")
		}
		if err := preparer.ensureRetryControl(); err != nil {
			return nil, err
		}
	}
	for index, lane := range lanes {
		row, err := resident.newFinderAssemblyCountBindings(
			lane, rowOutcomes, rowSummaries,
		)
		if err != nil {
			return nil, err
		}
		laneAssembly[index].row = row
		directional, err := resident.newFinderAssemblyCountBindings(
			lane, lane.batchOutcomes, lane.batchSummary,
		)
		if err != nil {
			return nil, err
		}
		laneAssembly[index].directional = directional
	}
	// Shape validation only: the device fold control derives each family's
	// compacted region from its own select buffer at record time. Every lane's
	// channel is checked because each will be given a different one.
	for index, lane := range lanes {
		channel := lane.family.channel
		rowSource := gpuFinderFoldSource{
			Bindings:    laneAssembly[index].row,
			Base:        channel * gpuRowCompactCapacity,
			Count:       gpuRowCompactCapacity,
			Stride:      gpuRowCompactWords,
			DeviceCount: true,
			CountOffset: channel*gpuRowSummaryWords + gpuRowSummaryCompacted,
			RequiredAt:  channel*gpuRowSummaryWords + gpuRowSummaryOverflow,
			RequiredMax: 0,
		}
		verticalSource := gpuDirectionalFoldSource(
			laneAssembly[index].directional, 0,
			gpuFinderDirectionalCapacity(resident.binarizer.maxWidth, resident.binarizer.maxHeight),
		)
		if err := validateGPUFinderFoldSources(
			[]gpuFinderFoldSource{rowSource},
		); err != nil {
			return nil, err
		}
		if err := validateGPUFinderFoldSources(
			[]gpuFinderFoldSource{rowSource, verticalSource},
		); err != nil {
			return nil, err
		}
	}
	recorder := into
	if recorder == nil {
		recorder, err = resident.device.NewRecorder()
		if err != nil {
			return nil, fmt.Errorf("jabcode: create resident GPU finder decision recorder: %w", err)
		}
		defer recorder.Close()
	}
	timer := newGPUStageTimer(recorder)
	// A geometry tail continues from the state its head left: what the reset
	// clears, the head's passes and first geometry have filled.
	if !part.geometryTail {
		if err := timer.startf("reset"); err != nil {
			return nil, err
		}
		resetPools := make([]*vulki.Buffer, 0, 2*len(lanes))
		for _, lane := range lanes {
			for _, buffer := range []*vulki.Buffer{
				lane.familyPoolRecord,
				lane.contextualPoolRecord,
			} {
				if err := recorder.Fill(buffer, 0, buffer.Size(), 0); err != nil {
					return nil, fmt.Errorf("jabcode: clear resident GPU locate accumulation: %w", err)
				}
				resetPools = append(resetPools, buffer)
			}
		}
		if err := recorder.Barrier(resetPools...); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU locate reset: %w", err)
		}
		if err := resident.resetFinderLaneDecisions(recorder, lanes); err != nil {
			return nil, err
		}
		// The batch is cleared before the passes rather than after them: the second
		// family publishes its final decision into this batch before submission.
		if err := recorder.Fill(
			resident.primaryResult, 0, gpuPrimaryResultResidentWords*4, 0,
		); err != nil {
			return nil, fmt.Errorf("jabcode: clear resident GPU primary result batch: %w", err)
		}
		if gpuSecondaryControlWords != 0 {
			if err := recorder.Fill(
				resident.primaryResultControl, uint64(gpuSecondaryControlBase*4),
				gpuSecondaryControlWords*4, 0,
			); err != nil {
				return nil, fmt.Errorf("jabcode: clear resident GPU secondary control: %w", err)
			}
		}
		if err := recorder.Barrier(resident.primaryResult, resident.primaryResultControl); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU primary result batch: %w", err)
		}
	}
	var captureAverageRow func(*vulki.Recorder) error
	var captureAverageDecision func(*vulki.Recorder) error
	var capturePassResult func(*vulki.Recorder) error
	if preparer != nil {
		captureAverageRow = func(recorder *vulki.Recorder) error {
			return sharedRetryControl(
				recorder, gpuFinderRetryStageCaptureAverageRow,
			)
		}
		capturePassResult = func(recorder *vulki.Recorder) error {
			slots := make([]int, 0, len(lanes))
			for _, lane := range lanes {
				slots = append(slots, lane.slot)
			}
			return preparer.recordRetryControlSlots(
				recorder, gpuFinderRetryStageCapturePassResult, slots...,
			)
		}
		captureAverageDecision = func(recorder *vulki.Recorder) error {
			if err := sharedRetryControl(
				recorder, gpuFinderRetryStageCaptureAverageDecision,
			); err != nil {
				return err
			}
			return capturePassResult(recorder)
		}
	}
	rowAssembly := make([]*vulki.BindingSet, len(lanes))
	directionalAssembly := make([]*vulki.BindingSet, len(lanes))
	for index := range lanes {
		rowAssembly[index] = laneAssembly[index].row
		directionalAssembly[index] = laneAssembly[index].directional
	}
	// The consensus scores the current family's pool as it stood when the
	// decision took its quad, which only a copy after each fold can keep.
	var afterDecision func(*vulki.Recorder) error
	if current {
		afterDecision = resident.recordFinderConsensusSnapshot
	}
	runPass := func(
		pass uint32,
		afterRow func(*vulki.Recorder) error,
		afterPass func(*vulki.Recorder) error,
	) error {
		// The first two passes binarize the balanced frame; every later one
		// binarizes its retry filter's output.
		if capture != nil {
			if err := capture.startFinderStats(int(pass)); err != nil {
				return err
			}
			input := resident.balanced
			if pass >= 2 {
				input = preparer.descreenFiltered
			}
			if err := capture.record(
				recorder, int(pass), input, resident.binarizer.packedMasks, resident.binarizer.params,
			); err != nil {
				return err
			}
			next := afterPass
			afterPass = func(recorder *vulki.Recorder) error {
				if err := capture.recordFinderStats(recorder, int(pass), rowSummaries, lanes); err != nil {
					return err
				}
				if next != nil {
					return next(recorder)
				}
				return nil
			}
		}
		return resident.recordFinderImageDecisionLanes(
			recorder, scanStage, lanes, rowAssembly, directionalAssembly,
			pass, capture, afterDecision, afterRow, afterPass,
		)
	}
	// A pass head is a stream's replay. Its host locate samples the rows' quad,
	// as the sampler's consensus repairs it, before any other direction may
	// replace it, so the device repairs that quad before its directional folds.
	afterRow := captureAverageRow
	if current && part.passHead {
		afterRow = func(recorder *vulki.Recorder) error {
			if err := resident.recordFinderConsensus(recorder, true); err != nil {
				return err
			}
			if captureAverageRow != nil {
				return captureAverageRow(recorder)
			}
			return nil
		}
	}
	// A retry pass's stage starts at the filter that prepares its input.
	if !part.geometryTail {
		if err := timer.startf("pass0"); err != nil {
			return nil, err
		}
		if err := runPass(0, afterRow, captureAverageDecision); err != nil {
			return nil, err
		}
	}
	if preparer != nil && !part.passHead && !part.geometryTail {
		if err := timer.startf("pass1"); err != nil {
			return nil, err
		}
		if err := sharedRetryControl(
			recorder, gpuFinderRetryStageSelectAverage,
		); err != nil {
			return nil, err
		}
		if err := preparer.recordAverageBatchRetry(recorder); err != nil {
			return nil, err
		}
		if err := runPass(
			1,
			func(recorder *vulki.Recorder) error {
				return sharedRetryControl(
					recorder, gpuFinderRetryStageCaptureSurvivors,
				)
			},
			capturePassResult,
		); err != nil {
			return nil, err
		}
		if err := sharedRetryControl(
			recorder, gpuFinderRetryStageSelectPitch,
		); err != nil {
			return nil, err
		}
		if err := timer.startf("pitch"); err != nil {
			return nil, err
		}
		if err := preparer.recordPitchScheduleBatch(recorder); err != nil {
			return nil, err
		}
		for retry := finderRetryDescreenFirst; retry <= finderRetryPrintSecond; retry++ {
			if err := timer.startf("pass%d", retry+2); err != nil {
				return nil, err
			}
			if retry == finderRetryPrintFirst {
				if err := preparer.recordPitchReduction(
					recorder, gpuPitchStagePrint, preparer.averageParams,
					gpuFinderRetryIndirectPitchOne, "resident print",
				); err != nil {
					return nil, err
				}
			}
			if err := preparer.recordScheduledBatchRetry(recorder, retry); err != nil {
				return nil, err
			}
			if err := runPass(
				uint32(retry+2),
				func(recorder *vulki.Recorder) error {
					return sharedRetryControl(
						recorder, gpuFinderRetryStageCaptureSurvivors,
					)
				},
				capturePassResult,
			); err != nil {
				return nil, err
			}
			if retry != finderRetryPrintSecond {
				if err := sharedRetryControl(
					recorder, gpuFinderRetryStageSelectPitch,
				); err != nil {
					return nil, err
				}
			}
		}
	}
	// The lead lane holds the current family's decision. An inconsistent quad
	// is replaced by the consensus before anything sizes or samples it.
	if current && !part.geometryTail {
		if err := timer.startf("consensus"); err != nil {
			return nil, err
		}
		if err := resident.recordFinderConsensus(recorder, false); err != nil {
			return nil, err
		}
	}
	if !part.geometryTail {
		if err := timer.startf("metadata_rows"); err != nil {
			return nil, err
		}
		if second {
			if err := recorder.Copy(
				resident.primaryResult, uint64(gpuPrimaryResultBSIStatus*4),
				lanes[len(lanes)-1].decision, 0, gpuPrimaryResultBSIWords*4,
			); err != nil {
				return nil, fmt.Errorf("jabcode: publish resident GPU second family decision: %w", err)
			}
			if err := recorder.Barrier(resident.primaryResult); err != nil {
				return nil, fmt.Errorf("jabcode: synchronize resident GPU second family decision: %w", err)
			}
		}
		if err := resident.recordMetadataRows(recorder); err != nil {
			return nil, err
		}
	}
	firstGeometry, lastGeometry := 0, gpuFinderDecisionMaxAlts
	switch {
	case part.geometryHead:
		lastGeometry = 0
	case part.geometryTail:
		firstGeometry = 1
	}
	// The current primaries exist only where the current family is weighed.
	for geometry := firstGeometry; current && geometry <= lastGeometry; geometry++ {
		if quit != nil && quit() {
			return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording geometry")
		}
		split := geometry == 0
		if err := timer.startGeometry("g", geometry, split); err != nil {
			return nil, err
		}
		if err := recorder.Fill(
			resident.finderDecision, uint64(gpuFinderDecisionGeometry*4), 4, uint32(geometry),
		); err != nil {
			return nil, fmt.Errorf("jabcode: select resident GPU finder geometry: %w", err)
		}
		if err := recorder.Barrier(resident.finderDecision); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU finder geometry selection: %w", err)
		}
		if err := resident.recordFinderGeometrySample(recorder, geometrySources[0]); err != nil {
			return nil, err
		}
		if capture != nil {
			if err := capture.recordDirectGrid(recorder, FinderFamilyCurrent, geometry, resident); err != nil {
				return nil, err
			}
		}
		for variantSlot, variant := range variants {
			if quit != nil && quit() {
				return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording payloads")
			}
			slot := geometry*2 + variantSlot
			stage := gpuStageStart(gpuUnsplit)
			if split {
				stage = timer.within("g%d.v%d", geometry, variantSlot)
			}
			if err := stage("metadata"); err != nil {
				return nil, err
			}
			if err := resident.recordMetadataWalkReady(
				recorder, variant, slot, true, compact, resident.finderGeometryIndirect,
			); err != nil {
				return nil, err
			}
			if err := resident.recordPayloadCorrection(
				recorder, resident.finderGeometryIndirect,
				geometry == 0 && variantSlot == 0, stage,
			); err != nil {
				return nil, err
			}
		}
		if err := timer.startf("g%d.align", geometry); err != nil {
			return nil, err
		}
		for variantSlot, variant := range variants {
			if quit != nil && quit() {
				return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording alignment retries")
			}
			directSlot := geometry*2 + variantSlot
			if err := resident.recordResidentAlignmentRetry(
				recorder, variant, directSlot, compact,
			); err != nil {
				return nil, err
			}
			if capture != nil {
				if err := capture.recordAlignedGrid(recorder, directSlot, resident); err != nil {
					return nil, err
				}
			}
			alignmentSlot := gpuPrimaryResultDirectSlots + directSlot
			if err := resident.recordMetadataWalkReady(
				recorder, variant, alignmentSlot, true, compact, resident.alignIndirect,
			); err != nil {
				return nil, err
			}
			if err := resident.recordPayloadCorrection(
				recorder, resident.alignIndirect, false, gpuUnsplit,
			); err != nil {
				return nil, err
			}
		}
	}
	if second && len(secondVariants) != 0 {
		source := geometrySources[len(geometrySources)-1]
		for geometry := 0; geometry <= gpuFinderDecisionMaxAlts; geometry++ {
			if quit != nil && quit() {
				return nil, fmt.Errorf("jabcode: GPU historical primary batch was cancelled while recording geometry")
			}
			// Beside the current primaries the recording has no room for a
			// second split geometry.
			split := !current && geometry == 0
			if err := timer.startGeometry("h", geometry, split); err != nil {
				return nil, err
			}
			if err := recorder.Fill(
				source.decision,
				uint64(gpuFinderDecisionGeometry*4),
				4,
				uint32(geometry),
			); err != nil {
				return nil, fmt.Errorf("jabcode: select resident GPU historical finder geometry: %w", err)
			}
			if err := recorder.Barrier(source.decision); err != nil {
				return nil, fmt.Errorf("jabcode: synchronize resident GPU historical finder geometry selection: %w", err)
			}
			if err := resident.recordFinderGeometrySample(recorder, source); err != nil {
				return nil, err
			}
			if capture != nil {
				if err := capture.recordDirectGrid(recorder, FinderFamilyBSI, geometry, resident); err != nil {
					return nil, err
				}
			}
			for variantSlot, variant := range secondVariants {
				if quit != nil && quit() {
					return nil, fmt.Errorf("jabcode: GPU historical primary batch was cancelled while recording payloads")
				}
				slot := gpuPrimaryResultFamilySlots + geometry*2 + variantSlot
				stage := gpuStageStart(gpuUnsplit)
				if split {
					stage = timer.within("h%d.v%d", geometry, variantSlot)
				}
				if err := stage("metadata"); err != nil {
					return nil, err
				}
				if err := resident.recordMetadataWalkReady(
					recorder,
					variant,
					slot,
					true,
					false,
					resident.finderGeometryIndirect,
				); err != nil {
					return nil, err
				}
				// Without the current primaries, the first historical one is
				// where stale correction caches are cleared.
				if err := resident.recordPayloadCorrection(
					recorder,
					resident.finderGeometryIndirect,
					!current && geometry == 0 && variantSlot == 0,
					stage,
				); err != nil {
					return nil, err
				}
			}
		}
		if err := timer.startf("secondary"); err != nil {
			return nil, err
		}
		if err := resident.recordSecondaryQueue(
			recorder, gpuPrimaryResultFamilySlots,
			gpuPrimaryResultFamilySlots+gpuFinderDecisionMaxAlts*gpuSecondaryRootStride+
				len(secondVariants)-1,
			(gpuFinderDecisionMaxAlts+1)*len(secondVariants),
			slices.Contains(secondVariants, wire.BSI),
			capture,
		); err != nil {
			return nil, err
		}
	}
	if err := timer.startf("publish"); err != nil {
		return nil, err
	}
	if !current {
		if err := resident.recordHistoricalCompact(recorder); err != nil {
			return nil, err
		}
	}
	// The batch state describes the current lane; without it, the first lane's
	// decision is an earlier locate's and the state stays cleared.
	if current {
		if err := recorder.Copy(
			resident.primaryResult, uint64(gpuPrimaryResultBatchStatus*4),
			resident.finderDecision, 0, gpuFinderDecisionMode*4,
		); err != nil {
			return nil, fmt.Errorf("jabcode: retain resident GPU primary batch state: %w", err)
		}
		if err := recorder.Copy(
			resident.primaryResult,
			uint64((gpuPrimaryResultBatchStatus+gpuFinderDecisionMode)*4),
			resident.finderDecision,
			uint64(gpuFinderDecisionDiagnostic*4),
			4,
		); err != nil {
			return nil, fmt.Errorf("jabcode: retain resident GPU primary batch diagnostics: %w", err)
		}
		if err := recorder.Barrier(resident.primaryResult); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU primary batch status: %w", err)
		}
	}
	if resident.primaryPyramidSuccess != nil {
		if err := recorder.Copy(
			resident.primaryPyramidSuccess, 0,
			resident.primaryLevelSuccess, 0, 4,
		); err != nil {
			return nil, fmt.Errorf("jabcode: publish resident GPU pyramid success: %w", err)
		}
		if err := recorder.Barrier(resident.primaryPyramidSuccess); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU pyramid success: %w", err)
		}
	}
	if quit != nil && quit() {
		return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled before submission")
	}
	source, transferBytes := resident.primaryResult, gpuPrimaryBatchTransferBytes(second, secondVariants)
	switch {
	case compact:
		transferBytes = gpuPrimaryCompactBytes
	case !current:
		source, transferBytes = resident.historicalCompact, gpuHistoricalCompactBytes
	}
	var out []byte
	if destination != nil {
		if offset > destination.Size() ||
			uint64(transferBytes) > destination.Size()-offset {
			return nil, fmt.Errorf("jabcode: GPU pyramid primary result section exceeds its buffer")
		}
		if compact {
			if err := recorder.Copy(
				destination, offset,
				resident.primaryResult, uint64(gpuPrimaryResultCompactBase*4),
				uint64(gpuPrimaryResultWords*4),
			); err != nil {
				return nil, fmt.Errorf("jabcode: join compact resident GPU primary result: %w", err)
			}
			if err := recorder.Copy(
				destination, offset+uint64(gpuPrimaryCompactStatus*4),
				resident.primaryResult, uint64(gpuPrimaryResultBatchStatus*4),
				uint64(gpuPrimaryBatchStateWords*4),
			); err != nil {
				return nil, fmt.Errorf("jabcode: join compact resident GPU primary state: %w", err)
			}
		} else if err := recorder.Copy(
			destination, offset, source, 0, uint64(transferBytes),
		); err != nil {
			return nil, fmt.Errorf("jabcode: join resident GPU primary result batch: %w", err)
		}
	} else {
		out = make([]byte, transferBytes)
		// A caller's recording counts its download where it submits, since a
		// reusable one crosses on every submission.
		if into == nil {
			phaseprobe.Count("download.primary_result_batch", len(out))
		}
		if err := recorder.Download(source, 0, out); err != nil {
			return nil, fmt.Errorf("jabcode: record resident GPU primary result batch download: %w", err)
		}
	}
	if err := timer.end(); err != nil {
		return nil, err
	}
	if into != nil {
		return out, nil
	}
	err = submitAndWaitStages(recorder, "level families=%d", families)
	resident.settleFoldLocateBatchLocked(err == nil)
	if err != nil {
		return nil, fmt.Errorf("jabcode: run resident GPU locate and primary batch: %w", err)
	}
	return out, nil
}
