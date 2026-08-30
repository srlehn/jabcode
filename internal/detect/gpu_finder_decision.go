//go:build !js

package detect

import (
	"fmt"

	"github.com/srlehn/vulki"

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
	gpuFinderDiagnosticAdmittedShift    = 16
	gpuFinderDiagnosticLocatedShift     = 24
	gpuFinderDiagnosticPassSet          = (1 << maxFinderPreparedPasses) - 1
	gpuFinderDiagnosticAdmittedMask     = gpuFinderDiagnosticPassSet << gpuFinderDiagnosticAdmittedShift
	gpuFinderDiagnosticLocatedMask      = gpuFinderDiagnosticPassSet << gpuFinderDiagnosticLocatedShift
	gpuFinderDiagnosticGeometryMask     = gpuFinderDiagnosticGeometrySeen |
		gpuFinderDiagnosticSideInvalid |
		gpuFinderDiagnosticFrameInvalid |
		gpuFinderDiagnosticTransformInvalid |
		gpuFinderDiagnosticModuleInvalid |
		gpuFinderDiagnosticGeometryValid
	gpuFinderDiagnosticMask = gpuFinderDiagnosticPassMask |
		gpuFinderDiagnosticGeometryMask |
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
	if resident.finderDecisionBindings != nil {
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
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, resident.foldSelection),
		vulki.BindBuffer(1, resident.foldRecord),
		vulki.BindBuffer(2, resident.assemblyRecord),
		vulki.BindBuffer(3, resident.familyPoolRecord),
		vulki.BindBuffer(4, resident.contextualPoolRecord),
		vulki.BindBuffer(5, resident.cornerRecord),
		vulki.BindBuffer(6, decision),
		vulki.BindBuffer(7, indirect),
		vulki.BindBuffer(8, rowIndirect),
		vulki.BindBuffer(9, resident.finderFoldCursor),
		vulki.BindBuffer(10, resident.foldParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU finder decision: %w", err)
	}
	resident.finderDecisionKernel = kernel
	resident.finderDecisionBindings = bindings
	return nil
}

func (resident *gpuResidentBinarizer) ensureFinderDirectionalControlLocked() error {
	if resident.finderDirectionalRowBindings != nil {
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
	kernel, err := resident.kernels.finderDirectionalControl()
	if err != nil {
		return err
	}
	if err := resident.ensureFinderFamilySelectLocked(); err != nil {
		return err
	}
	cursor, err := resident.device.NewBuffer(4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU directional cursor: %w", err)
	}
	bind := func(gate, sibling *vulki.Buffer) (*vulki.BindingSet, error) {
		return kernel.NewBindings(
			vulki.BindBuffer(0, resident.binarizer.params),
			vulki.BindBuffer(1, gate),
			vulki.BindBuffer(2, cursor),
			vulki.BindBuffer(3, resident.binarizer.dirParams),
			vulki.BindBuffer(4, resident.binarizer.dirChainParams),
			vulki.BindBuffer(5, resident.binarizer.dirArgs),
			vulki.BindBuffer(6, resident.finderFamilySelect),
			vulki.BindBuffer(7, sibling),
		)
	}
	made := []*vulki.BindingSet{}
	fail := func(err error, what string) error {
		for _, set := range made {
			_ = set.Close()
		}
		_ = cursor.Close()
		return fmt.Errorf("jabcode: bind resident GPU %s control: %w", what, err)
	}
	// The row and column work is unconditional for both families, so each asks
	// its own gate twice; only a following family's retry directions answer to
	// the leading family's gate as well.
	rowBindings, err := bind(resident.finderRowIndirect, resident.finderRowIndirect)
	if err != nil {
		return fail(err, "column")
	}
	made = append(made, rowBindings)
	retryBindings, err := bind(
		resident.finderDecisionIndirect, resident.finderDecisionIndirect,
	)
	if err != nil {
		return fail(err, "retry")
	}
	made = append(made, retryBindings)
	followerBindings, err := bind(
		resident.finderDecisionIndirect, resident.parkedLeadingFamilyGate(),
	)
	if err != nil {
		return fail(err, "second family retry")
	}
	resident.finderDirectionalCursor = cursor
	resident.finderDirectionalRowBindings = rowBindings
	resident.finderDirectionalRetryBindings = retryBindings
	resident.finderDirectionalFollowerBindings = followerBindings
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(4)
	}
	return nil
}

// directionalBindingsFor picks the control one family's sweep of one direction
// slot runs under.
//
// **Slot zero is the column pass and belongs to no other family's verdict.**
// The host completes both families' row processing, each with its own
// conditional vertical scan, and only then asks whether the leading family has
// settled - so a quad the second family assembles from row and column evidence
// together must survive a leading family that located on its rows alone. The
// leading gate applies from the first retry direction onward, which is where
// the host's own direction loop breaks.
func (resident *gpuResidentBinarizer) directionalBindingsFor(
	family gpuFinderResidentFamily,
	slot int,
) *vulki.BindingSet {
	switch {
	case slot == 0:
		return resident.finderDirectionalRowBindings
	case family.follows:
		return resident.finderDirectionalFollowerBindings
	default:
		return resident.finderDirectionalRetryBindings
	}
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

// recordFinderFamilySelect points the next recorded traversal at one family.
func (resident *gpuResidentBinarizer) recordFinderFamilySelect(
	recorder *vulki.Recorder,
	family gpuFinderResidentFamily,
) error {
	if err := recorder.Fill(
		resident.finderFamilySelect, gpuFinderFamilySelectChannel*4, 4,
		uint32(family.channel),
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU finder family channel: %w", err)
	}
	var noColor uint32
	if family.noSourceColorVerdict {
		noColor = 1
	}
	if err := recorder.Fill(
		resident.finderFamilySelect, gpuFinderFamilySelectNoColor*4, 4, noColor,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU finder family verdict rule: %w", err)
	}
	if err := recorder.Barrier(resident.finderFamilySelect); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder family select: %w", err)
	}
	return nil
}

// gpuFinderResidentFamily is one wire family's resident traversal identity: the
// mask channel its signature seeks on, and whether its chain leaves FP1 and FP2
// candidates without a source-RGB verdict for the assembly to judge.
type gpuFinderResidentFamily struct {
	channel              int
	noSourceColorVerdict bool
	// follows marks a family the batch weighs after another one on the same
	// masks. Its retry directions end when the leading family settles, which is
	// the host ladder's rule: the frame is walked once per family, so a
	// direction the leading family has already answered is not walked again.
	follows bool
}

var gpuFinderCurrentResidentFamily = gpuFinderResidentFamily{
	channel: currentFamilySeekChannel,
}

// finderFamilyState is the accumulation one family's traversal owns across the
// prepared passes: its decision and the two indirect gates that suppress later
// passes, the pools the corner completion searches, and the corner record. Two
// families share one workspace, so a traversal switch parks one family's state
// and brings the other's back rather than duplicating every binding.
// Where the two buffers a parked family is asked about sit in that list: its
// decision record, and the gate its decision wrote.
const (
	gpuFinderFamilyStateDecision = 0
	gpuFinderFamilyStateGate     = 1
)

func (resident *gpuResidentBinarizer) finderFamilyState() []*vulki.Buffer {
	return []*vulki.Buffer{
		resident.finderDecision,
		resident.finderDecisionIndirect,
		resident.finderRowIndirect,
		resident.familyPool,
		resident.familyPoolRecord,
		resident.contextualGroups,
		resident.contextualGroupsRecord,
		resident.contextualPool,
		resident.contextualPoolRecord,
		resident.cornerRecord,
	}
}

// ensureFinderFamilyParkLocked allocates one family's park area. It is
// allocated only for a locate that actually weighs two families.
func (resident *gpuResidentBinarizer) ensureFinderFamilyParkLocked(slot int) error {
	if resident.finderFamilyPark[slot] != nil {
		return nil
	}
	live := resident.finderFamilyState()
	park := make([]*vulki.Buffer, 0, len(live))
	for _, buffer := range live {
		if buffer == nil {
			return fmt.Errorf("jabcode: resident GPU finder family state is incomplete")
		}
		parked, err := resident.device.NewBuffer(buffer.Size())
		if err != nil {
			for _, made := range park {
				_ = made.Close()
			}
			return fmt.Errorf("jabcode: allocate resident GPU finder family park: %w", err)
		}
		park = append(park, parked)
		if resident.binarizer.onRetainedAllocation != nil {
			resident.binarizer.onRetainedAllocation(buffer.Size())
		}
	}
	resident.finderFamilyPark[slot] = park
	return nil
}

// recordFinderFamilyPark moves the live traversal state into one family's park
// area, and recordFinderFamilyResume brings it back. Two families share one
// workspace, so a switch parks one accumulation and resumes the other rather
// than duplicating every buffer and binding. Neither family can then read or
// suppress the other's decision, which is what lets one command graph weigh
// both.
func (resident *gpuResidentBinarizer) recordFinderFamilyPark(
	recorder *vulki.Recorder, slot int,
) error {
	return resident.recordFinderFamilyMove(recorder, slot, true)
}

func (resident *gpuResidentBinarizer) recordFinderFamilyResume(
	recorder *vulki.Recorder, slot int,
) error {
	return resident.recordFinderFamilyMove(recorder, slot, false)
}

// parkedSecondFamilyDecision is the decision buffer the second family's state
// sits in while the leading family is live, which is when every shared
// preparation stage runs. A build with no second family answers with the live
// decision, so a stage reading both sees one family twice rather than a buffer
// that is never written.
func (resident *gpuResidentBinarizer) parkedSecondFamilyDecision() *vulki.Buffer {
	if park := resident.finderFamilyPark[1]; len(park) > 0 {
		return park[gpuFinderFamilyStateDecision]
	}
	return resident.finderDecision
}

// parkedLeadingFamilyGate is the current family's traversal gate while the
// second family is live, which is the host ladder's stop condition seen from
// the device: zero once that family has a consistent quad. A build with no
// second family answers with the live gate, which asks the question of itself.
func (resident *gpuResidentBinarizer) parkedLeadingFamilyGate() *vulki.Buffer {
	if park := resident.finderFamilyPark[0]; len(park) > 0 {
		return park[gpuFinderFamilyStateGate]
	}
	return resident.finderDecisionIndirect
}

func (resident *gpuResidentBinarizer) recordFinderFamilyMove(
	recorder *vulki.Recorder, slot int, park bool,
) error {
	live := resident.finderFamilyState()
	for index, buffer := range live {
		parked := resident.finderFamilyPark[slot][index]
		from, to := parked, buffer
		if park {
			from, to = buffer, parked
		}
		if err := recorder.Copy(to, 0, from, 0, from.Size()); err != nil {
			return fmt.Errorf("jabcode: move resident GPU finder family state: %w", err)
		}
	}
	return recorder.Barrier(live...)
}

func (resident *gpuResidentBinarizer) ensureFinderFoldControlLocked() error {
	if resident.finderFoldControlBindings != nil {
		return nil
	}
	kernel, err := resident.kernels.finderFoldControl()
	if err != nil {
		return err
	}
	if err := resident.ensureFinderFamilySelectLocked(); err != nil {
		return err
	}
	cursor, err := resident.device.NewBuffer(4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold cursor: %w", err)
	}
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, resident.binarizer.params),
		vulki.BindBuffer(1, cursor),
		vulki.BindBuffer(2, resident.foldParams),
		vulki.BindBuffer(3, resident.assemblyParams),
		vulki.BindBuffer(4, resident.familyPoolParams),
		vulki.BindBuffer(5, resident.groupParams),
		vulki.BindBuffer(6, resident.contextualParams),
		vulki.BindBuffer(7, resident.cornerParams),
		vulki.BindBuffer(8, resident.finderFamilySelect),
	)
	if err != nil {
		_ = cursor.Close()
		return fmt.Errorf("jabcode: bind resident GPU finder fold control: %w", err)
	}
	resident.finderFoldCursor = cursor
	resident.finderFoldControlBindings = bindings
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(4)
	}
	return nil
}

func (resident *gpuResidentBinarizer) resetFinderDecision(
	recorder *vulki.Recorder,
) error {
	if err := recorder.Fill(
		resident.finderDecision, 0, gpuFinderDecisionWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU finder decision: %w", err)
	}
	if err := recorder.Fill(
		resident.finderDecisionIndirect, 0, gpuFinderDecisionIndirectWords*4, 1,
	); err != nil {
		return fmt.Errorf("jabcode: start resident GPU finder decision: %w", err)
	}
	if err := recorder.Fill(
		resident.finderRowIndirect, 0, gpuFinderDecisionIndirectWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU row decision: %w", err)
	}
	if err := recorder.Barrier(
		resident.finderDecision, resident.finderDecisionIndirect,
		resident.finderRowIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder decision reset: %w", err)
	}
	return nil
}

func (resident *gpuResidentBinarizer) recordFinderDecision(
	recorder *vulki.Recorder,
	indirect *vulki.Buffer,
) error {
	var err error
	if indirect == nil {
		err = recorder.Dispatch(
			resident.finderDecisionKernel,
			resident.finderDecisionBindings,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		)
	} else {
		err = recorder.DispatchIndirect(
			resident.finderDecisionKernel,
			resident.finderDecisionBindings,
			indirect,
			0,
		)
	}
	if err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU finder decision: %w", err)
	}
	if err := recorder.Barrier(
		resident.finderDecision, resident.finderDecisionIndirect,
		resident.finderRowIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder decision: %w", err)
	}
	return nil
}

func (resident *gpuResidentBinarizer) setFinderDecisionMode(
	recorder *vulki.Recorder,
	mode uint32,
) error {
	if err := recorder.Fill(
		resident.finderDecision, gpuFinderDecisionMode*4, 4, mode,
	); err != nil {
		return fmt.Errorf("jabcode: set resident GPU finder decision mode: %w", err)
	}
	if err := recorder.Barrier(resident.finderDecision); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder decision mode: %w", err)
	}
	return nil
}

func gpuDirectionalFoldSource(
	bindings *vulki.BindingSet,
	slot int,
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
		RequiredMax: gpuFinderDirectionalCapacity,
	}
}

func (resident *gpuResidentBinarizer) recordFinderImageDecision(
	recorder *vulki.Recorder,
	family gpuFinderResidentFamily,
	rowBindings *vulki.BindingSet,
	directionalBindings *vulki.BindingSet,
	passIndirect *vulki.Buffer,
	pass uint32,
	afterRow func(*vulki.Recorder) error,
	afterPass func(*vulki.Recorder) error,
) error {
	if err := resident.recordFinderFamilySelect(recorder, family); err != nil {
		return err
	}
	if err := recorder.Fill(resident.finderDirectionalCursor, 0, 4, 0); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU directional cursor: %w", err)
	}
	if err := recorder.Fill(resident.finderFoldCursor, 0, 4, 0); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU finder fold cursor: %w", err)
	}
	if err := recorder.Fill(
		resident.finderDecision, gpuFinderDecisionPassInput*4, 4, pass,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU finder pass: %w", err)
	}
	// An inactive prepared pass skips the row decision that normally writes
	// this gate. Clearing it here prevents a prior pass from launching a column
	// scan over masks the inactive pass did not produce.
	if err := recorder.Fill(
		resident.finderRowIndirect, 0, gpuFinderDecisionIndirectWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU row decision: %w", err)
	}
	if err := recorder.Barrier(
		resident.finderDirectionalCursor,
		resident.finderFoldCursor,
		resident.finderRowIndirect,
		resident.finderDecision,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder traversal reset: %w", err)
	}
	if err := resident.setFinderDecisionMode(recorder, gpuFinderDecisionModeRow); err != nil {
		return err
	}
	if err := resident.recordResidentFinderOutcomes(
		recorder, []*vulki.BindingSet{rowBindings}, passIndirect,
	); err != nil {
		return err
	}
	if err := resident.recordFinderDecision(recorder, passIndirect); err != nil {
		return err
	}
	if err := resident.setFinderDecisionMode(
		recorder, gpuFinderDecisionModeRowVertical,
	); err != nil {
		return err
	}
	if err := resident.binarizer.recordResidentDirectionalSweep(
		recorder, resident.directionalBindingsFor(family, 0),
		resident.finderDirectionalCursor, 0, family.channel,
	); err != nil {
		return err
	}
	if err := resident.recordResidentFinderOutcomes(
		recorder, []*vulki.BindingSet{rowBindings, directionalBindings},
		resident.finderRowIndirect,
	); err != nil {
		return err
	}
	if err := resident.recordFinderDecision(recorder, resident.finderRowIndirect); err != nil {
		return err
	}
	if afterRow != nil {
		if err := afterRow(recorder); err != nil {
			return err
		}
	}
	if err := resident.setFinderDecisionMode(recorder, gpuFinderDecisionModeRetry); err != nil {
		return err
	}
	for slot := 1; slot < gpuFinderDirectionalBatchMax; slot++ {
		if err := resident.binarizer.recordResidentDirectionalSweep(
			recorder, resident.directionalBindingsFor(family, slot),
			resident.finderDirectionalCursor, slot, family.channel,
		); err != nil {
			return err
		}
		if err := resident.recordResidentFinderOutcomes(
			recorder, []*vulki.BindingSet{directionalBindings},
			resident.finderDecisionIndirect,
		); err != nil {
			return err
		}
		if err := resident.recordFinderDecision(
			recorder, resident.finderDecisionIndirect,
		); err != nil {
			return err
		}
	}
	if afterPass != nil {
		if err := afterPass(recorder); err != nil {
			return err
		}
	}
	return nil
}

// FoldLocateBatchResident runs the row preview, its conditional row-plus-column
// fold, and the five retry folds in host traversal order without exposing an
// intermediate selection. The row decision suppresses the column scan itself
// when its type counts do not call for one, while the retained consistency
// decision suppresses each later retry scan, chain and fold. Every retained
// geometry and wire interpretation then reaches primary admission before one
// fixed result batch crosses to the host.
func (resident *gpuResidentBinarizer) FoldLocateBatchResident(
	variants []wire.Variant,
	quit func() bool,
) ([]PrimaryBatchAttempt, error) {
	out, err := resident.foldLocateBatchResident(variants, quit, nil, nil, 0)
	if err != nil {
		return nil, err
	}
	attempts, state, err := gpuPrimaryBatchResults(out, variants)
	if err != nil {
		return nil, err
	}
	if state.Decline != 0 {
		return nil, fmt.Errorf("jabcode: resident GPU primary batch declined (%#x)", state.Decline)
	}
	return attempts, nil
}

// foldLocateBatchResidentInto leaves one level's fixed batch in a shared
// device allocation. The pyramid joins all level sections before its only
// host-facing result transfer.
func (resident *gpuResidentBinarizer) foldLocateBatchResidentInto(
	variants []wire.Variant,
	quit func() bool,
	preparer *gpuFinderPassPreparer,
	destination *vulki.Buffer,
	offset uint64,
) error {
	_, err := resident.foldLocateBatchResident(variants, quit, preparer, destination, offset)
	return err
}

func (resident *gpuResidentBinarizer) foldLocateBatchResident(
	variants []wire.Variant,
	quit func() bool,
	preparer *gpuFinderPassPreparer,
	destination *vulki.Buffer,
	offset uint64,
) ([]byte, error) {
	if len(variants) < 1 || len(variants) > 2 {
		return nil, fmt.Errorf("jabcode: resident GPU primary batch needs one or two wire variants")
	}
	for _, variant := range variants {
		switch variant {
		case wire.ISO23634, wire.ISOHighColor, wire.CurrentC:
		default:
			return nil, fmt.Errorf("jabcode: resident GPU primary batch does not cover variant %d", variant)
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
	shares := passCount * gpuFinderPoolSharesPerPass
	resident.finderPoolShares = 0
	if shares > gpuFinderFamilyPoolMaxShares {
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
	// The park has to exist before anything binds it, and two stages do: the
	// retry control reads the parked decision to learn the other family's
	// demand, and a following family's sweeps read the parked gate to learn
	// when the leading family has settled.
	second := bsiFamilyFinderEnabled
	if second {
		for slot := range resident.finderFamilyPark {
			if err := resident.ensureFinderFamilyParkLocked(slot); err != nil {
				return nil, err
			}
		}
	}
	if err := resident.ensureFinderDirectionalControlLocked(); err != nil {
		return nil, err
	}
	if err := resident.ensureFinderGeometryLocked(); err != nil {
		return nil, err
	}
	if preparer != nil {
		if preparer.resident != resident || preparer.width <= 0 || preparer.height <= 0 {
			return nil, fmt.Errorf("jabcode: resident GPU primary batch has no retry preparer")
		}
		if err := preparer.ensureRetryControl(); err != nil {
			return nil, err
		}
	}
	directionalOutcomes := resident.binarizer.dirBatchOutcomes
	directionalSummaries := resident.binarizer.dirBatchSummary
	if directionalOutcomes == nil || directionalSummaries == nil {
		return nil, fmt.Errorf("jabcode: resident GPU finder decision has no directional outcomes")
	}
	rowBindings, err := resident.newFinderAssemblyCountBindings(
		rowOutcomes, rowSummaries,
	)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = rowBindings.Close()
	}()
	directionalBindings, err := resident.newFinderAssemblyCountBindings(
		directionalOutcomes, directionalSummaries,
	)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = directionalBindings.Close()
	}()
	rowSource := gpuFinderFoldSource{
		Bindings:    rowBindings,
		Base:        currentFamilySeekChannel * gpuRowCompactCapacity,
		Count:       gpuRowCompactCapacity,
		Stride:      gpuRowCompactWords,
		DeviceCount: true,
		CountOffset: currentFamilySeekChannel*gpuRowSummaryWords +
			gpuRowSummaryCompacted,
		RequiredAt: currentFamilySeekChannel*gpuRowSummaryWords +
			gpuRowSummaryOverflow,
		RequiredMax: 0,
	}
	verticalSource := gpuDirectionalFoldSource(directionalBindings, 0)
	if err := validateGPUFinderFoldSources([]gpuFinderFoldSource{rowSource}); err != nil {
		return nil, err
	}
	if err := validateGPUFinderFoldSources(
		[]gpuFinderFoldSource{rowSource, verticalSource},
	); err != nil {
		return nil, err
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create resident GPU finder decision recorder: %w", err)
	}
	defer recorder.Abort()
	resident.poolsStale = true
	resident.invalidateFinderPoolMirror()
	for _, buffer := range []*vulki.Buffer{
		resident.familyPoolRecord,
		resident.contextualPoolRecord,
	} {
		if err := recorder.Fill(buffer, 0, buffer.Size(), 0); err != nil {
			return nil, fmt.Errorf("jabcode: clear resident GPU locate accumulation: %w", err)
		}
	}
	if err := recorder.Barrier(
		resident.familyPoolRecord,
		resident.contextualPoolRecord,
	); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize resident GPU locate reset: %w", err)
	}
	if err := resident.resetFinderDecision(recorder); err != nil {
		return nil, err
	}
	// The batch is cleared before the passes rather than after them: a second
	// family publishes its decision into the batch as each pass weighs it.
	if err := recorder.Fill(
		resident.primaryResult, 0, gpuPrimaryResultBatchWords*4, 0,
	); err != nil {
		return nil, fmt.Errorf("jabcode: clear resident GPU primary result batch: %w", err)
	}
	if err := recorder.Barrier(resident.primaryResult); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize resident GPU primary result batch: %w", err)
	}
	resident.finderPoolShares += shares
	var captureAverageRow func(*vulki.Recorder) error
	var captureAverageDecision func(*vulki.Recorder) error
	var capturePassResult func(*vulki.Recorder) error
	if preparer != nil {
		captureAverageRow = func(recorder *vulki.Recorder) error {
			return preparer.recordRetryControl(
				recorder, gpuFinderRetryStageCaptureAverageRow,
			)
		}
		capturePassResult = func(recorder *vulki.Recorder) error {
			return preparer.recordRetryControl(
				recorder, gpuFinderRetryStageCapturePassResult,
			)
		}
		captureAverageDecision = func(recorder *vulki.Recorder) error {
			if err := preparer.recordRetryControl(
				recorder, gpuFinderRetryStageCaptureAverageDecision,
			); err != nil {
				return err
			}
			return capturePassResult(recorder)
		}
	}
	// The second family weighs the same prepared passes on the same masks, so
	// its traversal follows each of the current family's rather than running
	// after them all, when only the last pass's masks would still exist.
	if second {
		// The park the second family resumes from on its first pass has to be
		// the same reset state the current family starts from.
		if err := resident.recordFinderFamilyPark(recorder, 1); err != nil {
			return nil, err
		}
	}
	runPass := func(
		passIndirect *vulki.Buffer,
		pass uint32,
		afterRow func(*vulki.Recorder) error,
		afterPass func(*vulki.Recorder) error,
	) error {
		if err := resident.recordFinderImageDecision(
			recorder, gpuFinderCurrentResidentFamily,
			rowBindings, directionalBindings, passIndirect, pass,
			afterRow, afterPass,
		); err != nil {
			return err
		}
		if !second {
			return nil
		}
		if err := resident.recordFinderFamilyPark(recorder, 0); err != nil {
			return err
		}
		if err := resident.recordFinderFamilyResume(recorder, 1); err != nil {
			return err
		}
		// Admission is each family's own: the second family records which
		// prepared passes it actually weighed into its own decision, so its
		// coverage verdict never rests on the first family's. What stays the
		// first family's is the retry seed, the survivors the average retry
		// centres its windows on.
		if err := resident.recordFinderImageDecision(
			recorder, gpuFinderBSIResidentFamily,
			rowBindings, directionalBindings, passIndirect, pass,
			nil, capturePassResult,
		); err != nil {
			return err
		}
		if err := recorder.Copy(
			resident.primaryResult, uint64(gpuPrimaryResultBSIStatus*4),
			resident.finderDecision, 0, gpuPrimaryResultBSIWords*4,
		); err != nil {
			return fmt.Errorf("jabcode: publish resident GPU second family decision: %w", err)
		}
		if err := recorder.Barrier(resident.primaryResult); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU second family decision: %w", err)
		}
		if err := resident.recordFinderFamilyPark(recorder, 1); err != nil {
			return err
		}
		return resident.recordFinderFamilyResume(recorder, 0)
	}
	if err := runPass(nil, 0, captureAverageRow, captureAverageDecision); err != nil {
		return nil, err
	}
	if preparer != nil {
		if err := preparer.recordRetryControl(
			recorder, gpuFinderRetryStageSelectAverage,
		); err != nil {
			return nil, err
		}
		if err := preparer.recordAverageBatchRetry(recorder); err != nil {
			return nil, err
		}
		if err := runPass(
			resident.finderDecisionIndirect,
			1,
			func(recorder *vulki.Recorder) error {
				return preparer.recordRetryControl(
					recorder, gpuFinderRetryStageCaptureSurvivors,
				)
			},
			capturePassResult,
		); err != nil {
			return nil, err
		}
		if err := preparer.recordRetryControl(
			recorder, gpuFinderRetryStageSelectPitch,
		); err != nil {
			return nil, err
		}
		if err := preparer.recordPitchScheduleBatch(recorder); err != nil {
			return nil, err
		}
		for retry := finderRetryDescreenFirst; retry <= finderRetryPrintSecond; retry++ {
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
				resident.finderDecisionIndirect,
				uint32(retry+2),
				func(recorder *vulki.Recorder) error {
					return preparer.recordRetryControl(
						recorder, gpuFinderRetryStageCaptureSurvivors,
					)
				},
				capturePassResult,
			); err != nil {
				return nil, err
			}
			if retry != finderRetryPrintSecond {
				if err := preparer.recordRetryControl(
					recorder, gpuFinderRetryStageSelectPitch,
				); err != nil {
					return nil, err
				}
			}
		}
	}
	resident.sampledGrid = nil
	resident.payloadControlReady = false
	if err := resident.recordMetadataRows(recorder); err != nil {
		return nil, err
	}
	for geometry := 0; geometry <= gpuFinderDecisionMaxAlts; geometry++ {
		if quit != nil && quit() {
			return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording geometry")
		}
		if err := recorder.Fill(
			resident.finderDecision, uint64(gpuFinderDecisionGeometry*4), 4, uint32(geometry),
		); err != nil {
			return nil, fmt.Errorf("jabcode: select resident GPU finder geometry: %w", err)
		}
		if err := recorder.Barrier(resident.finderDecision); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize resident GPU finder geometry selection: %w", err)
		}
		if err := resident.recordFinderGeometrySample(recorder); err != nil {
			return nil, err
		}
		for variantSlot, variant := range variants {
			if quit != nil && quit() {
				return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording payloads")
			}
			slot := geometry*2 + variantSlot
			if err := resident.recordMetadataWalkReady(
				recorder, variant, slot, true, resident.finderGeometryIndirect,
			); err != nil {
				return nil, err
			}
			if err := resident.recordPayloadCorrection(
				recorder, nil, resident.finderGeometryIndirect,
				geometry == 0 && variantSlot == 0,
			); err != nil {
				return nil, err
			}
		}
		for variantSlot, variant := range variants {
			if quit != nil && quit() {
				return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled while recording alignment retries")
			}
			directSlot := geometry*2 + variantSlot
			if err := resident.recordResidentAlignmentRetry(recorder, variant, directSlot); err != nil {
				return nil, err
			}
			alignmentSlot := gpuPrimaryResultDirectSlots + directSlot
			if err := resident.recordMetadataWalkReady(
				recorder, variant, alignmentSlot, true, resident.alignIndirect,
			); err != nil {
				return nil, err
			}
			if err := resident.recordPayloadCorrection(
				recorder, nil, resident.alignIndirect, false,
			); err != nil {
				return nil, err
			}
		}
	}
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
	if quit != nil && quit() {
		return nil, fmt.Errorf("jabcode: GPU primary batch was cancelled before submission")
	}
	var out []byte
	if destination != nil {
		if offset > destination.Size() ||
			uint64(gpuPrimaryResultBatchBytes) > destination.Size()-offset {
			return nil, fmt.Errorf("jabcode: GPU pyramid primary result section exceeds its buffer")
		}
		if err := recorder.Copy(
			destination, offset, resident.primaryResult, 0, gpuPrimaryResultBatchBytes,
		); err != nil {
			return nil, fmt.Errorf("jabcode: join resident GPU primary result batch: %w", err)
		}
	} else {
		out = make([]byte, gpuPrimaryResultBatchBytes)
		phaseprobe.Count("download.primary_result_batch", len(out))
		if err := recorder.Download(resident.primaryResult, 0, out); err != nil {
			return nil, fmt.Errorf("jabcode: record resident GPU primary result batch download: %w", err)
		}
	}
	if err := recorder.SubmitAndWait(); err != nil {
		// A failed submission can have merged an unknown prefix of the batch.
		// Do not let a later locate treat that partial union as valid evidence.
		resident.poolsStale = true
		resident.permutationCacheDirty = true
		resident.ldpcMatrixCacheDirty = true
		return nil, fmt.Errorf("jabcode: run resident GPU locate and primary batch: %w", err)
	}
	resident.permutationCacheDirty = false
	resident.ldpcMatrixCacheDirty = false
	resident.metadataRowsReady = true
	resident.poolsStale = false
	return out, nil
}
