//go:build !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
)

//go:embed shaders/finder_fold.wgsl
var finderFoldWGSL string

//go:embed shaders/finder_sort.wgsl
var finderSortWGSL string

//go:embed shaders/finder_select.wgsl
var finderSelectWGSL string

//go:embed shaders/finder_candidates.wgsl
var finderCandidatesWGSL string

//go:embed shaders/finder_pool.wgsl
var finderPoolWGSL string

//go:embed shaders/finder_corner.wgsl
var finderCornerWGSL string

//go:embed shaders/finder_seek.wgsl
var finderSeekWGSL string

// gpuFinderSeekSource is the seek kernel with the list bound and corner
// sources it shares with the host, and the cross-check machines it walks.
func gpuFinderSeekSource() string {
	return fmt.Sprintf(
		"const MAX_FINDER_PATTERNS: u32 = %du;\n"+
			"const SOURCE_CONSTRUCTED: u32 = %du;\n"+
			"const SOURCE_SOUGHT: u32 = %du;\n",
		maxFinderPatterns, CornerConstructed, CornerSought,
	) + finderSeekWGSL + finderChainMachinesWGSL
}

//go:embed shaders/finder_decision.wgsl
var finderDecisionWGSL string

//go:embed shaders/finder_fold_control.wgsl
var finderFoldControlWGSL string

// gpuFinderFamilyPoolSlots bounds the complete locate, not one prepared image.
// Every pass can accumulate the row preview, a conditional row-plus-vertical
// result, and the five remaining directions. The two row results usually merge,
// but capacity cannot assume that averaging left every centre within the later
// pool merge's asymmetric tolerance.
const gpuFinderPoolSharesPerPass = finderScanDirectionCount + 1
const gpuFinderFamilyPoolMaxShares = maxFinderPreparedPasses * gpuFinderPoolSharesPerPass

const gpuFinderFamilyPoolSlots = gpuFinderFamilyPoolMaxShares * (maxFinderPatterns - 1)

// gpuFinderFoldSlots covers the row and required vertical-rescan regions in
// one assembly. The ordering network needs a power of two and sorts only the
// actual count's padded prefix, so the larger backing bound costs memory but
// does not enlarge ordinary sorts.
const gpuFinderFoldSlots = 131072

// Record and record layout, matching finder_fold.wgsl.
const (
	gpuFinderFoldCandidateWords = 6
	gpuFinderFoldPatternWords   = 6
	gpuFinderFoldRecordWords    = 16
	gpuFinderFoldParamWords     = 8

	gpuFinderFoldRecordTotal          = 0
	gpuFinderFoldRecordTypeCount      = 1
	gpuFinderFoldRecordDropped        = 5
	gpuFinderFoldRecordWeakTotal      = 6
	gpuFinderFoldRecordConsumed       = 7
	gpuFinderFoldRecordCrossSurvivors = 8
)

// Assembly record layout, matching finder_candidates.wgsl.
const (
	gpuFinderAssemblyParamWords  = 12
	gpuFinderAssemblyRecordWords = 4
	gpuFinderAssemblyCount       = 0
	gpuFinderAssemblyDeferred    = 1
	gpuFinderAssemblyInvalid     = 2
)

// Pool parameter and record layout, matching finder_pool.wgsl.
const (
	gpuFinderPoolParamWords = 4
	gpuFinderPoolWords      = 4

	gpuFinderPoolCount    = 0
	gpuFinderPoolDropped  = 1
	gpuFinderPoolTypeMask = 2

	gpuFinderPoolModeReplace = 0
	gpuFinderPoolModeAverage = 1
)

// Corner parameter and record layout, matching finder_corner.wgsl.
const (
	gpuFinderCornerParamWords = 4
	gpuFinderCornerWords      = 64

	gpuFinderCornerSource       = 0
	gpuFinderCornerMiss         = 1
	gpuFinderCornerOK           = 2
	gpuFinderCornerAlternatives = 3
	gpuFinderCornerPattern      = 4
	gpuFinderCornerAlternative  = 16
)

// Selection record layout, matching finder_select.wgsl.
const (
	gpuFinderSelectPreprune    = 0
	gpuFinderSelectPreselect   = 4
	gpuFinderSelectSelected    = 8
	gpuFinderSelectMissing     = 12
	gpuFinderSelectPatterns    = 16
	gpuFinderSelectPrePatterns = 40
	gpuFinderSelectWords       = 64
)

// gpuFinderFoldRetainedBytes is what the fold holds on the device for the life
// of a route context.
const gpuFinderFoldRetainedBytes = (gpuFinderFoldParamWords +
	gpuFinderFoldSlots*gpuFinderFoldCandidateWords +
	maxFinderPatterns*gpuFinderFoldPatternWords + gpuFinderFoldRecordWords +
	gpuFinderSelectWords +
	maxContextualFinderSeeds*gpuFinderFoldPatternWords +
	gpuFinderAssemblyParamWords + gpuFinderAssemblyRecordWords +
	3*gpuFinderPoolParamWords + 3*gpuFinderPoolWords +
	gpuFinderFamilyPoolSlots*gpuFinderFoldPatternWords +
	maxContextualFinderSeeds*gpuFinderFoldPatternWords +
	maxContextualFinderCandidates*gpuFinderFoldPatternWords +
	gpuFinderCornerParamWords + gpuFinderCornerWords) * 4

// initializeFinderFold allocates the fold's buffers and compiles its kernel
// with the rest of the resident stage set.
func (resident *gpuResidentBinarizer) initializeFinderFold() error {
	var err error
	resident.foldParams, err = resident.device.NewBuffer(gpuFinderFoldParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold parameters: %w", err)
	}
	resident.foldCandidates, err = resident.device.NewBuffer(
		gpuFinderFoldSlots * gpuFinderFoldCandidateWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold candidates: %w", err)
	}
	resident.foldPatterns, err = resident.device.NewBuffer(
		maxFinderPatterns * gpuFinderFoldPatternWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold patterns: %w", err)
	}
	resident.foldRecord, err = resident.device.NewBuffer(gpuFinderFoldRecordWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder fold record: %w", err)
	}
	resident.foldSelection, err = resident.device.NewBuffer(gpuFinderSelectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder selection: %w", err)
	}
	// The decision record and its two indirect controls are allocated here
	// rather than with the decision kernel. Stages outside the decision bind
	// them first - the pitch schedule takes finderDecisionIndirect - and a
	// lazily created buffer is nil at that point, which the binding layer
	// reports as a cross-device buffer instead of a missing one. Only the
	// pipeline stays lazy, which is what the cost of laziness was ever about.
	resident.finderDecision, err = resident.device.NewBuffer(gpuFinderDecisionWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder decision: %w", err)
	}
	resident.finderDecisionIndirect, err = resident.device.NewBuffer(
		gpuFinderDecisionIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder decision control: %w", err)
	}
	resident.finderRowIndirect, err = resident.device.NewBuffer(
		gpuFinderDecisionIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU row decision control: %w", err)
	}
	if resident.binarizer != nil && resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(gpuFinderDecisionRetainedBytes)
	}
	resident.foldWeak, err = resident.device.NewBuffer(
		maxContextualFinderSeeds * gpuFinderFoldPatternWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder weak seeds: %w", err)
	}
	resident.assemblyParams, err = resident.device.NewBuffer(gpuFinderAssemblyParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder assembly parameters: %w", err)
	}
	resident.assemblyRecord, err = resident.device.NewBuffer(gpuFinderAssemblyRecordWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder assembly record: %w", err)
	}
	for _, params := range []**vulki.Buffer{
		&resident.familyPoolParams, &resident.groupParams, &resident.contextualParams,
	} {
		*params, err = resident.device.NewBuffer(gpuFinderPoolParamWords * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate resident GPU finder pool parameters: %w", err)
		}
	}
	resident.contextualGroups, err = resident.device.NewBuffer(
		maxContextualFinderSeeds * gpuFinderFoldPatternWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder seed groups: %w", err)
	}
	resident.contextualGroupsRecord, err = resident.device.NewBuffer(gpuFinderPoolWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder seed group record: %w", err)
	}
	resident.contextualPool, err = resident.device.NewBuffer(
		maxContextualFinderCandidates * gpuFinderFoldPatternWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder contextual pool: %w", err)
	}
	resident.contextualPoolRecord, err = resident.device.NewBuffer(gpuFinderPoolWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder contextual pool record: %w", err)
	}
	resident.familyPool, err = resident.device.NewBuffer(
		gpuFinderFamilyPoolSlots * gpuFinderFoldPatternWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder family pool: %w", err)
	}
	resident.familyPoolRecord, err = resident.device.NewBuffer(gpuFinderPoolWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder family pool record: %w", err)
	}
	resident.cornerParams, err = resident.device.NewBuffer(gpuFinderCornerParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder corner parameters: %w", err)
	}
	resident.cornerRecord, err = resident.device.NewBuffer(gpuFinderCornerWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder corner record: %w", err)
	}
	resident.assemblyKernel, err = resident.kernels.finderCandidates()
	if err != nil {
		return err
	}
	resident.poolKernel, err = resident.kernels.finderPool()
	if err != nil {
		return err
	}
	resident.cornerKernel, err = resident.kernels.finderCorner()
	if err != nil {
		return err
	}
	resident.seekKernel, err = resident.kernels.finderSeek()
	if err != nil {
		return err
	}
	resident.foldKernel, err = resident.kernels.finderFold()
	if err != nil {
		return err
	}
	resident.sortKernel, err = resident.kernels.finderSort()
	if err != nil {
		return err
	}
	resident.selectKernel, err = resident.kernels.finderSelect()
	if err != nil {
		return err
	}
	return nil
}

// newFinderAssemblyBindings binds the candidate assembly over one outcome
// buffer. The buffer is the caller's because the compacted outcomes stay where
// the chain wrote them: the batched retry keeps a region per direction, a
// single sweep keeps one, and neither is copied here.
func (resident *gpuResidentBinarizer) newFinderAssemblyBindings(
	lane *gpuFinderLane,
	outcomes *vulki.Buffer,
) (*vulki.BindingSet, error) {
	return resident.newFinderAssemblyCountBindings(lane, outcomes, outcomes)
}

// newFinderAssemblyCountBindings lets an assembly source take its length from
// an earlier device stage. A host-counted source binds the outcome buffer in
// both positions because the count binding is unreachable in that mode.
// The assembly is a lane's stage. Only the outcomes and their counts are
// shared, being what the scan and chain already produced; binding it over
// another lane's parameters would have one family's fold control configure it
// while it filled the other's candidates.
func (resident *gpuResidentBinarizer) newFinderAssemblyCountBindings(
	lane *gpuFinderLane,
	outcomes, counts *vulki.Buffer,
) (*vulki.BindingSet, error) {
	if err := finderLaneManifest(
		lane, "assembly", []*vulki.Buffer{outcomes, counts},
		lane.assemblyParams, outcomes, lane.foldCandidates,
		lane.foldParams, lane.assemblyRecord, counts,
	); err != nil {
		return nil, err
	}
	bindings, err := resident.assemblyKernel.NewBindings(
		vulki.BindBuffer(0, lane.assemblyParams),
		vulki.BindBuffer(1, outcomes),
		vulki.BindBuffer(2, lane.foldCandidates),
		vulki.BindBuffer(3, lane.foldParams),
		vulki.BindBuffer(4, lane.assemblyRecord),
		vulki.BindBuffer(5, counts),
	)
	if err != nil {
		return nil, fmt.Errorf("jabcode: bind resident GPU finder assembly: %w", err)
	}
	return bindings, nil
}

// gpuFinderFoldCandidate is one admitted candidate in the terms the fold reads.
// The chain's flags are not among them: a candidate reaching the fold has
// already passed them, so carrying them further would only invite the fold to
// second-guess a decision made where the evidence was.
type gpuFinderFoldCandidate struct {
	Typ        int
	Direction  int
	Centre     core.PointF
	ModuleSize float64
}

// gpuFinderFoldSelection is what the selection stage made of the folded list:
// the four chosen patterns, the four the prune saw, and the counters the scan
// stats record. Pre is kept because what the prune removes cannot be recovered
// afterwards, and "a true corner was deleted for being rarer than a background
// blob" is indistinguishable from "the corner was never found" without it.
type gpuFinderFoldSelection struct {
	Patterns  [4]FinderPattern
	Pre       [4]FinderPattern
	Preprune  [4]int
	Preselect [4]int
	Selected  [4]int
	Missing   int
}

// gpuFinderFoldResult is the merged pattern list and the counts the caller
// tracks alongside it.
type gpuFinderFoldResult struct {
	Patterns  []FinderPattern
	Weak      []FinderPattern
	Selection gpuFinderFoldSelection
	TypeCount [4]int
	// FamilyPool is the union of folded candidates over the directions run
	// since the last reset, and PoolTypes the finder types in it. PoolDropped
	// counts entries the pool had no room for; the host pool has no bound, so a
	// nonzero drop means the union no longer answers the same question.
	FamilyPool []FinderPattern
	// ContextualPool is the union of grouped weak seeds over the same
	// directions, and PoolTypes the finder types in it - the mask the
	// selection's prune reads to decide whether an absent type was still
	// crossed repeatedly somewhere.
	ContextualPool []FinderPattern
	PoolTypes      [4]bool
	PoolDropped    int
	// Corner is the fourth corner completed from the pool, when exactly one was
	// absent. The local seek that would follow a failed pool search is not on
	// the device: it reads source pixels rather than any list here.
	Corner gpuFinderCornerResult
	// CrossSurvivors counts admitted survivors per type, which is not the same
	// as TypeCount: repeated crossings of one physical finder merge into a
	// single accumulated pattern but each still counts as a survivor.
	CrossSurvivors [4]int
	// Consumed is how far into the candidate sequence the fold got before the
	// stop rule abandoned it, and Deferred counts outcomes whose colour verdict
	// the chain never stamped. Either being nonzero means this route did not
	// see the whole direction.
	Consumed int
	Deferred int
	// InvalidSource means an earlier device stage reported no complete source
	// or a count outside the capacity promised here. Such a fold cannot stand
	// in for the host walk even when its empty selection is well formed.
	InvalidSource bool
	// Dropped counts candidates that found no slot because the list was full.
	// With the consumer's stop applied the fold cannot reach that bound, so a
	// drop means the stop was not in force and the list silently truncated.
	Dropped int
}

// gpuFinderFoldSource is one region of compacted chain outcomes the assembly
// reads: the binding set naming the buffer it lies in, where in that buffer it
// starts, how many records it holds, and how wide one record is. A directional
// slot holds exactly the six-word outcome; a row slot holds those six followed
// by its own fields, and the assembly reads the first six either way.
type gpuFinderFoldSource struct {
	Bindings    *vulki.BindingSet
	Base        int
	Count       int
	Stride      int
	DeviceCount bool
	CountOffset int
	RequiredAt  int
	RequiredMax int
	// NoSourceColorVerdict marks a source whose chain stamps no source-RGB
	// verdict. Without it the assembly defers every FP1 and FP2 survivor such
	// a source produced and declines a direction it judged completely. It
	// lifts only the deferral; a stamped verdict that failed still rejects.
	NoSourceColorVerdict bool
}

func validateGPUFinderFoldSources(sources []gpuFinderFoldSource) error {
	if len(sources) == 0 {
		return fmt.Errorf("jabcode: GPU finder assembly needs at least one source")
	}
	total := 0
	for _, source := range sources {
		if source.Bindings == nil {
			return fmt.Errorf("jabcode: GPU finder assembly source has no bindings")
		}
		if source.Count < 0 {
			return fmt.Errorf("jabcode: GPU finder assembly takes no negative count, got %d",
				source.Count)
		}
		if source.Stride < gpuFinderChainOutcomeWords {
			return fmt.Errorf("jabcode: GPU finder assembly needs a stride of at least %d, got %d",
				gpuFinderChainOutcomeWords, source.Stride)
		}
		if source.DeviceCount &&
			(source.CountOffset < 0 || source.RequiredAt < 0 || source.RequiredMax < 0) {
			return fmt.Errorf("jabcode: GPU finder assembly device count has invalid bounds")
		}
		total += source.Count
	}
	if total > gpuFinderFoldSlots {
		return fmt.Errorf("jabcode: GPU finder assembly takes up to %d outcomes, got %d",
			gpuFinderFoldSlots, total)
	}
	return nil
}

// recordResidentFinderOutcomesLanes records the assembly and fold graph by
// dependency stage across every active family. Sibling dispatches are emitted
// consecutively and one barrier makes all their outputs visible to the next
// stage, so disjoint lanes are eligible to overlap instead of one family
// completing the whole graph before the other starts.
func (resident *gpuResidentBinarizer) recordResidentFinderOutcomesLanes(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
	sources [][]*vulki.BindingSet,
	indirect []*vulki.Buffer,
) error {
	if len(lanes) == 0 || len(sources) != len(lanes) || len(indirect) != len(lanes) {
		return fmt.Errorf("jabcode: resident GPU finder lane fold shape is invalid")
	}
	control, err := resident.kernels.finderFoldControl()
	if err != nil {
		return err
	}
	maxSources := 0
	for index, laneSources := range sources {
		if len(laneSources) == 0 {
			return fmt.Errorf("jabcode: resident GPU finder lane %d has no assembly source", index)
		}
		if len(laneSources) > maxSources {
			maxSources = len(laneSources)
		}
	}
	for sourceIndex := 0; sourceIndex < maxSources; sourceIndex++ {
		configured := make([]*vulki.Buffer, 0, 8*len(lanes))
		for laneIndex, lane := range lanes {
			if sourceIndex >= len(sources[laneIndex]) {
				continue
			}
			if sources[laneIndex][sourceIndex] == nil {
				return fmt.Errorf("jabcode: resident GPU finder lane has no source bindings")
			}
			if err := recorder.Dispatch(
				control, lane.bindings.foldControl,
				vulki.Workgroups{X: 1, Y: 1, Z: 1},
			); err != nil {
				return fmt.Errorf("jabcode: dispatch resident GPU finder fold control: %w", err)
			}
			configured = append(configured,
				lane.foldCursor, lane.foldParams, lane.assemblyParams,
				lane.familyPoolParams, lane.groupParams, lane.contextualParams,
				lane.cornerParams, lane.assemblyRecord,
			)
		}
		if err := recorder.Barrier(configured...); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU finder fold control: %w", err)
		}

		assembled := make([]*vulki.Buffer, 0, 3*len(lanes))
		for laneIndex, lane := range lanes {
			if sourceIndex >= len(sources[laneIndex]) {
				continue
			}
			if err := recordFinderDispatch(
				recorder, resident.assemblyKernel,
				sources[laneIndex][sourceIndex], indirect[laneIndex],
			); err != nil {
				return fmt.Errorf("jabcode: dispatch resident GPU finder assembly: %w", err)
			}
			assembled = append(assembled, lane.foldCandidates, lane.foldParams, lane.assemblyRecord)
		}
		if err := recorder.Barrier(assembled...); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU finder assembly source: %w", err)
		}
	}

	ready := make([]*vulki.Buffer, 0, 8*len(lanes))
	for _, lane := range lanes {
		if err := recorder.Fill(
			lane.contextualGroupsRecord, 0, gpuFinderPoolWords*4, 0,
		); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU finder seed groups: %w", err)
		}
		ready = append(ready,
			lane.foldCandidates, lane.foldParams, lane.assemblyRecord,
			lane.familyPoolParams, lane.groupParams, lane.contextualParams,
			lane.contextualGroupsRecord, lane.cornerParams,
		)
	}
	if err := recorder.Barrier(ready...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder assembly: %w", err)
	}
	if err := resident.recordFinderFoldLanes(recorder, lanes, indirect); err != nil {
		return err
	}
	return resident.recordFinderSeekLanes(recorder, lanes, indirect)
}

// recordFinderSeekLanes confirms a current-family corner the completion left
// constructed against the balanced pixels, as estimateMissingPattern does once
// its pool declines. The historical family's completion has no seek. Each seek
// runs under its lane's fold gate and leaves any other corner as it was.
func (resident *gpuResidentBinarizer) recordFinderSeekLanes(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
	indirect []*vulki.Buffer,
) error {
	written := make([]*vulki.Buffer, 0, len(lanes))
	for index, lane := range lanes {
		if lane.family != gpuFinderCurrentResidentFamily {
			continue
		}
		if lane.bindings == nil || lane.bindings.seek == nil {
			return fmt.Errorf("jabcode: resident GPU finder lane has no seek bindings")
		}
		if err := recordFinderDispatch(
			recorder, resident.seekKernel, lane.bindings.seek, indirect[index],
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU finder seek: %w", err)
		}
		written = append(written, lane.cornerRecord)
	}
	if len(written) == 0 {
		return nil
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder seek: %w", err)
	}
	return nil
}

// recordFinderFoldLanes records the fold stages for every lane, keeping the
// dependency order within a lane while moving the barrier outside the sibling
// loop at every stage.
func (resident *gpuResidentBinarizer) recordFinderFoldLanes(
	recorder *vulki.Recorder,
	lanes []*gpuFinderLane,
	indirect []*vulki.Buffer,
) error {
	if len(lanes) == 0 || len(indirect) != len(lanes) {
		return fmt.Errorf("jabcode: resident GPU finder lane graph is invalid")
	}
	dispatch := func(
		name string,
		kernel *vulki.Kernel,
		bindings func(*gpuFinderLane) *vulki.BindingSet,
		outputs func(*gpuFinderLane) []*vulki.Buffer,
	) error {
		written := make([]*vulki.Buffer, 0, len(lanes)*3)
		for index, lane := range lanes {
			if err := recordFinderDispatch(
				recorder, kernel, bindings(lane), indirect[index],
			); err != nil {
				return fmt.Errorf("jabcode: dispatch resident GPU finder %s: %w", name, err)
			}
			written = append(written, outputs(lane)...)
		}
		if err := recorder.Barrier(written...); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU finder %s: %w", name, err)
		}
		return nil
	}
	if err := dispatch("order", resident.sortKernel,
		func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.sort },
		func(lane *gpuFinderLane) []*vulki.Buffer { return []*vulki.Buffer{lane.foldCandidates} },
	); err != nil {
		return err
	}
	if err := dispatch("fold", resident.foldKernel,
		func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.fold },
		func(lane *gpuFinderLane) []*vulki.Buffer {
			return []*vulki.Buffer{lane.foldPatterns, lane.foldRecord, lane.foldWeak}
		},
	); err != nil {
		return err
	}
	for _, pool := range []struct {
		name     string
		bindings func(*gpuFinderLane) *vulki.BindingSet
		outputs  func(*gpuFinderLane) []*vulki.Buffer
	}{
		{
			"family pool",
			func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.familyPool },
			func(lane *gpuFinderLane) []*vulki.Buffer {
				return []*vulki.Buffer{lane.familyPool, lane.familyPoolRecord}
			},
		},
		{
			"seed grouping",
			func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.group },
			func(lane *gpuFinderLane) []*vulki.Buffer {
				return []*vulki.Buffer{lane.contextualGroups, lane.contextualGroupsRecord}
			},
		},
		{
			"contextual pool",
			func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.contextualPool },
			func(lane *gpuFinderLane) []*vulki.Buffer {
				return []*vulki.Buffer{lane.contextualPool, lane.contextualPoolRecord}
			},
		},
	} {
		if err := dispatch(pool.name, resident.poolKernel, pool.bindings, pool.outputs); err != nil {
			return err
		}
	}
	if err := dispatch("selection", resident.selectKernel,
		func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.selection },
		func(lane *gpuFinderLane) []*vulki.Buffer { return []*vulki.Buffer{lane.foldSelection} },
	); err != nil {
		return err
	}
	return dispatch("corner", resident.cornerKernel,
		func(lane *gpuFinderLane) *vulki.BindingSet { return lane.bindings.corner },
		func(lane *gpuFinderLane) []*vulki.Buffer { return []*vulki.Buffer{lane.cornerRecord} },
	)
}

func recordFinderDispatch(
	recorder *vulki.Recorder,
	kernel *vulki.Kernel,
	bindings *vulki.BindingSet,
	indirect *vulki.Buffer,
) error {
	if indirect != nil {
		return recorder.DispatchIndirect(kernel, bindings, indirect, 0)
	}
	return recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1})
}

// gpuFinderCornerResult is the fourth corner the device completed: where it came
// from, which of the four it is, and whether the completion is usable at all.
// Usable is separate from the source because an estimate that lands outside the
// frame is still a construction, and it is one the caller must not sample.
type gpuFinderCornerResult struct {
	Source  CornerSource
	Miss    int
	OK      bool
	Pattern FinderPattern
	// Alternatives are the contextual candidates ranked for the corner the
	// construction left standing, best first. They are hypotheses rather than a
	// choice: the strict chain stays the admission boundary, so each is a
	// complete quad the caller may try in turn.
	Alternatives []FinderPattern
}

func parseGPUFinderCorner(record []byte) gpuFinderCornerResult {
	word := func(index int) uint32 {
		return binary.LittleEndian.Uint32(record[index*4:])
	}
	pattern := func(at int) FinderPattern {
		return FinderPattern{
			Typ:        int(word(at)),
			direction:  int(int32(word(at + 1))),
			Center:     core.PointF{X: foldFloat(record, at+2), Y: foldFloat(record, at+3)},
			ModuleSize: foldFloat(record, at+4),
			FoundCount: int(word(at + 5)),
		}
	}
	out := gpuFinderCornerResult{
		Source:  CornerSource(word(gpuFinderCornerSource)),
		Miss:    int(int32(word(gpuFinderCornerMiss))),
		OK:      word(gpuFinderCornerOK) != 0,
		Pattern: pattern(gpuFinderCornerPattern),
	}
	count := min(int(word(gpuFinderCornerAlternatives)), maxContextualFinderQuads)
	for i := range count {
		out.Alternatives = append(out.Alternatives,
			pattern(gpuFinderCornerAlternative+i*gpuFinderFoldPatternWords))
	}
	return out
}

func parseGPUFinderSelection(selection []byte) gpuFinderFoldSelection {
	var out gpuFinderFoldSelection
	word := func(index int) uint32 {
		return binary.LittleEndian.Uint32(selection[index*4:])
	}
	pattern := func(base, slot int) FinderPattern {
		at := base + slot*gpuFinderFoldPatternWords
		return FinderPattern{
			Typ:        int(word(at)),
			direction:  int(int32(word(at + 1))),
			Center:     core.PointF{X: foldFloat(selection, at+2), Y: foldFloat(selection, at+3)},
			ModuleSize: foldFloat(selection, at+4),
			FoundCount: int(word(at + 5)),
		}
	}
	for typ := range 4 {
		out.Preprune[typ] = int(word(gpuFinderSelectPreprune + typ))
		out.Preselect[typ] = int(word(gpuFinderSelectPreselect + typ))
		out.Selected[typ] = int(word(gpuFinderSelectSelected + typ))
		out.Patterns[typ] = pattern(gpuFinderSelectPatterns, typ)
		out.Pre[typ] = pattern(gpuFinderSelectPrePatterns, typ)
	}
	out.Missing = int(word(gpuFinderSelectMissing))
	return out
}

func parseGPUFinderFold(record, patterns, weak []byte) (gpuFinderFoldResult, error) {
	var result gpuFinderFoldResult
	word := func(buf []byte, index int) uint32 {
		return binary.LittleEndian.Uint32(buf[index*4:])
	}
	total := int(word(record, gpuFinderFoldRecordTotal))
	if total > maxFinderPatterns {
		return result, fmt.Errorf("jabcode: GPU finder fold reported %d patterns", total)
	}
	weakTotal := int(word(record, gpuFinderFoldRecordWeakTotal))
	if weakTotal > maxContextualFinderSeeds {
		return result, fmt.Errorf("jabcode: GPU finder fold reported %d weak seeds", weakTotal)
	}
	result.Dropped = int(word(record, gpuFinderFoldRecordDropped))
	result.Consumed = int(word(record, gpuFinderFoldRecordConsumed))
	for typ := range result.TypeCount {
		result.TypeCount[typ] = int(word(record, gpuFinderFoldRecordTypeCount+typ))
		result.CrossSurvivors[typ] = int(word(record, gpuFinderFoldRecordCrossSurvivors+typ))
	}
	if patterns != nil {
		result.Patterns = make([]FinderPattern, total)
		for i := range result.Patterns {
			at := i * gpuFinderFoldPatternWords
			result.Patterns[i] = FinderPattern{
				Typ:        int(word(patterns, at)),
				direction:  int(int32(word(patterns, at+1))),
				Center:     core.PointF{X: foldFloat(patterns, at+2), Y: foldFloat(patterns, at+3)},
				ModuleSize: foldFloat(patterns, at+4),
				FoundCount: int(word(patterns, at+5)),
			}
		}
	}
	if weak == nil {
		return result, nil
	}
	// A weak seed is one crossing: the fold never merges these, and the
	// grouping that gives them found-counts runs after it.
	result.Weak = make([]FinderPattern, weakTotal)
	for i := range result.Weak {
		at := i * gpuFinderFoldPatternWords
		result.Weak[i] = FinderPattern{
			Typ:        int(word(weak, at)),
			direction:  int(int32(word(weak, at+1))),
			Center:     core.PointF{X: foldFloat(weak, at+2), Y: foldFloat(weak, at+3)},
			ModuleSize: foldFloat(weak, at+4),
			FoundCount: int(word(weak, at+5)),
		}
	}
	return result, nil
}

func foldFloat(buf []byte, index int) float64 {
	return float64(math.Float32frombits(binary.LittleEndian.Uint32(buf[index*4:])))
}
