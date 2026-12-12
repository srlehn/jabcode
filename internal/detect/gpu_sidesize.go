//go:build !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"
)

//go:embed shaders/local_module_count_resident.wgsl
var localModuleCountResidentWGSL string

//go:embed shaders/local_module_count.wgsl
var localModuleCountBodyWGSL string

//go:embed shaders/finder_geometry.wgsl
var finderGeometryWGSL string

var residentLocalModuleCountWGSL = localModuleCountResidentWGSL + localModuleCountBodyWGSL

const (
	gpuModuleCountEdges       = 4
	gpuModuleCountResultWords = gpuModuleCountEdges

	gpuFinderGeometryIndirectWords = 12

	gpuFinderGeometrySampleIndirectOffset       = 0
	gpuFinderGeometryAttemptIndirectOffset      = 3 * 4
	gpuFinderGeometryOffsetScoreIndirectOffset  = 6 * 4
	gpuFinderGeometryOffsetSelectIndirectOffset = 9 * 4
)

func recordGPUOneWorkgroup(
	recorder *vulki.Recorder,
	kernel *vulki.Kernel,
	bindings *vulki.BindingSet,
	active *vulki.Buffer,
) error {
	return recordGPUOneWorkgroupAt(
		recorder, kernel, bindings, active, gpuFinderGeometryAttemptIndirectOffset,
	)
}

// recordGPUOneWorkgroupAt is recordGPUOneWorkgroup gated by the dispatch
// arguments at offset, for a buffer that carries more than one gate.
func recordGPUOneWorkgroupAt(
	recorder *vulki.Recorder,
	kernel *vulki.Kernel,
	bindings *vulki.BindingSet,
	active *vulki.Buffer,
	offset uint64,
) error {
	if active != nil {
		return recorder.DispatchIndirect(kernel, bindings, active, offset)
	}
	return recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1})
}

// The device walks exactly the edges the host weighs, so the two counts must
// stay equal; this stops compiling if an edge is ever added or removed.
var _ [len(SideEdges) - gpuModuleCountEdges]struct{}

// initializeModuleCount allocates the edge walk's counts. Its kernel binds with
// the finder geometry that reads them.
func (resident *gpuResidentBinarizer) initializeModuleCount() error {
	var err error
	resident.moduleCountResult, err = resident.device.NewBuffer(gpuModuleCountResultWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU module counts: %w", err)
	}
	return nil
}

// ensureFinderGeometryLocked attaches the resident decision directly to the
// parallel edge walks and sampler, on the first batch that uses them.
func (resident *gpuResidentBinarizer) ensureFinderGeometryLocked() error {
	if resident.finderGeometryBindings != nil {
		return nil
	}
	if resident.finderDecision == nil {
		return fmt.Errorf("jabcode: resident GPU finder geometry has no decision")
	}
	indirect, err := resident.device.NewBuffer(gpuFinderGeometryIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU finder geometry control: %w", err)
	}
	moduleKernel, err := resident.kernels.residentLocalModuleCount()
	if err != nil {
		_ = indirect.Close()
		return err
	}
	moduleBindings, err := moduleKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.moduleCountResult),
		vulki.BindBuffer(2, resident.finderDecision),
		vulki.BindBuffer(3, resident.binarizer.params),
	)
	if err != nil {
		_ = indirect.Close()
		return fmt.Errorf("jabcode: bind resident GPU module count: %w", err)
	}
	geometryKernel, err := resident.kernels.finderGeometry()
	if err != nil {
		_ = moduleBindings.Close()
		_ = indirect.Close()
		return err
	}
	geometryBindings, err := geometryKernel.NewBindings(
		vulki.BindBuffer(0, resident.finderDecision),
		vulki.BindBuffer(1, resident.moduleCountResult),
		vulki.BindBuffer(2, resident.binarizer.params),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.sampleResult),
		vulki.BindBuffer(5, indirect),
		vulki.BindBuffer(6, resident.primaryResultControl),
		vulki.BindBuffer(7, resident.offsetParams),
	)
	if err != nil {
		_ = moduleBindings.Close()
		_ = indirect.Close()
		return fmt.Errorf("jabcode: bind resident GPU finder geometry: %w", err)
	}
	resident.finderGeometryIndirect = indirect
	resident.moduleCountResidentKernel = moduleKernel
	resident.moduleCountResidentBindings = moduleBindings
	resident.finderGeometryKernel = geometryKernel
	resident.finderGeometryBindings = geometryBindings
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(gpuFinderGeometryIndirectWords * 4)
	}
	return nil
}

type gpuFinderGeometrySource struct {
	decision *vulki.Buffer
	module   *vulki.BindingSet
	geometry *vulki.BindingSet
	owned    bool
}

func (source *gpuFinderGeometrySource) close() {
	if source == nil || !source.owned {
		return
	}
	if source.module != nil {
		_ = source.module.Close()
	}
	if source.geometry != nil {
		_ = source.geometry.Close()
	}
	*source = gpuFinderGeometrySource{}
}

// finderGeometrySourceLocked binds one family's decision to the shared side,
// transform and sampling workspaces. The workspaces are consumed serially by
// family, but the decision remains lane-owned so no geometry has to cross the
// host merely to select which quad the sampler reads.
func (resident *gpuResidentBinarizer) finderGeometrySourceLocked(
	decision *vulki.Buffer,
) (gpuFinderGeometrySource, error) {
	if decision == nil {
		return gpuFinderGeometrySource{}, fmt.Errorf("jabcode: resident GPU finder geometry has no family decision")
	}
	if decision == resident.finderDecision {
		return gpuFinderGeometrySource{
			decision: decision,
			module:   resident.moduleCountResidentBindings,
			geometry: resident.finderGeometryBindings,
		}, nil
	}
	module, err := resident.moduleCountResidentKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.moduleCountResult),
		vulki.BindBuffer(2, decision),
		vulki.BindBuffer(3, resident.binarizer.params),
	)
	if err != nil {
		return gpuFinderGeometrySource{}, fmt.Errorf("jabcode: bind resident GPU family module count: %w", err)
	}
	geometry, err := resident.finderGeometryKernel.NewBindings(
		vulki.BindBuffer(0, decision),
		vulki.BindBuffer(1, resident.moduleCountResult),
		vulki.BindBuffer(2, resident.binarizer.params),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.sampleResult),
		vulki.BindBuffer(5, resident.finderGeometryIndirect),
		vulki.BindBuffer(6, resident.primaryResultControl),
		vulki.BindBuffer(7, resident.offsetParams),
	)
	if err != nil {
		_ = module.Close()
		return gpuFinderGeometrySource{}, fmt.Errorf("jabcode: bind resident GPU family geometry: %w", err)
	}
	return gpuFinderGeometrySource{
		decision: decision,
		module:   module,
		geometry: geometry,
		owned:    true,
	}, nil
}

// recordFinderGeometrySample keeps side estimation, transform construction and
// sampling behind the resident finder decision. The four dependent walks run
// as workgroups, the scalar geometry writes the sampler block, and the module
// grid fans back out through indirect dispatch without a host control result.
func (resident *gpuResidentBinarizer) recordFinderGeometrySample(
	recorder *vulki.Recorder,
	source gpuFinderGeometrySource,
) error {
	if source.decision == nil || source.module == nil || source.geometry == nil {
		return fmt.Errorf("jabcode: resident GPU finder geometry source is incomplete")
	}
	if err := recorder.Fill(
		resident.sampleParams, 0, gpuSampleParamWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU sampler control: %w", err)
	}
	if err := recorder.Fill(
		resident.sampleResult, 0, gpuSampleResultWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU module grid: %w", err)
	}
	if err := recorder.Fill(
		resident.finderGeometryIndirect, 0, gpuFinderGeometryIndirectWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU finder geometry control: %w", err)
	}
	if err := recorder.Fill(
		resident.primaryResultControl, 0, gpuPrimaryResultGeometryControlWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU primary result control: %w", err)
	}
	if err := recorder.Barrier(
		resident.sampleParams, resident.sampleResult, resident.finderGeometryIndirect,
		resident.primaryResultControl, resident.offsetParams, source.decision,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder geometry reset: %w", err)
	}
	if err := recorder.Dispatch(
		resident.moduleCountResidentKernel,
		source.module,
		vulki.Workgroups{X: gpuModuleCountEdges, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU module count: %w", err)
	}
	if err := recorder.Barrier(resident.moduleCountResult); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU module count: %w", err)
	}
	if err := recorder.Dispatch(
		resident.finderGeometryKernel,
		source.geometry,
		vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU finder geometry: %w", err)
	}
	if err := recorder.Barrier(
		resident.sampleParams, resident.sampleResult, resident.finderGeometryIndirect,
		resident.primaryResultControl, resident.offsetParams, source.decision,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder geometry: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.offsetKernel,
		resident.offsetBindings,
		resident.finderGeometryIndirect,
		gpuFinderGeometryOffsetScoreIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU channel-offset search: %w", err)
	}
	if err := recorder.Barrier(resident.offsetScores); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU channel-offset scores: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.offsetSelectKernel,
		resident.offsetSelectBindings,
		resident.finderGeometryIndirect,
		gpuFinderGeometryOffsetSelectIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU channel-offset selection: %w", err)
	}
	if err := recorder.Barrier(resident.sampleParams); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU channel offsets: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.sampleKernel,
		resident.sampleBindings,
		resident.finderGeometryIndirect,
		gpuFinderGeometrySampleIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU symbol sampler: %w", err)
	}
	if err := recorder.Barrier(resident.sampleResult); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU module grid: %w", err)
	}
	return nil
}
