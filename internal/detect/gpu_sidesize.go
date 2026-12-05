//go:build !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
)

//go:embed shaders/local_module_count_host.wgsl
var localModuleCountHostWGSL string

//go:embed shaders/local_module_count_resident.wgsl
var localModuleCountResidentWGSL string

//go:embed shaders/local_module_count.wgsl
var localModuleCountBodyWGSL string

//go:embed shaders/finder_geometry.wgsl
var finderGeometryWGSL string

var (
	localModuleCountWGSL         = localModuleCountHostWGSL + localModuleCountBodyWGSL
	residentLocalModuleCountWGSL = localModuleCountResidentWGSL + localModuleCountBodyWGSL
)

// Parameter word indices, matching local_module_count.wgsl.
const (
	gpuModuleCountParamWidth  = 0
	gpuModuleCountParamHeight = 1
	gpuModuleCountParamEdges  = 2
	gpuModuleCountEdgeStride  = 6

	gpuModuleCountEdges      = 4
	gpuModuleCountParamWords = gpuModuleCountParamEdges +
		gpuModuleCountEdges*gpuModuleCountEdgeStride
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

// initializeModuleCount allocates the edge walk's buffers and compiles it,
// alongside the rest of the resident stages so the compile lands in warm-up.
func (resident *gpuResidentBinarizer) initializeModuleCount() error {
	var err error
	resident.moduleCountResult, err = resident.device.NewBuffer(gpuModuleCountResultWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU module counts: %w", err)
	}
	resident.moduleCountParams, err = resident.device.NewBuffer(gpuModuleCountParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU module count parameters: %w", err)
	}
	resident.moduleCountKernel, err = resident.kernels.localModuleCount()
	if err != nil {
		return err
	}
	resident.moduleCountBindings, err = resident.moduleCountKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.moduleCountResult),
		vulki.BindBuffer(2, resident.moduleCountParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU module count: %w", err)
	}
	return nil
}

// ensureFinderGeometryLocked attaches the resident decision directly to the
// parallel edge walks and sampler only when the resident batch route is used.
// The compatibility route keeps its host-written edge parameters and does not
// pay for this pipeline or its indirect control.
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

// LocalModuleCounts walks all four finder-to-finder edges on the device, one
// workgroup each, and returns their module counts in SideEdges order. The walk
// reads a few hundred small windows of the balanced image, which is the only
// reason the host used to need the whole frame.
func (resident *gpuResidentBinarizer) LocalModuleCounts(
	width, height int,
	fps []FinderPattern,
) ([4]int, error) {
	var counts [4]int
	if resident == nil || resident.closed || resident.moduleCountBindings == nil {
		return counts, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	if len(fps) < 4 {
		return counts, fmt.Errorf("jabcode: GPU module count needs four finders")
	}
	if width <= 0 || height <= 0 ||
		width > resident.binarizer.maxWidth || height > resident.binarizer.maxHeight {
		return counts, fmt.Errorf("jabcode: GPU module count dimensions are unavailable")
	}

	params := gpuModuleCountParams(width, height, fps)
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return counts, fmt.Errorf("jabcode: create GPU module count recorder: %w", err)
	}
	defer recorder.Close()
	if err := recordGPUUpdate(
		recorder, "upload.module_count_params", resident.moduleCountParams, 0, params[:],
	); err != nil {
		return counts, fmt.Errorf("jabcode: update GPU module count parameters: %w", err)
	}
	if err := recorder.Dispatch(
		resident.moduleCountKernel,
		resident.moduleCountBindings,
		vulki.Workgroups{X: gpuModuleCountEdges, Y: 1, Z: 1},
	); err != nil {
		return counts, fmt.Errorf("jabcode: dispatch GPU module count: %w", err)
	}
	if err := recorder.Barrier(resident.moduleCountResult); err != nil {
		return counts, fmt.Errorf("jabcode: synchronize GPU module counts: %w", err)
	}
	result := make([]byte, gpuModuleCountResultWords*4)
	phaseprobe.Count("download.module_counts", len(result))
	if err := recorder.Download(resident.moduleCountResult, 0, result); err != nil {
		return counts, fmt.Errorf("jabcode: download GPU module counts: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return counts, fmt.Errorf("jabcode: run GPU module count: %w", err)
	}
	for i := range counts {
		counts[i] = int(int32(binary.LittleEndian.Uint32(result[i*4:])))
	}
	return counts, nil
}

func gpuModuleCountParams(width, height int, fps []FinderPattern) [gpuModuleCountParamWords * 4]byte {
	var params [gpuModuleCountParamWords * 4]byte
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(params[index*4:], value)
	}
	putFloat := func(index int, value float64) {
		put(index, math.Float32bits(float32(value)))
	}
	put(gpuModuleCountParamWidth, uint32(width))
	put(gpuModuleCountParamHeight, uint32(height))
	for i, edge := range SideEdges {
		base := gpuModuleCountParamEdges + i*gpuModuleCountEdgeStride
		a, b := fps[edge[0]], fps[edge[1]]
		putFloat(base+0, a.Center.X)
		putFloat(base+1, a.Center.Y)
		putFloat(base+2, a.ModuleSize)
		putFloat(base+3, b.Center.X)
		putFloat(base+4, b.Center.Y)
		putFloat(base+5, b.ModuleSize)
	}
	return params
}
