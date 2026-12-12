//go:build !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

//go:embed shaders/alignment_search.wgsl
var alignmentSearchWGSL string

//go:embed shaders/alignment_prepare.wgsl
var alignmentPrepareWGSL string

//go:embed shaders/alignment_confirm.wgsl
var alignmentConfirmWGSL string

//go:embed shaders/alignment_rects.wgsl
var alignmentRectsWGSL string

//go:embed shaders/alignment_sample.wgsl
var alignmentSampleWGSL string

// Parameter word indices, matching alignment_search.wgsl.
const (
	gpuAlignParamWidth    = 0
	gpuAlignParamHeight   = 1
	gpuAlignParamNAPX     = 2
	gpuAlignParamNAPY     = 3
	gpuAlignParamMode     = 4
	gpuAlignParamCoreR    = 5
	gpuAlignParamCoreG    = 6
	gpuAlignParamCoreB    = 7
	gpuAlignParamSideX    = 8
	gpuAlignParamSideY    = 9
	gpuAlignParamModuleMx = 10
	gpuAlignParamQuad     = 11
	gpuAlignParamAPPosX   = 19
	gpuAlignParamAPPosY   = 28
	gpuAlignParamXform    = 37
	gpuAlignParamCornerMS = 46
	gpuAlignParamExplicit = 50
	gpuAlignParamPosition = 51

	gpuAlignModePredict = 0
	gpuAlignModeRefine  = 1
	gpuAlignModeReduce  = 2
)

// One explicit candidate's record, matching POSITION_WORDS in
// alignment_search.wgsl.
const (
	gpuAlignPositionWords = 11

	// gpuAlignMaxPositions bounds one explicit search. The version walk visits
	// five candidates, so this leaves room without making the parameter block
	// worth splitting into a buffer of its own.
	gpuAlignMaxPositions = 16
)

const gpuAlignParamWords = gpuAlignParamPosition + gpuAlignMaxPositions*gpuAlignPositionWords

// One resident rectangle records the tightest four-pattern transform chosen
// for an AP cell. The module sampler scans this small fixed table rather than
// making the host sort and upload a variable block list.
const (
	gpuAlignRectWords = 18
	gpuAlignMaxRects  = 8 * 8
)

// The rectangle fields a diagnostic reads back, matching alignment_rects.wgsl.
const (
	gpuAlignRectValid   = 0
	gpuAlignRectArea    = 1
	gpuAlignRectOriginX = 2
	gpuAlignRectOriginY = 3
	gpuAlignRectSizeX   = 4
	gpuAlignRectSizeY   = 5
)

// The first two indirect commands deliberately match the sampler and
// one-workgroup offsets used by the rest of the resident primary chain. The
// confirmation pairs are the two ordered default-mode side searches; the grid
// pairs are the ordinary AP prediction and refinement passes.
const (
	gpuAlignIndirectSample       = 0
	gpuAlignIndirectAttempt      = 3 * 4
	gpuAlignIndirectConfirmX     = 6 * 4
	gpuAlignIndirectConfirmXFold = 9 * 4
	gpuAlignIndirectConfirmY     = 12 * 4
	gpuAlignIndirectConfirmYFold = 15 * 4
	gpuAlignIndirectGridPredict  = 18 * 4
	gpuAlignIndirectGridReduce1  = 21 * 4
	gpuAlignIndirectGridRefine   = 24 * 4
	gpuAlignIndirectGridReduce2  = 27 * 4
	gpuAlignIndirectRects        = 30 * 4
	gpuAlignIndirectState        = 33
	gpuAlignIndirectInitialX     = 34
	gpuAlignIndirectInitialY     = 35
	gpuAlignIndirectConfirmedX   = 36
	gpuAlignIndirectConfirmedY   = 37
	gpuAlignIndirectWords        = 38

	// gpuAlignStateReady is the state word of a retry whose grid was prepared
	// and sampled, matching STATE_READY in alignment_prepare.wgsl.
	gpuAlignStateReady = 5
)

// The alignment-pattern table the resident chain reads: one pattern count per
// side version, then that version's nine positions.
//
// It is a device buffer rather than a constant in the shaders. A WGSL const
// array indexed by a runtime value compiles to zero here, and a version is only
// known at dispatch time, so the tables the shaders used to carry were read as
// zeros: the preparation derived an empty cell grid and the confirmation
// underflowed its module distance. Reading them from a buffer also leaves
// internal/tables as the one place they are written down.
const (
	gpuAlignTableVersions = 32
	gpuAlignTableStride   = 9
	gpuAlignTablePos      = gpuAlignTableVersions
	gpuAlignTableWords    = gpuAlignTablePos + gpuAlignTableVersions*gpuAlignTableStride
)

// The device layout is the host tables' own shape, so it cannot drift from them
// silently. The buffer itself is the kernel set's; see alignmentTables.
var (
	_ [len(tables.APNum) - gpuAlignTableVersions]struct{}
	_ [len(tables.APPos) - gpuAlignTableVersions]struct{}
	_ [len(tables.APPos[0]) - gpuAlignTableStride]struct{}
)

const gpuAlignRetryRetainedBytes = gpuAlignMaxRects*gpuAlignRectWords*4 +
	gpuAlignIndirectWords*4

// gpuAlignmentTableBytes lays the host tables out for the device in the order
// the shaders index them.
func gpuAlignmentTableBytes() []byte {
	out := make([]byte, gpuAlignTableWords*4)
	for version, count := range tables.APNum {
		binary.LittleEndian.PutUint32(out[version*4:], uint32(count))
	}
	for version, positions := range tables.APPos {
		base := gpuAlignTablePos + version*gpuAlignTableStride
		for at, position := range positions {
			binary.LittleEndian.PutUint32(out[(base+at)*4:], uint32(position))
		}
	}
	return out
}

// gpuAlignTiles must match TILES in alignment_search.wgsl: how many workgroups
// share one cell's candidate window. The cell count is fixed by the symbol and
// is far too small to fill a device on its own, so the window is the only axis
// with enough parallelism in it.
const gpuAlignTiles = 32

// The per-cell record the kernel carries between diagonals and hands back.
const (
	gpuAlignCellWords  = 6
	gpuAlignCellFound  = 0
	gpuAlignCellCX     = 1
	gpuAlignCellCY     = 2
	gpuAlignCellModule = 3
	gpuAlignCellDir    = 4
)

// gpuAlignMaxCells bounds the alignment grid. APNum tops out at nine per axis,
// so one allocation covers every symbol version.
const gpuAlignMaxCells = 9 * 9

// initializeAlignment allocates the cell table and compiles the search. Like
// the sampler it runs with the rest of the resident stage set, so the compile
// lands in warm-up rather than on the decode call.
func (resident *gpuResidentBinarizer) initializeAlignment() error {
	var err error
	resident.alignCells, err = resident.device.NewBuffer(gpuAlignMaxCells * gpuAlignCellWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU alignment cells: %w", err)
	}
	resident.alignParams, err = resident.device.NewBuffer(gpuAlignParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU alignment parameters: %w", err)
	}
	resident.alignTiles, err = resident.device.NewBuffer(
		gpuAlignMaxCells * gpuAlignTiles * gpuAlignCellWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU alignment tiles: %w", err)
	}
	resident.alignKernel, err = resident.kernels.alignmentSearch()
	if err != nil {
		return err
	}
	resident.alignBindings, err = resident.alignKernel.NewBindings(
		vulki.BindBuffer(0, resident.binarizer.packedMasks),
		vulki.BindBuffer(1, resident.alignCells),
		vulki.BindBuffer(2, resident.alignParams),
		vulki.BindBuffer(3, resident.alignTiles),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU alignment search: %w", err)
	}
	return nil
}

// initializeResidentAlignmentRetry binds the alignment stages that derive a
// paired candidate from a fixed direct-result slot. It runs after metadata and
// result initialization because the preparation kernel reads the direct
// attempt in place; the older diagnostic alignment API remains usable without
// this resident chain.
func (resident *gpuResidentBinarizer) initializeResidentAlignmentRetry() error {
	var err error
	resident.alignRects, err = resident.device.NewBuffer(gpuAlignMaxRects * gpuAlignRectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU alignment rectangles: %w", err)
	}
	resident.alignIndirect, err = resident.device.NewBuffer(gpuAlignIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU alignment dispatches: %w", err)
	}
	// The tables belong to the device, not to this context: they never change,
	// and holding them per context uploaded the same 1.3 KB once per pyramid
	// level on every image, which is a census line for nothing.
	resident.alignTable, err = resident.kernels.alignmentTables()
	if err != nil {
		return err
	}
	resident.alignPrepareKernel, err = resident.kernels.alignmentPrepare()
	if err != nil {
		return err
	}
	resident.alignConfirmKernel, err = resident.kernels.alignmentConfirm()
	if err != nil {
		return err
	}
	resident.alignRectsKernel, err = resident.kernels.alignmentRects()
	if err != nil {
		return err
	}
	resident.alignSampleKernel, err = resident.kernels.alignmentSample()
	if err != nil {
		return err
	}
	resident.alignPrepareBindings, err = resident.alignPrepareKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.sampleParams),
		vulki.BindBuffer(2, resident.primaryResultControl),
		vulki.BindBuffer(3, resident.alignParams),
		vulki.BindBuffer(4, resident.alignCells),
		vulki.BindBuffer(5, resident.alignIndirect),
		vulki.BindBuffer(6, resident.sampleResult),
		vulki.BindBuffer(7, resident.alignTable),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU alignment preparation: %w", err)
	}
	resident.alignConfirmBindings, err = resident.alignConfirmKernel.NewBindings(
		vulki.BindBuffer(0, resident.alignCells),
		vulki.BindBuffer(1, resident.alignParams),
		vulki.BindBuffer(2, resident.alignIndirect),
		vulki.BindBuffer(3, resident.alignTable),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU alignment side confirmation: %w", err)
	}
	resident.alignRectsBindings, err = resident.alignRectsKernel.NewBindings(
		vulki.BindBuffer(0, resident.alignCells),
		vulki.BindBuffer(1, resident.alignParams),
		vulki.BindBuffer(2, resident.alignRects),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU alignment rectangles: %w", err)
	}
	resident.alignSampleBindings, err = resident.alignSampleKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.sampleResult),
		vulki.BindBuffer(2, resident.alignParams),
		vulki.BindBuffer(3, resident.alignRects),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU alignment sampler: %w", err)
	}
	return nil
}

// recordResidentAlignmentRetry records one AP result beside its direct result,
// which the device starts only when the direct slot's payload did not decode,
// as the host's read retries by alignment pattern only after its direct read
// failed. The retry completes while all geometry stays in resident buffers,
// including the four search passes and the compact rectangle table consumed by
// the module-parallel sampler. A fixed batch retains both slots; a compact
// batch publishes only the first LDPC-success result.
func (resident *gpuResidentBinarizer) recordResidentAlignmentRetry(
	recorder *vulki.Recorder,
	variant wire.Variant,
	directSlot int,
	compact bool,
) error {
	if resident.alignPrepareBindings == nil || resident.alignConfirmBindings == nil ||
		resident.alignRectsBindings == nil ||
		resident.alignSampleBindings == nil || resident.alignIndirect == nil {
		return fmt.Errorf("jabcode: resident GPU alignment retry is unavailable")
	}
	if directSlot < 0 || directSlot >= gpuPrimaryResultDirectSlots {
		return fmt.Errorf("jabcode: GPU direct result slot %d is out of range", directSlot)
	}
	control := gpuMetadataProfile(variant)&gpuMetadataProfileMask |
		uint32(directSlot)<<gpuMetadataResultSlotShift | gpuMetadataResultBatchFlag
	if compact {
		control |= gpuMetadataResultCompactFlag
	}
	if err := recorder.Fill(
		resident.sampleParams,
		uint64(gpuSampleParamMetadataProfile*4),
		4,
		control,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU alignment slot: %w", err)
	}
	if err := recorder.Fill(
		resident.alignIndirect,
		uint64(gpuAlignIndirectState*4),
		4,
		0,
	); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU alignment control: %w", err)
	}
	if err := recorder.Barrier(
		resident.sampleParams, resident.primaryResult, resident.alignIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU alignment result: %w", err)
	}
	prepare := func() error {
		if err := recorder.Dispatch(
			resident.alignPrepareKernel,
			resident.alignPrepareBindings,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			return fmt.Errorf("jabcode: prepare resident GPU alignment retry: %w", err)
		}
		if err := recorder.Barrier(
			resident.alignParams,
			resident.alignCells,
			resident.alignIndirect,
			resident.sampleParams,
			resident.sampleResult,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU alignment preparation: %w", err)
		}
		return nil
	}
	pass := func(mode uint32, offset uint64) error {
		if err := recorder.Fill(
			resident.alignParams,
			uint64(gpuAlignParamMode*4),
			4,
			mode,
		); err != nil {
			return fmt.Errorf("jabcode: select resident GPU alignment pass: %w", err)
		}
		if err := recorder.Barrier(resident.alignParams); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU alignment pass: %w", err)
		}
		if err := recorder.DispatchIndirect(
			resident.alignKernel,
			resident.alignBindings,
			resident.alignIndirect,
			offset,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU alignment pass: %w", err)
		}
		if err := recorder.Barrier(resident.alignCells, resident.alignTiles); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU alignment pass result: %w", err)
		}
		return nil
	}
	confirm := func() error {
		if err := recorder.Dispatch(
			resident.alignConfirmKernel,
			resident.alignConfirmBindings,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			return fmt.Errorf("jabcode: confirm resident GPU alignment side: %w", err)
		}
		if err := recorder.Barrier(
			resident.alignCells, resident.alignParams, resident.alignIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU alignment side: %w", err)
		}
		return nil
	}

	if err := prepare(); err != nil {
		return err
	}
	confirmation := [...]struct {
		mode   uint32
		offset uint64
	}{
		{gpuAlignModePredict, gpuAlignIndirectConfirmX},
		{gpuAlignModeReduce, gpuAlignIndirectConfirmXFold},
	}
	for _, step := range confirmation {
		if err := pass(step.mode, step.offset); err != nil {
			return err
		}
	}
	if err := confirm(); err != nil {
		return err
	}
	confirmation = [...]struct {
		mode   uint32
		offset uint64
	}{
		{gpuAlignModePredict, gpuAlignIndirectConfirmY},
		{gpuAlignModeReduce, gpuAlignIndirectConfirmYFold},
	}
	for _, step := range confirmation {
		if err := pass(step.mode, step.offset); err != nil {
			return err
		}
	}
	if err := confirm(); err != nil {
		return err
	}
	if err := prepare(); err != nil {
		return err
	}
	grid := [...]struct {
		mode   uint32
		offset uint64
	}{
		{gpuAlignModePredict, gpuAlignIndirectGridPredict},
		{gpuAlignModeReduce, gpuAlignIndirectGridReduce1},
		{gpuAlignModeRefine, gpuAlignIndirectGridRefine},
		{gpuAlignModeReduce, gpuAlignIndirectGridReduce2},
	}
	for _, step := range grid {
		if err := pass(step.mode, step.offset); err != nil {
			return err
		}
	}
	if err := recorder.DispatchIndirect(
		resident.alignRectsKernel,
		resident.alignRectsBindings,
		resident.alignIndirect,
		gpuAlignIndirectRects,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU alignment rectangles: %w", err)
	}
	if err := recorder.Barrier(resident.alignRects); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU alignment rectangles: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.alignSampleKernel,
		resident.alignSampleBindings,
		resident.alignIndirect,
		gpuAlignIndirectSample,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU alignment sampler: %w", err)
	}
	if err := recorder.Barrier(resident.sampleResult); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU alignment sample: %w", err)
	}
	return nil
}

func parseAlignmentCells(table []byte, cells, apType int) []FinderPattern {
	out := make([]FinderPattern, cells)
	for index := range out {
		base := index * gpuAlignCellWords * 4
		found := binary.LittleEndian.Uint32(table[base+gpuAlignCellFound*4:])
		out[index] = FinderPattern{
			Typ: apType,
			Center: core.PointF{
				X: float64(math.Float32frombits(binary.LittleEndian.Uint32(table[base+gpuAlignCellCX*4:]))),
				Y: float64(math.Float32frombits(binary.LittleEndian.Uint32(table[base+gpuAlignCellCY*4:]))),
			},
			ModuleSize: float64(math.Float32frombits(binary.LittleEndian.Uint32(table[base+gpuAlignCellModule*4:]))),
			direction:  int(int32(binary.LittleEndian.Uint32(table[base+gpuAlignCellDir*4:]))),
		}
		if found != 0 {
			out[index].FoundCount = 1
		}
	}
	return out
}
