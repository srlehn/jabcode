//go:build !js

package detect

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/srlehn/vulki"
)

//go:embed shaders/finder_average.wgsl
var finderAverageWGSL string

//go:embed shaders/finder_average_reduce.wgsl
var finderAverageReduceWGSL string

//go:embed shaders/finder_retry_control.wgsl
var finderRetryControlWGSL string

//go:embed shaders/pitch_samples.wgsl
var pitchSamplesWGSL string

//go:embed shaders/pitch_line_sums.wgsl
var pitchLineSumsWGSL string

//go:embed shaders/pitch_center.wgsl
var pitchCenterWGSL string

//go:embed shaders/pitch_acf.wgsl
var pitchACFWGSL string

//go:embed shaders/pitch_schedule.wgsl
var pitchScheduleWGSL string

//go:embed shaders/descreen_horizontal.wgsl
var descreenHorizontalWGSL string

//go:embed shaders/descreen_vertical.wgsl
var descreenVerticalWGSL string

const (
	gpuFinderAverageParamsSize  = 18 * 4
	gpuFinderRetryControlWords  = 56
	gpuFinderAveragePartialSize = 4 * 64 * 4 * 4
	// Three channel averages, padded to a four-word block.
	gpuFinderAverageResultSize = 4 * 4
	gpuDescreenParamsSize      = 4 * 4
	// gpuPitchLagLineBytes holds one f32 sum per sampled line per axis.
	gpuPitchLagLineBytes = 2 * pitchSampleLines * 4

	gpuPitchScheduleControlWords = 9
	gpuPitchRetryRecordWords     = 4
	gpuPitchScheduleRecords      = 4
	gpuPitchScheduleIndirects    = 5
	gpuPitchScheduleWords        = gpuPitchScheduleRecords*gpuPitchRetryRecordWords +
		gpuPitchScheduleIndirects*3
	gpuPitchScheduleStages = 6
)

const (
	gpuFinderRetryStageCaptureAverageRow = iota
	gpuFinderRetryStageCaptureSurvivors
	gpuFinderRetryStageSelectAverage
	gpuFinderRetryStageSelectPitch
	gpuFinderRetryStageCaptureAverageDecision
	gpuFinderRetryStageCapturePassResult
)

const (
	gpuFinderRetryControlStage        = 18 * 4
	gpuFinderRetryControlMaxSurvivors = 19 * 4
	gpuFinderRetryIndirectAverage     = 20 * 4
	gpuFinderRetryIndirectReduce      = 23 * 4
	gpuFinderRetryIndirectCanvas      = 26 * 4
	gpuFinderRetryIndirectBlocks      = 29 * 4
	gpuFinderRetryIndirectPack        = 32 * 4
	gpuFinderRetryIndirectScan        = 35 * 4
	gpuFinderRetryIndirectChain       = 38 * 4
	gpuFinderRetryIndirectPitchSample = 41 * 4
	gpuFinderRetryIndirectPitchOne    = 44 * 4
	gpuFinderRetryIndirectPitchCenter = 47 * 4
	gpuFinderRetryIndirectPitchACF    = 50 * 4
	gpuFinderRetryIndirectPitchSelect = 53 * 4
)

const (
	gpuPitchRetryIndirectCanvas = (gpuPitchScheduleRecords * gpuPitchRetryRecordWords) * 4
	gpuPitchRetryIndirectBlocks = gpuPitchRetryIndirectCanvas + 3*4
	gpuPitchRetryIndirectPack   = gpuPitchRetryIndirectBlocks + 3*4
	gpuPitchRetryIndirectScan   = gpuPitchRetryIndirectPack + 3*4
	gpuPitchRetryIndirectChain  = gpuPitchRetryIndirectScan + 3*4
)

var gpuPitchRetryDispatchOffsets = gpuBinarizerIndirectOffsets{
	canvas: gpuPitchRetryIndirectCanvas,
	blocks: gpuPitchRetryIndirectBlocks,
	pack:   gpuPitchRetryIndirectPack,
	scan:   gpuPitchRetryIndirectScan,
	chain:  gpuPitchRetryIndirectChain,
}

var gpuFinderRetryDispatchOffsets = gpuBinarizerIndirectOffsets{
	canvas: gpuFinderRetryIndirectCanvas,
	blocks: gpuFinderRetryIndirectBlocks,
	pack:   gpuFinderRetryIndirectPack,
	scan:   gpuFinderRetryIndirectScan,
	chain:  gpuFinderRetryIndirectChain,
}

const (
	gpuPitchControlRowValley = iota
	gpuPitchControlColumnValley
	gpuPitchControlRowPeak
	gpuPitchControlColumnPeak
	gpuPitchControlRowLag
	gpuPitchControlColumnLag
	gpuPitchControlMedianBucket
	gpuPitchControlSelector
	gpuPitchControlStage
)

const (
	gpuPitchStageValley = iota
	gpuPitchStagePeak
	gpuPitchStageLag
	gpuPitchStageSchedule
	gpuPitchStagePrint
	gpuPitchStageSelect
)

type gpuFinderPassPreparer struct {
	device       *vulki.Device
	kernels      *gpuDecodeKernels
	resident     *gpuResidentBinarizer
	width        int
	height       int
	scanChannels uint32

	averageParams   *vulki.Buffer
	averagePartials *vulki.Buffer
	averageKernel   *vulki.Kernel
	averageBindings *vulki.BindingSet

	// The partials are folded on the device into the next pass's parameters.
	// averageResult exists only so parity tests can request the same three
	// values without ever exposing the per-lane sums.
	averageResult         *vulki.Buffer
	averageReduceKernel   *vulki.Kernel
	averageReduceBindings *vulki.BindingSet
	retryControlKernel    *vulki.Kernel
	// One binding per lane slot, plus gpuFinderRetrySecondAlone.
	retryControlBindings [gpuFinderScanMaxLanes + 1]*vulki.BindingSet
	retryControlBound    [gpuFinderScanMaxLanes + 1]struct {
		decision *vulki.Buffer
		other    *vulki.Buffer
		gate     *vulki.Buffer
	}

	pitchSamples  *vulki.Buffer
	pitchKernel   *vulki.Kernel
	pitchBindings *vulki.BindingSet

	pitchLagSums           *vulki.Buffer
	pitchLagCentered       *vulki.Buffer
	pitchLagACF            *vulki.Buffer
	pitchLagSumsKernel     *vulki.Kernel
	pitchLagCenterKernel   *vulki.Kernel
	pitchLagACFKernel      *vulki.Kernel
	pitchLagSumsBindings   *vulki.BindingSet
	pitchLagCenterBindings *vulki.BindingSet
	pitchLagACFBindings    *vulki.BindingSet

	pitchScheduleControl *vulki.Buffer
	pitchSchedule        *vulki.Buffer
	pitchScheduleKernel  *vulki.Kernel
	pitchScheduleBinding *vulki.BindingSet

	descreenParams     *vulki.Buffer
	descreenLinear     *vulki.Buffer
	descreenFiltered   *vulki.Buffer
	descreenHorizontal *vulki.Kernel
	descreenVertical   *vulki.Kernel
	descreenHBindings  *vulki.BindingSet
	descreenVBindings  *vulki.BindingSet
}

func (preparer *gpuFinderPassPreparer) setInput(
	width, height int,
	scanChannels uint32,
) {
	preparer.width = width
	preparer.height = height
	preparer.scanChannels = scanChannels
}

func newGPUFinderPassPreparer(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	resident *gpuResidentBinarizer,
) (*gpuFinderPassPreparer, error) {
	if device == nil || device.Closed() || resident == nil {
		return nil, fmt.Errorf("jabcode: GPU finder preparer needs an open resident device")
	}
	preparer := &gpuFinderPassPreparer{device: device, kernels: kernels, resident: resident}
	var err error
	preparer.averageParams, err = device.NewBuffer(gpuFinderRetryControlWords * 4)
	if err != nil {
		return nil, fmt.Errorf("jabcode: allocate GPU finder-average parameters: %w", err)
	}
	preparer.averagePartials, err = device.NewBuffer(gpuFinderAveragePartialSize)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: allocate GPU finder-average partials: %w", err)
	}
	preparer.averageKernel, err = kernels.finderAverage()
	if err != nil {
		_ = preparer.Close()
		return nil, err
	}
	preparer.averageBindings, err = preparer.averageKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, preparer.averagePartials),
		vulki.BindBuffer(2, preparer.averageParams),
	)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: bind GPU finder-average kernel: %w", err)
	}
	preparer.averageResult, err = device.NewBuffer(gpuFinderAverageResultSize)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: allocate GPU finder-average result: %w", err)
	}
	preparer.averageReduceKernel, err = kernels.finderAverageReduce()
	if err != nil {
		_ = preparer.Close()
		return nil, err
	}
	preparer.averageReduceBindings, err = preparer.averageReduceKernel.NewBindings(
		vulki.BindBuffer(0, preparer.averagePartials),
		vulki.BindBuffer(1, preparer.averageResult),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: bind GPU finder-average reduction: %w", err)
	}
	maxSamples := gpuPitchSampleCount(
		resident.binarizer.maxWidth,
		resident.binarizer.maxHeight,
	)
	preparer.pitchSamples, err = device.NewBuffer(uint64(maxSamples) * 4)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: allocate GPU pitch samples: %w", err)
	}
	preparer.pitchKernel, err = kernels.pitchSamples()
	if err != nil {
		_ = preparer.Close()
		return nil, err
	}
	preparer.pitchBindings, err = preparer.pitchKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, preparer.pitchSamples),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		_ = preparer.Close()
		return nil, fmt.Errorf("jabcode: bind GPU pitch-sample kernel: %w", err)
	}
	return preparer, nil
}

// ensureDescreen allocates the descreen chain on first use. The linear
// intermediate costs 16 bytes per pixel, by far the largest buffer a route
// context can hold, and only the print-level retry passes ever need it - a
// context that never descreens never pays for it.
func (preparer *gpuFinderPassPreparer) ensureDescreen() error {
	if preparer.descreenVBindings != nil {
		return nil
	}
	resident := preparer.resident
	area := uint64(resident.binarizer.maxWidth) * uint64(resident.binarizer.maxHeight)
	var err error
	preparer.descreenParams, err = preparer.device.NewBuffer(gpuDescreenParamsSize)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU descreen parameters: %w", err)
	}
	preparer.descreenLinear, err = preparer.device.NewBuffer(area * 16)
	if err != nil {
		_ = preparer.closeDescreen()
		return fmt.Errorf("jabcode: allocate GPU descreen linear image: %w", err)
	}
	preparer.descreenFiltered, err = preparer.device.NewBuffer(area * 4)
	if err != nil {
		_ = preparer.closeDescreen()
		return fmt.Errorf("jabcode: allocate GPU descreen output: %w", err)
	}
	preparer.descreenHorizontal, err = preparer.kernels.descreenHorizontal()
	if err != nil {
		_ = preparer.closeDescreen()
		return err
	}
	preparer.descreenVertical, err = preparer.kernels.descreenVertical()
	if err != nil {
		_ = preparer.closeDescreen()
		return err
	}
	preparer.descreenHBindings, err = preparer.descreenHorizontal.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, preparer.descreenLinear),
		vulki.BindBuffer(2, preparer.descreenParams),
	)
	if err != nil {
		_ = preparer.closeDescreen()
		return fmt.Errorf("jabcode: bind GPU horizontal descreen kernel: %w", err)
	}
	preparer.descreenVBindings, err = preparer.descreenVertical.NewBindings(
		vulki.BindBuffer(0, preparer.descreenLinear),
		vulki.BindBuffer(1, preparer.descreenFiltered),
		vulki.BindBuffer(2, resident.balanced),
		vulki.BindBuffer(3, preparer.descreenParams),
	)
	if err != nil {
		_ = preparer.closeDescreen()
		return fmt.Errorf("jabcode: bind GPU vertical descreen kernel: %w", err)
	}
	return nil
}

// ensurePitchLag allocates the resident autocorrelation chain on first use.
// Only the descreen retry tier estimates pitch, so contexts that never
// reach it hold none of these buffers; the centered samples are the largest
// at four bytes per sampled pixel.
func (preparer *gpuFinderPassPreparer) ensurePitchLag() error {
	if preparer.pitchLagACFBindings != nil {
		return nil
	}
	resident := preparer.resident
	maxWidth := resident.binarizer.maxWidth
	maxHeight := resident.binarizer.maxHeight
	maxSamples := gpuPitchSampleCount(maxWidth, maxHeight)
	maxLags := max(2, min(maxWidth, maxHeight)/8) + 1
	var err error
	preparer.pitchLagSums, err = preparer.device.NewBuffer(gpuPitchLagLineBytes)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: allocate GPU pitch line sums: %w", err)
	}
	preparer.pitchLagCentered, err = preparer.device.NewBuffer(uint64(maxSamples) * 4)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: allocate GPU centered pitch samples: %w", err)
	}
	preparer.pitchLagACF, err = preparer.device.NewBuffer(uint64(2*maxLags) * 4)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: allocate GPU pitch autocorrelation: %w", err)
	}
	preparer.pitchLagSumsKernel, err = preparer.kernels.pitchLineSums()
	if err != nil {
		_ = preparer.closePitchLag()
		return err
	}
	preparer.pitchLagCenterKernel, err = preparer.kernels.pitchCenter()
	if err != nil {
		_ = preparer.closePitchLag()
		return err
	}
	preparer.pitchLagACFKernel, err = preparer.kernels.pitchACF()
	if err != nil {
		_ = preparer.closePitchLag()
		return err
	}
	preparer.pitchLagSumsBindings, err = preparer.pitchLagSumsKernel.NewBindings(
		vulki.BindBuffer(0, preparer.pitchSamples),
		vulki.BindBuffer(1, preparer.pitchLagSums),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: bind GPU pitch-sum kernel: %w", err)
	}
	preparer.pitchLagCenterBindings, err = preparer.pitchLagCenterKernel.NewBindings(
		vulki.BindBuffer(0, preparer.pitchSamples),
		vulki.BindBuffer(1, preparer.pitchLagSums),
		vulki.BindBuffer(2, preparer.pitchLagCentered),
		vulki.BindBuffer(3, resident.binarizer.params),
	)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: bind GPU pitch-center kernel: %w", err)
	}
	preparer.pitchLagACFBindings, err = preparer.pitchLagACFKernel.NewBindings(
		vulki.BindBuffer(0, preparer.pitchLagCentered),
		vulki.BindBuffer(1, preparer.pitchLagACF),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		_ = preparer.closePitchLag()
		return fmt.Errorf("jabcode: bind GPU pitch-lag kernel: %w", err)
	}
	return nil
}

// ensurePitchSchedule attaches the reduction to the buffers that already own
// its evidence and to the retry controls it produces. It is lazy for the same
// reason as the pitch and descreen chains: a route that settles on its first
// pass should retain none of this state.
func (preparer *gpuFinderPassPreparer) ensurePitchSchedule() error {
	if preparer.pitchScheduleBinding != nil {
		return nil
	}
	if err := preparer.ensurePitchLag(); err != nil {
		return err
	}
	if err := preparer.ensureDescreen(); err != nil {
		return err
	}
	var err error
	preparer.pitchScheduleControl, err = preparer.device.NewBuffer(gpuPitchScheduleControlWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU pitch schedule control: %w", err)
	}
	preparer.pitchSchedule, err = preparer.device.NewBuffer(gpuPitchScheduleWords * 4)
	if err != nil {
		_ = preparer.closePitchSchedule()
		return fmt.Errorf("jabcode: allocate GPU pitch schedule: %w", err)
	}
	preparer.pitchScheduleKernel, err = preparer.kernels.pitchSchedule()
	if err != nil {
		_ = preparer.closePitchSchedule()
		return err
	}
	preparer.pitchScheduleBinding, err = preparer.pitchScheduleKernel.NewBindings(
		vulki.BindBuffer(0, preparer.pitchLagACF),
		vulki.BindBuffer(1, preparer.resident.binarizer.seedHistogram),
		vulki.BindBuffer(2, preparer.resident.binarizer.params),
		vulki.BindBuffer(3, preparer.pitchScheduleControl),
		vulki.BindBuffer(4, preparer.pitchSchedule),
		vulki.BindBuffer(5, preparer.descreenParams),
		vulki.BindBuffer(6, preparer.resident.binarizer.scanParams),
		vulki.BindBuffer(7, preparer.resident.binarizer.chainParams),
		vulki.BindBuffer(8, preparer.averageParams),
		vulki.BindBuffer(9, preparer.resident.finderDecisionIndirect),
	)
	if err != nil {
		_ = preparer.closePitchSchedule()
		return fmt.Errorf("jabcode: bind GPU pitch schedule: %w", err)
	}
	return nil
}

func (preparer *gpuFinderPassPreparer) closePitchSchedule() error {
	var closeErrors []error
	if preparer.pitchScheduleBinding != nil {
		closeErrors = append(closeErrors, preparer.pitchScheduleBinding.Close())
	}
	preparer.pitchScheduleBinding = nil
	preparer.pitchScheduleKernel = nil
	for _, buffer := range []*vulki.Buffer{
		preparer.pitchSchedule,
		preparer.pitchScheduleControl,
	} {
		if buffer != nil {
			closeErrors = append(closeErrors, buffer.Close())
		}
	}
	preparer.pitchSchedule = nil
	preparer.pitchScheduleControl = nil
	return errors.Join(closeErrors...)
}

// closePitchLag releases the lazily-created autocorrelation chain. The
// kernels stay in the shared per-device set; only references are dropped.
func (preparer *gpuFinderPassPreparer) closePitchLag() error {
	var closeErrors []error
	for _, bindings := range []*vulki.BindingSet{
		preparer.pitchLagACFBindings,
		preparer.pitchLagCenterBindings,
		preparer.pitchLagSumsBindings,
	} {
		if bindings != nil {
			closeErrors = append(closeErrors, bindings.Close())
		}
	}
	preparer.pitchLagACFBindings = nil
	preparer.pitchLagCenterBindings = nil
	preparer.pitchLagSumsBindings = nil
	preparer.pitchLagACFKernel = nil
	preparer.pitchLagCenterKernel = nil
	preparer.pitchLagSumsKernel = nil
	for _, buffer := range []*vulki.Buffer{
		preparer.pitchLagACF,
		preparer.pitchLagCentered,
		preparer.pitchLagSums,
	} {
		if buffer != nil {
			closeErrors = append(closeErrors, buffer.Close())
		}
	}
	preparer.pitchLagACF = nil
	preparer.pitchLagCentered = nil
	preparer.pitchLagSums = nil
	return errors.Join(closeErrors...)
}

func (preparer *gpuFinderPassPreparer) validateAverage() error {
	if preparer == nil || preparer.resident == nil || preparer.averageBindings == nil {
		return fmt.Errorf("jabcode: GPU finder preparer is closed")
	}
	width := preparer.width
	height := preparer.height
	if width <= 0 || height <= 0 || width > preparer.resident.binarizer.maxWidth ||
		height > preparer.resident.binarizer.maxHeight {
		return fmt.Errorf("jabcode: GPU finder-average dimensions are unavailable")
	}
	if uint64(width)*uint64(height) > 1_000_000_000 {
		return fmt.Errorf("jabcode: GPU finder-average image exceeds exact partial-sum limit")
	}
	return nil
}

// gpuFinderRetrySecondAlone is the retry-control slot for a locate that
// traverses only the second family. The shared stages normally read the first
// lane's selection and both lanes' decisions; there the first lane holds an
// earlier locate's state, which would steer this one's preparation.
const gpuFinderRetrySecondAlone = gpuFinderScanMaxLanes

func (preparer *gpuFinderPassPreparer) ensureRetryControl() error {
	resident := preparer.resident
	if resident == nil || resident.finderLanes[0] == nil || resident.binarizer == nil {
		return fmt.Errorf("jabcode: resident GPU retry control has no finder decision")
	}
	lanes := resident.finderLanes[:1]
	if resident.finderLanes[1] != nil {
		lanes = resident.finderLanes[:2]
	}
	if preparer.retryControlKernel == nil {
		kernel, err := preparer.kernels.finderRetryControl()
		if err != nil {
			return err
		}
		preparer.retryControlKernel = kernel
	}
	slots := len(lanes)
	if len(lanes) > 1 {
		slots = gpuFinderRetrySecondAlone + 1
	}
	for slot := range slots {
		lane, other := lanes[0], lanes[0]
		switch slot {
		case 0:
			other = lanes[len(lanes)-1]
		case 1:
			lane = lanes[1]
		case gpuFinderRetrySecondAlone:
			lane, other = lanes[1], lanes[1]
		}
		bound := preparer.retryControlBound[slot]
		if preparer.retryControlBindings[slot] != nil &&
			bound.decision == lane.decision && bound.other == other.decision &&
			bound.gate == lane.decisionIndirect {
			continue
		}
		if preparer.retryControlBindings[slot] != nil {
			_ = preparer.retryControlBindings[slot].Close()
			preparer.retryControlBindings[slot] = nil
		}
		bindings, err := preparer.retryControlKernel.NewBindings(
			vulki.BindBuffer(0, lane.foldSelection),
			vulki.BindBuffer(1, lane.foldRecord),
			vulki.BindBuffer(2, lane.decision),
			vulki.BindBuffer(3, resident.binarizer.params),
			vulki.BindBuffer(4, resident.binarizer.scanParams),
			vulki.BindBuffer(5, resident.binarizer.chainParams),
			vulki.BindBuffer(6, preparer.averageParams),
			vulki.BindBuffer(7, lane.decisionIndirect),
			vulki.BindBuffer(8, other.decision),
			vulki.BindBuffer(9, resident.primaryLevelSuccess),
		)
		if err != nil {
			return fmt.Errorf("jabcode: bind resident GPU retry control lane %d: %w", slot, err)
		}
		preparer.retryControlBindings[slot] = bindings
		preparer.retryControlBound[slot] = struct {
			decision *vulki.Buffer
			other    *vulki.Buffer
			gate     *vulki.Buffer
		}{lane.decision, other.decision, lane.decisionIndirect}
	}
	return nil
}

func (preparer *gpuFinderPassPreparer) recordRetryControl(
	recorder *vulki.Recorder,
	stage uint32,
) error {
	return preparer.recordRetryControlSlots(recorder, stage, 0)
}

// recordRetryControlSlots dispatches one control stage for the named family
// slots before a shared barrier. Shared preparation stages use slot zero,
// whose binding reads both family decisions, or gpuFinderRetrySecondAlone when
// the second family is traversed alone; pass admission uses each traversed
// family's own slot so each family updates only its own evidence.
func (preparer *gpuFinderPassPreparer) recordRetryControlSlots(
	recorder *vulki.Recorder,
	stage uint32,
	slots ...int,
) error {
	if err := preparer.ensureRetryControl(); err != nil {
		return err
	}
	if err := recorder.Fill(
		preparer.averageParams,
		gpuFinderRetryControlStage,
		4,
		stage,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU retry-control stage: %w", err)
	}
	if err := recorder.Barrier(preparer.averageParams); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry-control stage: %w", err)
	}
	for _, slot := range slots {
		if slot < 0 || slot >= len(preparer.retryControlBindings) ||
			preparer.retryControlBindings[slot] == nil {
			return fmt.Errorf("jabcode: resident GPU retry control has no lane %d", slot)
		}
		if err := recorder.Dispatch(
			preparer.retryControlKernel,
			preparer.retryControlBindings[slot],
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU retry control: %w", err)
		}
	}
	written := []*vulki.Buffer{
		preparer.averageParams,
		preparer.resident.binarizer.params,
		preparer.resident.binarizer.scanParams,
		preparer.resident.binarizer.chainParams,
	}
	for _, slot := range slots {
		bound := preparer.retryControlBound[slot]
		written = append(written, bound.decision, bound.gate)
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry control: %w", err)
	}
	return nil
}

func (preparer *gpuFinderPassPreparer) recordAverageBatchRetry(
	recorder *vulki.Recorder,
) error {
	if err := preparer.validateAverage(); err != nil {
		return err
	}
	resident := preparer.resident
	bindings, err := resident.preparedBindingsFor(resident.balanced)
	if err != nil {
		return err
	}
	if err := recorder.DispatchIndirect(
		preparer.averageKernel,
		preparer.averageBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectAverage,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU finder average: %w", err)
	}
	if err := recorder.Barrier(preparer.averagePartials); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder-average partials: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.averageReduceKernel,
		preparer.averageReduceBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectReduce,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU finder-average reduction: %w", err)
	}
	if err := recorder.Barrier(
		preparer.averageResult,
		resident.binarizer.params,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder-average reduction: %w", err)
	}
	_, err = resident.recordPreparedBinarizationIndirectLocked(
		recorder,
		bindings,
		preparer.scanChannels,
		preparer.averageParams,
		gpuFinderRetryDispatchOffsets,
		false,
	)
	return err
}

func (preparer *gpuFinderPassPreparer) recordPitchACFIndirect(
	recorder *vulki.Recorder,
) error {
	if err := recorder.DispatchIndirect(
		preparer.pitchKernel,
		preparer.pitchBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectPitchSample,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU pitch samples: %w", err)
	}
	if err := recorder.Barrier(preparer.pitchSamples); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU pitch samples: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.pitchLagSumsKernel,
		preparer.pitchLagSumsBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectPitchOne,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU pitch sums: %w", err)
	}
	if err := recorder.Barrier(preparer.pitchLagSums); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU pitch sums: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.pitchLagCenterKernel,
		preparer.pitchLagCenterBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectPitchCenter,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU pitch centering: %w", err)
	}
	if err := recorder.Barrier(preparer.pitchLagCentered); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU centered pitch samples: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.pitchLagACFKernel,
		preparer.pitchLagACFBindings,
		preparer.averageParams,
		gpuFinderRetryIndirectPitchACF,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU pitch autocorrelation: %w", err)
	}
	if err := recorder.Barrier(preparer.pitchLagACF); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU pitch autocorrelation: %w", err)
	}
	return nil
}

func gpuPitchSampleCount(width, height int) int {
	return min(pitchSampleLines, height)*width + min(pitchSampleLines, width)*height
}

func (preparer *gpuFinderPassPreparer) recordPitchScheduleBatch(
	recorder *vulki.Recorder,
) error {
	if err := preparer.ensurePitchSchedule(); err != nil {
		return err
	}
	if err := recorder.Fill(
		preparer.pitchScheduleControl,
		0,
		gpuPitchScheduleControlWords*4,
		math.MaxUint32,
	); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU pitch schedule control: %w", err)
	}
	if err := recorder.Fill(
		preparer.pitchScheduleControl,
		uint64(gpuPitchControlRowPeak*4),
		2*4,
		0,
	); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU pitch peaks: %w", err)
	}
	if err := recorder.Fill(preparer.pitchSchedule, 0, gpuPitchScheduleWords*4, 0); err != nil {
		return fmt.Errorf("jabcode: reset resident GPU retry schedule: %w", err)
	}
	if err := recorder.Barrier(
		preparer.pitchScheduleControl,
		preparer.pitchSchedule,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry schedule reset: %w", err)
	}
	if err := preparer.recordPitchACFIndirect(recorder); err != nil {
		return err
	}
	for stage := gpuPitchStageValley; stage <= gpuPitchStageLag; stage++ {
		if err := recorder.Fill(
			preparer.pitchScheduleControl,
			uint64(gpuPitchControlStage*4),
			4,
			uint32(stage),
		); err != nil {
			return fmt.Errorf("jabcode: select resident GPU pitch stage %d: %w", stage, err)
		}
		if err := recorder.Barrier(preparer.pitchScheduleControl); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU pitch stage %d: %w", stage, err)
		}
		if err := recorder.DispatchIndirect(
			preparer.pitchScheduleKernel,
			preparer.pitchScheduleBinding,
			preparer.averageParams,
			gpuFinderRetryIndirectPitchSelect,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU pitch stage %d: %w", stage, err)
		}
		if err := recorder.Barrier(preparer.pitchScheduleControl); err != nil {
			return fmt.Errorf("jabcode: finish resident GPU pitch stage %d: %w", stage, err)
		}
	}
	return preparer.recordPitchReduction(
		recorder, gpuPitchStageSchedule, preparer.averageParams,
		gpuFinderRetryIndirectPitchOne, "resident descreen",
	)
}

func (preparer *gpuFinderPassPreparer) recordPitchReduction(
	recorder *vulki.Recorder,
	stage uint32,
	indirect *vulki.Buffer,
	offset uint64,
	label string,
) error {
	if err := recorder.Fill(
		preparer.pitchScheduleControl,
		uint64(gpuPitchControlStage*4),
		4,
		stage,
	); err != nil {
		return fmt.Errorf("jabcode: select %s GPU retry reduction: %w", label, err)
	}
	if err := recorder.Barrier(preparer.pitchScheduleControl); err != nil {
		return fmt.Errorf("jabcode: synchronize %s GPU retry reduction: %w", label, err)
	}
	var err error
	if indirect == nil {
		err = recorder.Dispatch(
			preparer.pitchScheduleKernel,
			preparer.pitchScheduleBinding,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		)
	} else {
		err = recorder.DispatchIndirect(
			preparer.pitchScheduleKernel,
			preparer.pitchScheduleBinding,
			indirect,
			offset,
		)
	}
	if err != nil {
		return fmt.Errorf("jabcode: dispatch %s GPU retry reduction: %w", label, err)
	}
	if err := recorder.Barrier(
		preparer.pitchScheduleControl,
		preparer.pitchSchedule,
		preparer.resident.binarizer.seedHistogram,
	); err != nil {
		return fmt.Errorf("jabcode: finish %s GPU retry reduction: %w", label, err)
	}
	return nil
}

func (preparer *gpuFinderPassPreparer) recordScheduledBatchRetry(
	recorder *vulki.Recorder,
	retry int,
) error {
	if retry < finderRetryDescreenFirst || retry > finderRetryPrintSecond {
		return fmt.Errorf("jabcode: invalid resident GPU retry slot %d", retry)
	}
	resident := preparer.resident
	if err := recorder.Fill(
		resident.binarizer.params,
		gpuBinarizerScanCapacityOffset,
		4,
		uint32(resident.binarizer.scanCapacity),
	); err != nil {
		return fmt.Errorf("jabcode: set resident GPU retry scan capacity: %w", err)
	}
	if err := recorder.Fill(
		preparer.pitchScheduleControl,
		uint64(gpuPitchControlSelector*4),
		4,
		uint32(retry),
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU retry slot: %w", err)
	}
	if err := recorder.Fill(
		preparer.pitchScheduleControl,
		uint64(gpuPitchControlStage*4),
		4,
		gpuPitchStageSelect,
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU retry stage: %w", err)
	}
	if err := recorder.Barrier(
		preparer.pitchScheduleControl,
		resident.binarizer.params,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry selection: %w", err)
	}
	if err := recorder.Dispatch(
		preparer.pitchScheduleKernel,
		preparer.pitchScheduleBinding,
		vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU retry selection: %w", err)
	}
	if err := recorder.Barrier(
		preparer.descreenParams,
		preparer.pitchSchedule,
		resident.binarizer.params,
		resident.binarizer.scanParams,
		resident.binarizer.chainParams,
		resident.finderDecisionIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry controls: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.descreenHorizontal,
		preparer.descreenHBindings,
		preparer.pitchSchedule,
		gpuPitchRetryIndirectCanvas,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU horizontal retry filter: %w", err)
	}
	if err := recorder.Barrier(preparer.descreenLinear); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU horizontal retry filter: %w", err)
	}
	if err := recorder.DispatchIndirect(
		preparer.descreenVertical,
		preparer.descreenVBindings,
		preparer.pitchSchedule,
		gpuPitchRetryIndirectCanvas,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU vertical retry filter: %w", err)
	}
	if err := recorder.Barrier(preparer.descreenFiltered); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU retry filter: %w", err)
	}
	bindings, err := resident.preparedBindingsFor(preparer.descreenFiltered)
	if err != nil {
		return err
	}
	_, err = resident.recordPreparedBinarizationIndirectLocked(
		recorder,
		bindings,
		preparer.scanChannels,
		preparer.pitchSchedule,
		gpuPitchRetryDispatchOffsets,
		false,
	)
	return err
}

// closeDescreen releases the lazily-created descreen chain. The descreen
// kernels stay in the shared per-device set; only references are dropped.
func (preparer *gpuFinderPassPreparer) closeDescreen() error {
	var closeErrors []error
	for _, bindings := range []*vulki.BindingSet{
		preparer.descreenVBindings,
		preparer.descreenHBindings,
	} {
		if bindings != nil {
			closeErrors = append(closeErrors, bindings.Close())
		}
	}
	preparer.descreenVBindings = nil
	preparer.descreenHBindings = nil
	preparer.descreenVertical = nil
	preparer.descreenHorizontal = nil
	for _, buffer := range []*vulki.Buffer{
		preparer.descreenFiltered,
		preparer.descreenLinear,
		preparer.descreenParams,
	} {
		if buffer != nil {
			closeErrors = append(closeErrors, buffer.Close())
		}
	}
	preparer.descreenFiltered = nil
	preparer.descreenLinear = nil
	preparer.descreenParams = nil
	return errors.Join(closeErrors...)
}

func (preparer *gpuFinderPassPreparer) Close() error {
	if preparer == nil {
		return nil
	}
	closeErrors := []error{
		preparer.closePitchSchedule(),
		preparer.closeDescreen(),
		preparer.closePitchLag(),
	}
	for slot, bindings := range preparer.retryControlBindings {
		if bindings != nil {
			closeErrors = append(closeErrors, bindings.Close())
			preparer.retryControlBindings[slot] = nil
		}
		preparer.retryControlBound[slot] = struct {
			decision *vulki.Buffer
			other    *vulki.Buffer
			gate     *vulki.Buffer
		}{}
	}
	preparer.retryControlKernel = nil
	if preparer.pitchBindings != nil {
		closeErrors = append(closeErrors, preparer.pitchBindings.Close())
		preparer.pitchBindings = nil
	}
	preparer.pitchKernel = nil
	if preparer.pitchSamples != nil {
		closeErrors = append(closeErrors, preparer.pitchSamples.Close())
		preparer.pitchSamples = nil
	}
	if preparer.averageReduceBindings != nil {
		closeErrors = append(closeErrors, preparer.averageReduceBindings.Close())
		preparer.averageReduceBindings = nil
	}
	preparer.averageReduceKernel = nil
	if preparer.averageResult != nil {
		closeErrors = append(closeErrors, preparer.averageResult.Close())
		preparer.averageResult = nil
	}
	if preparer.averageBindings != nil {
		closeErrors = append(closeErrors, preparer.averageBindings.Close())
		preparer.averageBindings = nil
	}
	preparer.averageKernel = nil
	if preparer.averagePartials != nil {
		closeErrors = append(closeErrors, preparer.averagePartials.Close())
		preparer.averagePartials = nil
	}
	if preparer.averageParams != nil {
		closeErrors = append(closeErrors, preparer.averageParams.Close())
		preparer.averageParams = nil
	}
	preparer.device = nil
	return errors.Join(closeErrors...)
}
