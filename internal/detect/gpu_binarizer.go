//go:build !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
)

//go:embed shaders/finder_row_scan.wgsl
var finderRowScanWGSL string

//go:embed shaders/finder_line_scan.wgsl
var finderLineScanWGSL string

//go:embed shaders/finder_scan_params.wgsl
var finderScanParamsWGSL string

//go:embed shaders/finder_scan_mask_packed.wgsl
var finderScanMaskPackedWGSL string

//go:embed shaders/finder_scan_mask_plane.wgsl
var finderScanMaskPlaneWGSL string

//go:embed shaders/finder_scan_geometry.wgsl
var finderScanGeometryWGSL string

//go:embed shaders/finder_runs_hillis.wgsl
var finderRunsHillisWGSL string

//go:embed shaders/finder_runs_subgroup.wgsl
var finderRunsSubgroupWGSL string

//go:embed shaders/finder_cross_check.wgsl
var finderCrossCheckWGSL string

//go:embed shaders/finder_windows_common.wgsl
var finderWindowsCommonWGSL string

//go:embed shaders/finder_windows_ballot.wgsl
var finderWindowsBallotWGSL string

//go:embed shaders/finder_windows_scan.wgsl
var finderWindowsScanWGSL string

//go:embed shaders/enable_subgroups.wgsl
var enableSubgroupsWGSL string

//go:embed shaders/finder_chain_bindings.wgsl
var finderChainBindingsWGSL string

//go:embed shaders/finder_chain_prelude.wgsl
var finderChainPreludeWGSL string

//go:embed shaders/finder_chain_machines.wgsl
var finderChainMachinesWGSL string

//go:embed shaders/finder_chain_row.wgsl
var finderChainRowWGSL string

//go:embed shaders/finder_chain_current.wgsl
var finderChainCurrentWGSL string

//go:embed shaders/finder_chain_directional_bindings.wgsl
var finderChainDirectionalBindingsWGSL string

//go:embed shaders/finder_chain_directional.wgsl
var finderChainDirectionalWGSL string

//go:embed shaders/finder_chain_directional_current.wgsl
var finderChainDirectionalCurrentWGSL string

//go:embed shaders/finder_chain_directional_entry.wgsl
var finderChainDirectionalEntryWGSL string

//go:embed shaders/finder_chain_rejection_select.wgsl
var finderChainRejectionSelectWGSL string

//go:embed shaders/finder_chain_rejection_noop.wgsl
var finderChainRejectionNoopWGSL string

//go:embed shaders/finder_chain_rejection.wgsl
var finderChainRejectionWGSL string

//go:embed shaders/finder_dispatch_args.wgsl
var finderDispatchArgsWGSL string

//go:embed shaders/finder_directional_control.wgsl
var finderDirectionalControlWGSL string

// finderRegionCapacityWGSL is prepended to every control that sizes or bounds a
// directional record region.
//
//go:embed shaders/finder_region_capacity.wgsl
var finderRegionCapacityWGSL string

// The directional control split in two: the scan half configures the sweep both
// families share, the chain half one family's consumption of it.

//go:embed shaders/finder_scan_control.wgsl
var finderScanControlWGSL string

//go:embed shaders/finder_chain_control.wgsl
var finderChainControlWGSL string

//go:embed shaders/binarizer_primary_control.wgsl
var binarizerPrimaryControlWGSL string

const (
	gpuBinarizerWorkgroupWidth       = 8
	gpuBinarizerWorkgroupHeight      = 8
	gpuPackWorkgroupSize             = 64
	gpuBinarizerParamsSize           = 56
	gpuBinarizerFixedThresholdOffset = 6 * 4
	gpuBinarizerScanCapacityOffset   = 10 * 4
	gpuBinarizerRetryActiveOffset    = 11 * 4
	gpuBinarizerScanChannelsOffset   = 12 * 4
	// Whether any family still wanted this prepared pass, which is not the same
	// as whether the pass ran: the schedule declines a descreen or print pass
	// no image evidence calls for. A family offered a pass the graph then chose
	// not to prepare has still been weighed on it.
	gpuBinarizerRetryDemandedOffset = 13 * 4
	gpuThresholdCellSize            = 32

	// gpuFinderScanCapacity is the smallest raw-hit record capacity of one scan
	// pass.
	gpuFinderScanCapacity = 65536
	// gpuFinderScanPixelsPerRecord is the canvas area each raw-hit record slot
	// covers, for row passes and directional sweeps alike. It must match
	// SCAN_PIXELS_PER_RECORD in finder_region_capacity.wgsl.
	gpuFinderScanPixelsPerRecord = 32
	gpuFinderScanParamsSize      = 16
	gpuFinderScanWorkgroupSize   = 64

	gpuFinderChainParamsSize    = 32
	gpuFinderChainWorkgroupSize = 64

	// Bits 8 and up of the chain flags carry the consumer's row stride.
	gpuChainFlagStrideShift = 8
	// Bits 4 and 5 name the seek channel a directional chain scans, which is
	// the block of the shared seed histogram its hits belong in. The row chain
	// takes that channel per record instead, because one dispatch pair covers
	// every channel the scan produced.
	gpuChainFlagSeekChannelShift = 4
)

// gpuFinderScanInitialCapacity is the raw-hit record capacity a binarizer
// allocates for its largest canvas.
func gpuFinderScanInitialCapacity(width, height int) int {
	return max(gpuFinderScanCapacity, width*height/gpuFinderScanPixelsPerRecord)
}

// gpuFinderScanBufferSize returns the record buffer bytes for a capacity.
func gpuFinderScanBufferSize(capacity int) int {
	return gpuFinderScanHeaderBytes + capacity*gpuFinderScanRecordWords*4
}

// gpuFinderChainBufferSize returns the chain outcome buffer bytes for a
// capacity.
func gpuFinderChainBufferSize(capacity int) int {
	return capacity * gpuFinderChainOutcomeWords * 4
}

type gpuBinarizerStage struct {
	kernel   *vulki.Kernel
	bindings *vulki.BindingSet
}

type gpuBinarizerIndirectOffsets struct {
	canvas uint64
	blocks uint64
	pack   uint64
	scan   uint64
	chain  uint64
}

// gpuBinarizer is a measurement surface for the fused RGB classification and
// binary-filter chain. Its buffers and bindings are reused across calls; the
// compute kernels come from a shared per-device set so concurrent route
// contexts do not recompile WGSL. It is deliberately internal until parity
// and transfer measurements establish a useful integration boundary.
type gpuBinarizer struct {
	mu sync.Mutex

	device      *vulki.Device
	kernels     *gpuDecodeKernels
	ownsKernels bool
	ownsDevice  bool
	closed      bool
	maxWidth    int
	maxHeight   int

	input *vulki.Buffer
	// colorSource is the balanced image the directional chain samples for its
	// colour-signal verdict. It is nil for binarizers whose owner keeps no
	// balanced image, and then the host answers that question instead.
	colorSource *vulki.Buffer
	thresholds  *vulki.Buffer
	rawMasks    *vulki.Buffer
	finalMasks  *vulki.Buffer
	packedMasks *vulki.Buffer
	params      *vulki.Buffer
	hostMasks   []byte

	// The directional sweep's own record, counter and parameter buffers. The
	// row scan's scanRecords carries a different layout and cannot be shared.
	// Created on the first directional pass rather than at initialization: the
	// record buffer alone is 8 MB, and a pass whose row walk settles never
	// needs any of them. How many reads that is has never been counted.
	dirRecords       *vulki.Buffer
	dirCounters      *vulki.Buffer
	dirParams        *vulki.Buffer
	dirBindings      *vulki.BindingSet
	dirChainOutcomes *vulki.Buffer
	// dirSummary holds the counters and module histogram the chain folds every
	// hit into, so a direction reads back one small block instead of one record
	// per hit.
	dirSummary     *vulki.Buffer
	dirChainParams *vulki.Buffer
	// dirArgs is the chain's indirect dispatch command, written on the device
	// from the scan's own counter so that count never comes back to the host.
	dirArgs *vulki.Buffer

	scanRecords  *vulki.Buffer
	scanParams   *vulki.Buffer
	scanCapacity int

	// onRetainedAllocation reports lazy allocation beyond the context's
	// admitted base, in bytes. The route context
	// pool charges it to its memory budget. Called under this binarizer's mutex,
	// so the hook must not wait on locks this binarizer's callers hold.
	onRetainedAllocation func(delta uint64)

	chainOutcomes *vulki.Buffer
	chainParams   *vulki.Buffer

	// rowSummary folds every hit's counters per scan channel, and rowCompacted
	// holds only the candidates the finder fold can act on. dirBatchSummary and
	// dirBatchOutcomes keep the same two for each swept direction of a pass.
	dirBatchSummary  *vulki.Buffer
	dirBatchOutcomes *vulki.Buffer
	rowSummary       *vulki.Buffer
	rowCompacted     *vulki.Buffer

	// seedHistogram is the module-size distribution both the row chain and the
	// directional chain add into, across every scan of one locate. Its only
	// consumer reads it once, so it accumulates here rather than riding back in
	// each summary.
	//
	// It holds one block per seek channel. The families share a workspace but
	// not a distribution: the retry schedule is derived from it, so one family's
	// seeds shifting the other's descreen and print pitch would let a locate
	// this build only compiles in decide the other's passes.
	seedHistogram *vulki.Buffer
	chainStageErr error

	classify gpuBinarizerStage
	filter   gpuBinarizerStage
	pack     gpuBinarizerStage
	scan     gpuBinarizerStage
	chain    gpuBinarizerStage
	chainBSI gpuBinarizerStage
}

func newGPUBinarizer(maxWidth, maxHeight int) (*gpuBinarizer, error) {
	device, err := vulki.Open()
	if err != nil {
		return nil, fmt.Errorf("jabcode: open GPU binarizer device: %w", err)
	}
	kernels := newGPUDecodeKernels(device)
	binarizer, err := newGPUBinarizerPipelineWithDevice(device, kernels, maxWidth, maxHeight, true)
	if err == nil {
		// A standalone binarizer compiles its chain kernels up front; only
		// the shared decode workspace warms them in the background.
		err = kernels.compileFinderChains()
	}
	if err != nil {
		if binarizer != nil {
			_ = binarizer.Close()
		}
		_ = kernels.Close()
		_ = device.Close()
		return nil, err
	}
	binarizer.ownsDevice = true
	binarizer.ownsKernels = true
	return binarizer, nil
}

func newGPUBinarizerPipelineWithDevice(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	maxWidth, maxHeight int,
	hostInput bool,
) (*gpuBinarizer, error) {
	if device == nil || device.Closed() {
		return nil, fmt.Errorf("jabcode: GPU binarizer device is closed")
	}
	if maxWidth <= 0 || maxHeight <= 0 {
		return nil, fmt.Errorf("jabcode: GPU binarizer dimensions must be positive")
	}
	area := uint64(maxWidth) * uint64(maxHeight)
	if area > uint64(math.MaxUint32) || area > uint64(math.MaxInt) {
		return nil, fmt.Errorf("jabcode: GPU binarizer image area exceeds shader limits")
	}

	b := &gpuBinarizer{device: device, kernels: kernels, maxWidth: maxWidth, maxHeight: maxHeight}
	if err := b.initialize(hostInput); err != nil {
		_ = b.closeResources()
		return nil, err
	}
	return b, nil
}

func (b *gpuBinarizer) initialize(hostInput bool) error {
	area := uint64(b.maxWidth) * uint64(b.maxHeight)
	maxBlocksX := (b.maxWidth + binMinBlock - 1) / binMinBlock
	maxBlocksY := (b.maxHeight + binMinBlock - 1) / binMinBlock
	thresholdBytes := uint64(maxBlocksX) * uint64(maxBlocksY) * gpuThresholdCellSize

	var err error
	if hostInput {
		b.input, err = b.device.NewBuffer(area * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU input: %w", err)
		}
	}
	b.thresholds, err = b.device.NewBuffer(thresholdBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU thresholds: %w", err)
	}
	b.rawMasks, err = b.device.NewBuffer(area * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU raw masks: %w", err)
	}
	b.finalMasks, err = b.device.NewBuffer(area * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU final masks: %w", err)
	}
	packedWords := (area + 7) / 8
	b.packedMasks, err = b.device.NewBuffer(packedWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU packed masks: %w", err)
	}
	b.hostMasks = make([]byte, packedWords*4)
	b.params, err = b.device.NewBuffer(gpuBinarizerParamsSize)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU parameters: %w", err)
	}

	b.classify.kernel, err = b.kernels.classifyRGB()
	if err != nil {
		return err
	}
	if hostInput {
		b.classify.bindings, err = b.classify.kernel.NewBindings(
			vulki.BindBuffer(0, b.input),
			vulki.BindBuffer(1, b.thresholds),
			vulki.BindBuffer(2, b.rawMasks),
			vulki.BindBuffer(3, b.params),
		)
		if err != nil {
			return fmt.Errorf("jabcode: bind GPU RGB classifier: %w", err)
		}
	}
	b.filter, err = b.newStage(
		b.kernels.filterBinary,
		vulki.BindBuffer(0, b.rawMasks),
		vulki.BindBuffer(1, b.finalMasks),
		vulki.BindBuffer(2, b.params),
	)
	if err != nil {
		return fmt.Errorf("jabcode: create GPU binary filter: %w", err)
	}
	b.pack, err = b.newStage(
		b.kernels.packMasks,
		vulki.BindBuffer(0, b.finalMasks),
		vulki.BindBuffer(1, b.packedMasks),
		vulki.BindBuffer(2, b.params),
	)
	if err != nil {
		return fmt.Errorf("jabcode: create GPU mask packer: %w", err)
	}
	b.scanCapacity = gpuFinderScanInitialCapacity(b.maxWidth, b.maxHeight)
	b.scanRecords, err = b.device.NewBuffer(uint64(gpuFinderScanBufferSize(b.scanCapacity)))
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder scan records: %w", err)
	}
	b.scanParams, err = b.device.NewBuffer(gpuFinderScanParamsSize)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder scan parameters: %w", err)
	}
	b.scan, err = b.newStage(
		b.kernels.finderRowScan,
		vulki.BindBuffer(0, b.packedMasks),
		vulki.BindBuffer(1, b.scanRecords),
		vulki.BindBuffer(2, b.scanParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: create GPU finder row scan: %w", err)
	}
	b.chainOutcomes, err = b.device.NewBuffer(uint64(gpuFinderChainBufferSize(b.scanCapacity)))
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder chain outcomes: %w", err)
	}
	b.chainParams, err = b.device.NewBuffer(gpuFinderChainParamsSize)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder chain parameters: %w", err)
	}
	b.rowSummary, err = b.device.NewBuffer(gpuRowSummaryBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder chain summary: %w", err)
	}
	b.seedHistogram, err = b.device.NewBuffer(moduleSeedsBuckets * moduleSeedsChannels * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU seed histogram: %w", err)
	}
	b.rowCompacted, err = b.device.NewBuffer(gpuRowCompactBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder chain compacted list: %w", err)
	}
	// The chain stages bind lazily in chainChannels once the shared kernels
	// finish their background compilation.
	return nil
}

// chainChannels reports which requested channels get device chain outcomes
// this pass, binding the chain stages on first use after the shared kernels
// finish compiling. A failed stage bind latches chain use off rather than
// retrying every pass.
func (b *gpuBinarizer) chainChannels(channelMask uint32) uint32 {
	if channelMask == 0 || b.chainStageErr != nil ||
		!b.kernels.finderChainsReady() {
		return 0
	}
	if b.chain.bindings == nil {
		// A binarizer without a balanced image binds the packed masks in the
		// colour slot: the kernel never reads it, because the parameter flag
		// that enables the colour stage stays clear, and Vulkan still needs
		// every declared binding filled.
		colorSource := b.colorSource
		if colorSource == nil {
			colorSource = b.packedMasks
		}
		stage, err := b.newStage(
			b.kernels.finderChain,
			vulki.BindBuffer(0, b.packedMasks),
			vulki.BindBuffer(1, b.scanRecords),
			vulki.BindBuffer(2, b.chainOutcomes),
			vulki.BindBuffer(3, b.chainParams),
			vulki.BindBuffer(4, colorSource),
			vulki.BindBuffer(5, b.rowSummary),
			vulki.BindBuffer(6, b.rowCompacted),
			vulki.BindBuffer(7, b.seedHistogram),
		)
		if err != nil {
			b.chainStageErr = err
			return 0
		}
		b.chain = stage
		if bsiFamilyFinderEnabled {
			stageBSI, err := b.newStage(
				b.kernels.finderChainBSI,
				vulki.BindBuffer(0, b.packedMasks),
				vulki.BindBuffer(1, b.scanRecords),
				vulki.BindBuffer(2, b.chainOutcomes),
				vulki.BindBuffer(3, b.chainParams),
				vulki.BindBuffer(4, colorSource),
				vulki.BindBuffer(5, b.rowSummary),
				vulki.BindBuffer(6, b.rowCompacted),
				vulki.BindBuffer(7, b.seedHistogram),
			)
			if err != nil {
				b.chainStageErr = err
				return 0
			}
			b.chainBSI = stageBSI
		}
	}
	available := channelMask & (1 << 1)
	if bsiFamilyFinderEnabled {
		available |= channelMask & (1 << 0)
	}
	return available
}

func (b *gpuBinarizer) newStage(
	kernel func() (*vulki.Kernel, error),
	buffers ...vulki.BufferBinding,
) (gpuBinarizerStage, error) {
	shared, err := kernel()
	if err != nil {
		return gpuBinarizerStage{}, err
	}
	bindings, err := shared.NewBindings(buffers...)
	if err != nil {
		return gpuBinarizerStage{}, err
	}
	return gpuBinarizerStage{kernel: shared, bindings: bindings}, nil
}

func (b *gpuBinarizer) Binarize(bm *core.Bitmap, blkThs []float32, printLevels bool) ([3]*core.Bitmap, error) {
	var empty [3]*core.Bitmap
	if bm == nil || bm.Width <= 0 || bm.Height <= 0 || bm.Channels != 4 {
		return empty, fmt.Errorf("jabcode: GPU binarizer requires a non-empty packed RGBA bitmap")
	}
	if bm.Width > b.maxWidth || bm.Height > b.maxHeight {
		return empty, fmt.Errorf("jabcode: GPU binarizer image %dx%d exceeds configured maximum %dx%d", bm.Width, bm.Height, b.maxWidth, b.maxHeight)
	}
	pixelCount := bm.Width * bm.Height
	if len(bm.Pix) != pixelCount*4 {
		return empty, fmt.Errorf("jabcode: GPU binarizer requires a non-empty packed RGBA bitmap")
	}
	if blkThs != nil && len(blkThs) < 3 {
		return empty, fmt.Errorf("jabcode: GPU binarizer needs three fixed thresholds")
	}

	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed || b.device == nil || b.device.Closed() {
		return empty, fmt.Errorf("jabcode: GPU binarizer is closed")
	}
	if b.input == nil || b.classify.bindings == nil {
		return empty, fmt.Errorf("jabcode: GPU binarizer has no host-input path")
	}

	params, thresholdData := gpuBinarizerInputs(bm, blkThs, printLevels)
	packedMasks := b.hostMasks[:((pixelCount+7)/8)*4]
	recorder, err := b.device.NewRecorder()
	if err != nil {
		return empty, fmt.Errorf("jabcode: create GPU binarizer recorder: %w", err)
	}
	defer recorder.Close()
	phaseprobe.Count("upload.binarizer_input", len(bm.Pix))
	if err := recorder.Upload(b.input, 0, bm.Pix); err != nil {
		return empty, fmt.Errorf("jabcode: upload GPU binarizer image: %w", err)
	}
	phaseprobe.Count("upload.binarizer_thresholds", len(thresholdData))
	if err := recorder.Upload(b.thresholds, 0, thresholdData); err != nil {
		return empty, fmt.Errorf("jabcode: upload GPU binarizer thresholds: %w", err)
	}
	if err := recordGPUUpdate(recorder, "upload.binarizer_params", b.params, 0, params); err != nil {
		return empty, fmt.Errorf("jabcode: update GPU binarizer parameters: %w", err)
	}
	if err := b.recordCompute(recorder, bm.Width, bm.Height); err != nil {
		return empty, err
	}
	phaseprobe.Count("download.packed_masks", len(packedMasks))
	if err := recorder.Download(b.packedMasks, 0, packedMasks); err != nil {
		return empty, fmt.Errorf("jabcode: download GPU binarizer masks: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return empty, fmt.Errorf("jabcode: run GPU binarizer: %w", err)
	}
	return unpackGPUBinarizerMasks(bm, packedMasks), nil
}

// gpuMaskExpand maps twelve packed mask bits - four pixels carrying three
// channel bits each - to the three four-byte runs those pixels expand to.
// Every route that binarizes on the device expands a whole frame this way, so
// the byte-at-a-time form showed up as one of the largest consumers in the
// profile once routes stopped falling back to the CPU. One entry is twelve
// contiguous bytes, so a lookup touches a single cache line, and real masks run
// in long all-set and all-clear stretches, which keeps the hot entries
// resident.
var gpuMaskExpand = func() *[4096][3]uint32 {
	table := new([4096][3]uint32)
	for index := range table {
		for pixel := range 4 {
			for channel := range 3 {
				if index&(1<<(pixel*3+channel)) != 0 {
					table[index][channel] |= uint32(0xFF) << (pixel * 8)
				}
			}
		}
	}
	return table
}()

func unpackGPUBinarizerMasks(bm *core.Bitmap, packedMasks []byte) [3]*core.Bitmap {
	pixelCount := bm.Width * bm.Height
	var rgb [3]*core.Bitmap
	for channel := range rgb {
		rgb[channel] = newBinary(bm)
	}
	wordCount := (pixelCount + 7) / 8
	core.ParallelChunks(wordCount, 1024, func(lo, hi int) {
		red, green, blue := rgb[0].Pix, rgb[1].Pix, rgb[2].Pix
		pixel := lo * 8
		for word := lo; word < hi; word++ {
			packed := binary.LittleEndian.Uint32(packedMasks[word*4:])
			if pixel+8 <= pixelCount {
				low := &gpuMaskExpand[packed&0xFFF]
				high := &gpuMaskExpand[(packed>>12)&0xFFF]
				// One packed word is eight pixels, so each channel's whole
				// contribution is a single 64-bit store.
				binary.LittleEndian.PutUint64(red[pixel:], uint64(low[0])|uint64(high[0])<<32)
				binary.LittleEndian.PutUint64(green[pixel:], uint64(low[1])|uint64(high[1])<<32)
				binary.LittleEndian.PutUint64(blue[pixel:], uint64(low[2])|uint64(high[2])<<32)
				pixel += 8
				continue
			}
			for lane := 0; lane < 8 && pixel < pixelCount; lane++ {
				mask := packed & 7
				rgb[0].Pix[pixel] = b2byte(mask&1 != 0)
				rgb[1].Pix[pixel] = b2byte(mask&2 != 0)
				rgb[2].Pix[pixel] = b2byte(mask&4 != 0)
				packed >>= 3
				pixel++
			}
		}
	})
	return rgb
}

func (b *gpuBinarizer) recordCompute(recorder *vulki.Recorder, width, height int) error {
	return b.recordComputeWithClassifier(recorder, b.classify.bindings, width, height)
}

func (b *gpuBinarizer) recordComputeWithClassifier(
	recorder *vulki.Recorder,
	classifier *vulki.BindingSet,
	width, height int,
) error {
	pixelCount := width * height
	pixelGroups := vulki.Workgroups{
		X: uint32((width + gpuBinarizerWorkgroupWidth - 1) / gpuBinarizerWorkgroupWidth),
		Y: uint32((height + gpuBinarizerWorkgroupHeight - 1) / gpuBinarizerWorkgroupHeight),
		Z: 1,
	}
	if err := recorder.Dispatch(b.classify.kernel, classifier, pixelGroups); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU RGB classifier: %w", err)
	}
	if err := recorder.Barrier(b.rawMasks); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU RGB classifier: %w", err)
	}
	if err := recorder.Dispatch(b.filter.kernel, b.filter.bindings, pixelGroups); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU binary filter: %w", err)
	}
	if err := recorder.Barrier(b.finalMasks); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU binary filter: %w", err)
	}
	packGroups := vulki.Workgroups{
		X: uint32(((pixelCount+7)/8 + gpuPackWorkgroupSize - 1) / gpuPackWorkgroupSize),
		Y: 1,
		Z: 1,
	}
	if err := recorder.Dispatch(b.pack.kernel, b.pack.bindings, packGroups); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU mask packer: %w", err)
	}
	return nil
}

// recordComputeWithClassifierIndirect appends the same mask pipeline behind
// device-authored dispatch records. A declined retry therefore launches no
// canvas-sized work and leaves no host-visible admission bit.
func (b *gpuBinarizer) recordComputeWithClassifierIndirect(
	recorder *vulki.Recorder,
	classifier *vulki.BindingSet,
	indirect *vulki.Buffer,
	offsets gpuBinarizerIndirectOffsets,
	clearPacked bool,
) error {
	// An inactive retry skips every producer. Clear the packed result first so
	// a later directional walk observes an empty pass instead of the preceding
	// retry's masks. Active retries overwrite the live prefix in the pack stage.
	if clearPacked {
		if err := recorder.Fill(b.packedMasks, 0, b.packedMasks.Size(), 0); err != nil {
			return fmt.Errorf("jabcode: clear indirect GPU packed masks: %w", err)
		}
		if err := recorder.Barrier(b.packedMasks); err != nil {
			return fmt.Errorf("jabcode: synchronize indirect GPU packed-mask reset: %w", err)
		}
	}
	if err := recorder.DispatchIndirect(
		b.classify.kernel, classifier, indirect, offsets.canvas,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch indirect GPU RGB classifier: %w", err)
	}
	if err := recorder.Barrier(b.rawMasks); err != nil {
		return fmt.Errorf("jabcode: synchronize indirect GPU RGB classifier: %w", err)
	}
	if err := recorder.DispatchIndirect(
		b.filter.kernel, b.filter.bindings, indirect, offsets.canvas,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch indirect GPU binary filter: %w", err)
	}
	if err := recorder.Barrier(b.finalMasks); err != nil {
		return fmt.Errorf("jabcode: synchronize indirect GPU binary filter: %w", err)
	}
	if err := recorder.DispatchIndirect(
		b.pack.kernel, b.pack.bindings, indirect, offsets.pack,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch indirect GPU mask packer: %w", err)
	}
	return nil
}

// recordFinderScanIndirect keeps retry admission device-side through the row
// scan and every requested family chain. The controls and dispatches were
// written together, so this path needs no parameter upload or host count
// decision.
func (b *gpuBinarizer) recordFinderScanIndirect(
	recorder *vulki.Recorder,
	channelMask uint32,
	indirect *vulki.Buffer,
	offsets gpuBinarizerIndirectOffsets,
) (uint32, error) {
	chainChannels := b.chainChannels(channelMask)
	if chainChannels&channelMask != channelMask {
		return 0, fmt.Errorf("jabcode: resident GPU retry finder chain is unavailable")
	}
	if err := recorder.Fill(b.rowSummary, 0, gpuRowSummaryBytes, 0); err != nil {
		return 0, fmt.Errorf("jabcode: clear indirect GPU finder summary: %w", err)
	}
	if err := recorder.Fill(b.scanRecords, 0, gpuFinderScanHeaderBytes, 0); err != nil {
		return 0, fmt.Errorf("jabcode: clear indirect GPU finder scan counter: %w", err)
	}
	if err := recorder.Barrier(b.rowSummary, b.scanRecords, b.packedMasks); err != nil {
		return 0, fmt.Errorf("jabcode: synchronize indirect GPU finder reset: %w", err)
	}
	if err := recorder.DispatchIndirect(
		b.scan.kernel, b.scan.bindings, indirect, offsets.scan,
	); err != nil {
		return 0, fmt.Errorf("jabcode: dispatch indirect GPU finder row scan: %w", err)
	}
	if err := recorder.Barrier(b.scanRecords); err != nil {
		return 0, fmt.Errorf("jabcode: synchronize indirect GPU finder row scan: %w", err)
	}
	if chainChannels&(1<<currentFamilySeekChannel) != 0 {
		if err := recorder.DispatchIndirect(
			b.chain.kernel, b.chain.bindings, indirect, offsets.chain,
		); err != nil {
			return 0, fmt.Errorf("jabcode: dispatch indirect GPU finder chain: %w", err)
		}
	}
	if chainChannels&(1<<bsiFamilySeekChannel) != 0 {
		if err := recorder.DispatchIndirect(
			b.chainBSI.kernel, b.chainBSI.bindings, indirect, offsets.chain,
		); err != nil {
			return 0, fmt.Errorf("jabcode: dispatch indirect GPU BSI finder chain: %w", err)
		}
	}
	if err := recorder.Barrier(
		b.chainOutcomes, b.rowSummary, b.rowCompacted, b.seedHistogram,
	); err != nil {
		return 0, fmt.Errorf("jabcode: synchronize indirect GPU finder outcomes: %w", err)
	}
	return chainChannels, nil
}

func gpuBinarizerInputs(bm *core.Bitmap, blkThs []float32, printLevels bool) (params, thresholds []byte) {
	params = make([]byte, gpuBinarizerParamsSize)
	binary.LittleEndian.PutUint32(params[0:], uint32(bm.Width))
	binary.LittleEndian.PutUint32(params[4:], uint32(bm.Height))
	flags := uint32(0)
	if blkThs != nil {
		flags |= 1
		binary.LittleEndian.PutUint32(params[24:], math.Float32bits(blkThs[0]))
		binary.LittleEndian.PutUint32(params[28:], math.Float32bits(blkThs[1]))
		binary.LittleEndian.PutUint32(params[32:], math.Float32bits(blkThs[2]))
		binary.LittleEndian.PutUint32(params[8:], 1)
		binary.LittleEndian.PutUint32(params[12:], 1)
		binary.LittleEndian.PutUint32(params[16:], 1)
		thresholds = make([]byte, gpuThresholdCellSize)
	} else {
		bs := capInt(min(bm.Width, bm.Height)/binThresholdDivisor, binMinBlock, binMaxBlock)
		anchors, means, blocksX, blocksY := blockThresholds(bm, bs)
		binary.LittleEndian.PutUint32(params[8:], uint32(bs))
		binary.LittleEndian.PutUint32(params[12:], uint32(blocksX))
		binary.LittleEndian.PutUint32(params[16:], uint32(blocksY))
		thresholds = make([]byte, len(means)*gpuThresholdCellSize)
		for index := range means {
			for channel := range 3 {
				binary.LittleEndian.PutUint32(thresholds[index*gpuThresholdCellSize+channel*4:], math.Float32bits(float32(anchors[index][channel])))
				binary.LittleEndian.PutUint32(thresholds[index*gpuThresholdCellSize+16+channel*4:], math.Float32bits(float32(means[index][channel])))
			}
		}
	}
	if printLevels {
		flags |= 2
	}
	binary.LittleEndian.PutUint32(params[20:], flags)
	return params, thresholds
}

func (b *gpuBinarizer) Close() error {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	b.closed = true
	return b.closeResources()
}

func (b *gpuBinarizer) closeResources() error {
	var closeErrors []error
	closeErrors = append(closeErrors, b.closeDirectional())
	// The stage kernels belong to the shared per-device set; only the binding
	// sets are this instance's to close.
	for _, stage := range []*gpuBinarizerStage{&b.chainBSI, &b.chain, &b.scan, &b.pack, &b.filter, &b.classify} {
		if stage.bindings != nil {
			closeErrors = append(closeErrors, stage.bindings.Close())
			stage.bindings = nil
		}
		stage.kernel = nil
	}
	for _, buffer := range []*vulki.Buffer{
		b.chainParams, b.chainOutcomes, b.scanParams, b.scanRecords,
		b.params, b.dirBatchOutcomes, b.dirBatchSummary, b.packedMasks, b.finalMasks, b.rawMasks, b.thresholds, b.input,
		b.rowSummary, b.rowCompacted,
	} {
		if buffer != nil {
			closeErrors = append(closeErrors, buffer.Close())
		}
	}
	b.chainParams = nil
	b.chainOutcomes = nil
	b.rowSummary = nil
	b.rowCompacted = nil
	b.scanParams = nil
	b.scanRecords = nil
	b.params = nil
	b.packedMasks = nil
	b.finalMasks = nil
	b.rawMasks = nil
	b.thresholds = nil
	b.input = nil
	b.hostMasks = nil
	if b.ownsKernels {
		closeErrors = append(closeErrors, b.kernels.Close())
	}
	b.kernels = nil
	if b.ownsDevice && b.device != nil {
		closeErrors = append(closeErrors, b.device.Close())
	}
	b.device = nil
	return errors.Join(closeErrors...)
}
