//go:build !js

package detect

import (
	"errors"
	"fmt"
	"sync"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
)

const (
	gpuRGBHistogramBytes = 3 * 256 * 4
	gpuRGBBoundsBytes    = 8 * 4
)

const (
	gpuPrimaryBinarizerIndirectCanvas = iota * 12
	gpuPrimaryBinarizerIndirectBlocks
	gpuPrimaryBinarizerIndirectPack
	gpuPrimaryBinarizerIndirectScan
	gpuPrimaryBinarizerIndirectChain
	gpuPrimaryBinarizerIndirectBounds
	gpuPrimaryBinarizerIndirectBytes
)

type gpuResidentInputBindings struct {
	histogram *vulki.BindingSet
	balance   *vulki.BindingSet
}

type gpuResidentPreparedBindings struct {
	blocks     *vulki.BindingSet
	classifier *vulki.BindingSet
}

// gpuResidentBinarizer consumes an image buffer that already belongs to its
// borrowed device. Histogram balancing, scale-adaptive block statistics and
// the fused classifier/filter/packer remain on that device; only packed masks
// cross back to the host. Each route context owns one instance, so concurrent
// routes never share its scratch buffers or binding sets.
type gpuResidentBinarizer struct {
	mu     sync.Mutex
	closed bool

	// generation counts binarization passes. Each pass's channel materializer
	// captures the generation at recording time and refuses to expand the
	// shared packed-mask host buffer after a later pass overwrote it.
	generation uint64

	// masksOnHost says the current pass's packed words have already been
	// fetched, so a second host consumer reuses them instead of transferring
	// the same masks again.
	masksOnHost bool

	// rowStride is the finder walk's row spacing, which the batch requires to be
	// every row.
	rowStride int

	device      *vulki.Device
	kernels     *gpuDecodeKernels
	ownsKernels bool
	binarizer   *gpuBinarizer

	histogram *vulki.Buffer
	bounds    *vulki.Buffer
	balanced  *vulki.Buffer

	sampleResult      *vulki.Buffer
	sampleParams      *vulki.Buffer
	moduleCountResult *vulki.Buffer
	alignCells        *vulki.Buffer
	alignParams       *vulki.Buffer
	alignTiles        *vulki.Buffer
	alignRects        *vulki.Buffer
	alignIndirect     *vulki.Buffer
	alignTable        *vulki.Buffer
	ldpcRows          *vulki.Buffer
	ldpcBits          *vulki.Buffer
	ldpcReliability   *vulki.Buffer
	ldpcSoftGraph     *vulki.Buffer
	ldpcMessages      *vulki.Buffer
	ldpcSoftIndirect  *vulki.Buffer
	ldpcParams        *vulki.Buffer
	ldpcNet           *vulki.Buffer
	ldpcMatrixScratch *vulki.Buffer
	ldpcMatrixCache   *vulki.Buffer
	ldpcCatalog       *vulki.Buffer

	payloadParams            *vulki.Buffer
	payloadMap               *vulki.Buffer
	payloadPermutation       *vulki.Buffer
	payloadPermutationCache  *vulki.Buffer
	primaryResult            *vulki.Buffer
	primaryResultControl     *vulki.Buffer
	secondaryIndirect        *vulki.Buffer
	historicalCompact        *vulki.Buffer
	primaryLevelSuccess      *vulki.Buffer
	primaryBinarizerIndirect *vulki.Buffer
	primaryPyramidSuccess    *vulki.Buffer

	metadataParams  *vulki.Buffer
	metadataStatic  *vulki.Buffer
	metadataRecord  *vulki.Buffer
	metadataRows    *vulki.Buffer
	metadataControl gpuMetadataResidentControl

	offsetScores *vulki.Buffer
	offsetParams *vulki.Buffer

	foldParams     *vulki.Buffer
	foldCandidates *vulki.Buffer
	foldPatterns   *vulki.Buffer
	foldRecord     *vulki.Buffer
	foldSelection  *vulki.Buffer
	foldWeak       *vulki.Buffer
	assemblyParams *vulki.Buffer
	assemblyRecord *vulki.Buffer

	familyPoolParams        *vulki.Buffer
	groupParams             *vulki.Buffer
	contextualParams        *vulki.Buffer
	familyPool              *vulki.Buffer
	familyPoolRecord        *vulki.Buffer
	contextualGroups        *vulki.Buffer
	contextualGroupsRecord  *vulki.Buffer
	contextualPool          *vulki.Buffer
	contextualPoolRecord    *vulki.Buffer
	cornerParams            *vulki.Buffer
	cornerRecord            *vulki.Buffer
	finderDecision          *vulki.Buffer
	finderDecisionIndirect  *vulki.Buffer
	finderRowIndirect       *vulki.Buffer
	finderDirectionalCursor *vulki.Buffer
	finderFamilySelect      *vulki.Buffer
	finderLanes             [2]*gpuFinderLane
	finderScanStage         *gpuFinderScanStage
	finderFoldCursor        *vulki.Buffer
	finderGeometryIndirect  *vulki.Buffer

	// A failed submission can leave either cache partly written. The next
	// recorder clears its validity rather than trusting device work that did not
	// complete.
	permutationCacheDirty bool
	ldpcMatrixCacheDirty  bool
	metadataRowsReady     bool

	// foldTemporaries releases the per-call binding sets of a fold recorded into
	// a caller's recorder. They cannot close while that recording is alive, so
	// settleFoldLocateBatch runs them once it has completed or been discarded.
	foldTemporaries []func()

	histogramKernel            *vulki.Kernel
	boundsKernel               *vulki.Kernel
	balanceKernel              *vulki.Kernel
	blocksKernel               *vulki.Kernel
	sampleKernel               *vulki.Kernel
	moduleCountResidentKernel  *vulki.Kernel
	finderGeometryKernel       *vulki.Kernel
	offsetKernel               *vulki.Kernel
	offsetSelectKernel         *vulki.Kernel
	alignKernel                *vulki.Kernel
	alignPrepareKernel         *vulki.Kernel
	alignConfirmKernel         *vulki.Kernel
	alignRectsKernel           *vulki.Kernel
	alignSampleKernel          *vulki.Kernel
	ldpcKernel                 *vulki.Kernel
	ldpcSoftKernel             *vulki.Kernel
	ldpcSoftGraphKernel        *vulki.Kernel
	ldpcSoftPrepareKernel      *vulki.Kernel
	ldpcMatrixKernel           *vulki.Kernel
	ldpcTailMatrixKernel       *vulki.Kernel
	payloadMapKernel           *vulki.Kernel
	payloadPermuteKernel       *vulki.Kernel
	payloadBitsKernel          *vulki.Kernel
	payloadReliabilityKernel   *vulki.Kernel
	admissionFixedKernel       *vulki.Kernel
	metadataPart1Kernel        *vulki.Kernel
	metadataParamsKernel       *vulki.Kernel
	metadataParamsBindings     *vulki.BindingSet
	metadataPaletteKernel      *vulki.Kernel
	metadataPart2Kernel        *vulki.Kernel
	metadataFinishKernel       *vulki.Kernel
	metadataHistoricalKernel   *vulki.Kernel
	metadataPayloadKernel      *vulki.Kernel
	primaryResultKernel        *vulki.Kernel
	secondaryBSIPrepareKernel  *vulki.Kernel
	secondaryBSICrossKernel    *vulki.Kernel
	secondaryBSIMetadataKernel *vulki.Kernel
	secondaryBSIFarKernel      *vulki.Kernel
	secondaryBSIFinishKernel   *vulki.Kernel
	secondaryBSIPayloadKernel  *vulki.Kernel
	secondaryBSIFinalizeKernel *vulki.Kernel
	historicalCompactKernel    *vulki.Kernel
	foldKernel                 *vulki.Kernel
	sortKernel                 *vulki.Kernel
	selectKernel               *vulki.Kernel
	assemblyKernel             *vulki.Kernel
	poolKernel                 *vulki.Kernel
	cornerKernel               *vulki.Kernel
	seekKernel                 *vulki.Kernel
	consensus                  gpuFinderConsensus
	finderDecisionKernel       *vulki.Kernel
	binarizerPrimaryKernel     *vulki.Kernel

	metadataPart1Bindings        *vulki.BindingSet
	metadataPaletteBindings      *vulki.BindingSet
	metadataPart2Bindings        *vulki.BindingSet
	metadataFinishBindings       *vulki.BindingSet
	metadataHistoricalBindings   *vulki.BindingSet
	metadataLDPCBindings         *vulki.BindingSet
	metadataPayloadBindings      *vulki.BindingSet
	primaryResultBindings        *vulki.BindingSet
	secondaryBSIPrepareBindings  *vulki.BindingSet
	secondaryBSICrossBindings    *vulki.BindingSet
	secondaryBSIMetadataBindings *vulki.BindingSet
	secondaryBSIFarBindings      *vulki.BindingSet
	secondaryBSIFinishBindings   *vulki.BindingSet
	secondaryBSIPayloadBindings  *vulki.BindingSet
	secondaryBSIFinalizeBindings *vulki.BindingSet
	historicalCompactBindings    *vulki.BindingSet
	sampleBindings               *vulki.BindingSet
	moduleCountResidentBindings  *vulki.BindingSet
	finderGeometryBindings       *vulki.BindingSet
	binarizerPrimaryBindings     *vulki.BindingSet
	offsetBindings               *vulki.BindingSet
	offsetSelectBindings         *vulki.BindingSet
	alignBindings                *vulki.BindingSet
	alignPrepareBindings         *vulki.BindingSet
	alignConfirmBindings         *vulki.BindingSet
	alignRectsBindings           *vulki.BindingSet
	alignSampleBindings          *vulki.BindingSet
	ldpcBindings                 *vulki.BindingSet
	ldpcSoftBindings             *vulki.BindingSet
	ldpcSoftGraphBindings        *vulki.BindingSet
	ldpcSoftPrepareBindings      *vulki.BindingSet
	ldpcMatrixBindings           *vulki.BindingSet
	ldpcTailMatrixBindings       *vulki.BindingSet
	payloadMapBindings           *vulki.BindingSet
	payloadPermuteBindings       *vulki.BindingSet
	payloadBitsBindings          *vulki.BindingSet
	payloadReliabilityBindings   *vulki.BindingSet
	admissionFixedBindings       *vulki.BindingSet
	boundsBindings               *vulki.BindingSet
	inputBindings                map[*vulki.Buffer]gpuResidentInputBindings
	preparedBindings             map[*vulki.Buffer]gpuResidentPreparedBindings
}

func newGPUResidentBinarizerWithDevice(
	device *vulki.Device,
	maxWidth, maxHeight int,
) (*gpuResidentBinarizer, error) {
	kernels := newGPUDecodeKernels(device)
	resident, err := newGPUResidentBinarizerWithKernels(device, kernels, maxWidth, maxHeight)
	if err == nil {
		// A standalone resident binarizer compiles its chain kernels up
		// front rather than warming them in the background, so its first pass
		// already replays instead of spending one on the CPU twin. It also has
		// no canvas ladder in front of it, so nothing else will carry the
		// device-wide static block that its LDPC and alignment kernels read.
		if err = kernels.compileFinderChains(); err == nil {
			err = kernels.fillStaticResidency()
		}
		if err != nil {
			_ = resident.Close()
		}
	}
	if err != nil {
		_ = kernels.Close()
		return nil, err
	}
	resident.ownsKernels = true
	return resident, nil
}

func newGPUResidentBinarizerWithKernels(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	maxWidth, maxHeight int,
) (*gpuResidentBinarizer, error) {
	binarizer, err := newGPUBinarizerPipelineWithDevice(device, kernels, maxWidth, maxHeight, false)
	if err != nil {
		return nil, err
	}
	resident := &gpuResidentBinarizer{
		device:           device,
		kernels:          kernels,
		binarizer:        binarizer,
		inputBindings:    make(map[*vulki.Buffer]gpuResidentInputBindings),
		preparedBindings: make(map[*vulki.Buffer]gpuResidentPreparedBindings),
	}
	if err := resident.initialize(); err != nil {
		_ = resident.closeResources()
		return nil, err
	}
	return resident, nil
}

func (resident *gpuResidentBinarizer) initialize() error {
	area := uint64(resident.binarizer.maxWidth) * uint64(resident.binarizer.maxHeight)
	var err error
	resident.histogram, err = resident.device.NewBuffer(gpuRGBHistogramBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU RGB histogram: %w", err)
	}
	resident.bounds, err = resident.device.NewBuffer(gpuRGBBoundsBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU RGB bounds: %w", err)
	}
	resident.balanced, err = resident.device.NewBuffer(area * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU balanced image: %w", err)
	}
	resident.primaryLevelSuccess, err = resident.device.NewBuffer(4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU primary level success: %w", err)
	}
	resident.primaryBinarizerIndirect, err = resident.device.NewBuffer(
		gpuPrimaryBinarizerIndirectBytes,
	)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU primary binarizer dispatches: %w", err)
	}
	resident.histogramKernel, err = resident.kernels.histogramRGB()
	if err != nil {
		return err
	}
	resident.boundsKernel, err = resident.kernels.histogramBounds()
	if err != nil {
		return err
	}
	resident.balanceKernel, err = resident.kernels.balanceRGB()
	if err != nil {
		return err
	}
	resident.blocksKernel, err = resident.kernels.blockThresholds()
	if err != nil {
		return err
	}

	resident.boundsBindings, err = resident.boundsKernel.NewBindings(
		vulki.BindBuffer(0, resident.histogram),
		vulki.BindBuffer(1, resident.bounds),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU histogram bounds: %w", err)
	}
	// The chain's colour stage samples the balanced image directly, which is
	// what lets a resident route decide the source-colour signal without the
	// host downloading the frame to answer it per candidate.
	resident.binarizer.colorSource = resident.balanced
	if _, err := resident.preparedBindingsFor(resident.balanced); err != nil {
		return err
	}
	if err := resident.initializeSampler(); err != nil {
		return err
	}
	if err := resident.initializeChannelOffsets(); err != nil {
		return err
	}
	if err := resident.initializeModuleCount(); err != nil {
		return err
	}
	if err := resident.initializeAlignment(); err != nil {
		return err
	}
	if err := resident.initializeLDPC(); err != nil {
		return err
	}
	if err := resident.initializePayload(); err != nil {
		return err
	}
	if err := resident.initializeMetadata(); err != nil {
		return err
	}
	if err := resident.initializePrimaryResult(); err != nil {
		return err
	}
	if err := resident.initializeResidentAlignmentRetry(); err != nil {
		return err
	}
	if err := resident.initializeSecondaryBSI(); err != nil {
		return err
	}
	return resident.initializeFinderFold()
}

func (resident *gpuResidentBinarizer) bindingsFor(
	input *vulki.Buffer,
) (gpuResidentInputBindings, error) {
	if bindings, ok := resident.inputBindings[input]; ok {
		return bindings, nil
	}
	var bindings gpuResidentInputBindings
	var err error
	bindings.histogram, err = resident.histogramKernel.NewBindings(
		vulki.BindBuffer(0, input),
		vulki.BindBuffer(1, resident.histogram),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		return bindings, fmt.Errorf("jabcode: bind resident GPU RGB histogram input: %w", err)
	}
	bindings.balance, err = resident.balanceKernel.NewBindings(
		vulki.BindBuffer(0, input),
		vulki.BindBuffer(1, resident.balanced),
		vulki.BindBuffer(2, resident.bounds),
		vulki.BindBuffer(3, resident.binarizer.params),
	)
	if err != nil {
		_ = bindings.histogram.Close()
		return gpuResidentInputBindings{}, fmt.Errorf("jabcode: bind resident GPU RGB balance input: %w", err)
	}
	resident.inputBindings[input] = bindings
	return bindings, nil
}

func (resident *gpuResidentBinarizer) preparedBindingsFor(
	input *vulki.Buffer,
) (gpuResidentPreparedBindings, error) {
	if bindings, ok := resident.preparedBindings[input]; ok {
		return bindings, nil
	}
	var bindings gpuResidentPreparedBindings
	var err error
	bindings.blocks, err = resident.blocksKernel.NewBindings(
		vulki.BindBuffer(0, input),
		vulki.BindBuffer(1, resident.binarizer.thresholds),
		vulki.BindBuffer(2, resident.binarizer.params),
	)
	if err != nil {
		return bindings, fmt.Errorf("jabcode: bind resident GPU block thresholds: %w", err)
	}
	bindings.classifier, err = resident.binarizer.classify.kernel.NewBindings(
		vulki.BindBuffer(0, input),
		vulki.BindBuffer(1, resident.binarizer.thresholds),
		vulki.BindBuffer(2, resident.binarizer.rawMasks),
		vulki.BindBuffer(3, resident.binarizer.params),
	)
	if err != nil {
		_ = bindings.blocks.Close()
		return gpuResidentPreparedBindings{}, fmt.Errorf("jabcode: bind resident GPU RGB classifier: %w", err)
	}
	resident.preparedBindings[input] = bindings
	return bindings, nil
}

func (resident *gpuResidentBinarizer) releasePreparedBindings(input *vulki.Buffer) error {
	if resident == nil || input == nil {
		return nil
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	bindings, ok := resident.preparedBindings[input]
	if !ok {
		return nil
	}
	delete(resident.preparedBindings, input)
	return errors.Join(bindings.classifier.Close(), bindings.blocks.Close())
}

// releaseInputBindings drops the cached histogram and balance binding sets of
// one input buffer. A route canvas about to replace its grown route buffer
// must release them first: the binding sets hold live references that keep
// the old buffer from closing.
func (resident *gpuResidentBinarizer) releaseInputBindings(input *vulki.Buffer) error {
	if resident == nil || input == nil {
		return nil
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	bindings, ok := resident.inputBindings[input]
	if !ok {
		return nil
	}
	delete(resident.inputBindings, input)
	return errors.Join(bindings.balance.Close(), bindings.histogram.Close())
}

func (resident *gpuResidentBinarizer) recordPrimaryBinarizerControlLocked(
	recorder *vulki.Recorder,
	width, height, scanCapacity int,
	scanChannels uint32,
	pyramidSuccess *vulki.Buffer,
	resetSuccess bool,
) error {
	if resident.binarizerPrimaryBindings == nil {
		kernel, err := resident.kernels.binarizerPrimaryControl()
		if err != nil {
			return err
		}
		bindings, err := kernel.NewBindings(
			vulki.BindBuffer(0, resident.binarizer.params),
			vulki.BindBuffer(1, resident.binarizer.scanParams),
			vulki.BindBuffer(2, resident.binarizer.chainParams),
			vulki.BindBuffer(3, resident.primaryLevelSuccess),
			vulki.BindBuffer(4, resident.primaryBinarizerIndirect),
		)
		if err != nil {
			return fmt.Errorf("jabcode: bind resident GPU primary binarizer control: %w", err)
		}
		resident.binarizerPrimaryKernel = kernel
		resident.binarizerPrimaryBindings = bindings
	}
	resident.primaryPyramidSuccess = pyramidSuccess
	if pyramidSuccess == nil {
		if err := recorder.Fill(resident.primaryLevelSuccess, 0, 4, 0); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU primary level success: %w", err)
		}
	} else {
		if resetSuccess {
			if err := recorder.Fill(pyramidSuccess, 0, 4, 0); err != nil {
				return fmt.Errorf("jabcode: clear resident GPU pyramid success: %w", err)
			}
			if err := recorder.Barrier(pyramidSuccess); err != nil {
				return fmt.Errorf("jabcode: synchronize resident GPU pyramid success reset: %w", err)
			}
		}
		if err := recorder.Copy(resident.primaryLevelSuccess, 0, pyramidSuccess, 0, 4); err != nil {
			return fmt.Errorf("jabcode: load resident GPU pyramid success: %w", err)
		}
	}
	if err := recorder.Fill(
		resident.binarizer.params, 0, gpuBinarizerParamsSize, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU primary binarizer control: %w", err)
	}
	inputs := [...]struct {
		offset uint64
		value  uint32
	}{
		{offset: 0, value: uint32(width)},
		{offset: 4, value: uint32(height)},
		{offset: gpuBinarizerScanCapacityOffset, value: uint32(scanCapacity)},
		// Every later pass's row scan is derived from this block by a control
		// kernel, so the families the batch weighs are named once here.
		{offset: gpuBinarizerScanChannelsOffset, value: scanChannels},
	}
	for _, input := range inputs {
		if err := recorder.Fill(
			resident.binarizer.params, input.offset, 4, input.value,
		); err != nil {
			return fmt.Errorf("jabcode: set resident GPU primary binarizer control: %w", err)
		}
	}
	if err := recorder.Barrier(resident.binarizer.params, resident.primaryLevelSuccess); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU primary binarizer inputs: %w", err)
	}
	if err := recorder.Dispatch(
		resident.binarizerPrimaryKernel,
		resident.binarizerPrimaryBindings,
		vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU primary binarizer control: %w", err)
	}
	if err := recorder.Barrier(
		resident.binarizer.params,
		resident.binarizer.scanParams,
		resident.binarizer.chainParams,
		resident.primaryBinarizerIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU primary binarizer control: %w", err)
	}
	return nil
}

// BinarizePrimaryBatch derives the ordinary current-family control blocks on
// the device. Width, height and the retained raw-record capacity are command
// scalars; all stage-specific geometry and classification state stays resident.
//
// A non-nil into receives the commands instead of a submission of their own,
// so the pyramid can record a level's binarize and fold together while the
// previous level runs. The caller then owns submission: nothing the binarize
// writes is valid before it, and into must be discarded on an error.
//
// The masks come back as shape-only bitmaps with the materializer that fills
// them, as lazyChannelsLocked describes.
func (resident *gpuResidentBinarizer) BinarizePrimaryBatch(
	input *vulki.Buffer,
	width, height int,
	scanChannels uint32,
	pyramidSuccess *vulki.Buffer,
	resetSuccess bool,
	into *vulki.Recorder,
) ([3]*core.Bitmap, func() error, error) {
	var empty [3]*core.Bitmap
	if resident == nil {
		return empty, nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || resident.device == nil || resident.device.Closed() || resident.binarizer == nil {
		return empty, nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	if width <= 0 || height <= 0 || width > resident.binarizer.maxWidth || height > resident.binarizer.maxHeight {
		return empty, nil, fmt.Errorf(
			"jabcode: resident GPU image %dx%d exceeds configured maximum %dx%d",
			width, height, resident.binarizer.maxWidth, resident.binarizer.maxHeight,
		)
	}
	if input == nil || input.Size() < uint64(width*height)*4 {
		return empty, nil, fmt.Errorf("jabcode: resident GPU input buffer is too small")
	}
	if scanChannels == 0 ||
		scanChannels&^finderScanChannelMask(true, bsiFamilyFinderEnabled) != 0 ||
		resident.rowStride != 1 {
		return empty, nil, fmt.Errorf(
			"jabcode: resident GPU primary control requires the ordinary batch pass",
		)
	}
	bindings, err := resident.bindingsFor(input)
	if err != nil {
		return empty, nil, err
	}
	preparedBindings, err := resident.preparedBindingsFor(resident.balanced)
	if err != nil {
		return empty, nil, err
	}
	recorder := into
	if recorder == nil {
		recorder, err = resident.device.NewRecorder()
		if err != nil {
			return empty, nil, fmt.Errorf("jabcode: create resident GPU binarizer recorder: %w", err)
		}
		defer recorder.Close()
	}
	if err := recorder.Fill(resident.histogram, 0, gpuRGBHistogramBytes, 0); err != nil {
		return empty, nil, fmt.Errorf("jabcode: clear resident GPU RGB histogram: %w", err)
	}
	// The row chain below begins this locate's module-size distribution.
	// Clearing at the later fold boundary would erase precisely the initial
	// evidence the resident retry scheduler needs.
	if err := recorder.Fill(
		resident.binarizer.seedHistogram, 0, moduleSeedsBuckets*moduleSeedsChannels*4, 0,
	); err != nil {
		return empty, nil, fmt.Errorf("jabcode: clear resident GPU seed histogram: %w", err)
	}
	if err := recorder.Barrier(resident.binarizer.seedHistogram); err != nil {
		return empty, nil, fmt.Errorf("jabcode: synchronize resident GPU seed histogram reset: %w", err)
	}
	if err := resident.recordPrimaryBinarizerControlLocked(
		recorder, width, height, resident.binarizer.scanCapacity,
		scanChannels,
		pyramidSuccess, resetSuccess,
	); err != nil {
		return empty, nil, err
	}
	if err := recorder.DispatchIndirect(
		resident.histogramKernel, bindings.histogram,
		resident.primaryBinarizerIndirect, gpuPrimaryBinarizerIndirectCanvas,
	); err != nil {
		return empty, nil, fmt.Errorf("jabcode: dispatch resident GPU RGB histogram: %w", err)
	}
	if err := recorder.Barrier(resident.histogram); err != nil {
		return empty, nil, fmt.Errorf("jabcode: synchronize resident GPU RGB histogram: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.boundsKernel, resident.boundsBindings,
		resident.primaryBinarizerIndirect, gpuPrimaryBinarizerIndirectBounds,
	); err != nil {
		return empty, nil, fmt.Errorf("jabcode: dispatch resident GPU histogram bounds: %w", err)
	}
	if err := recorder.Barrier(resident.bounds); err != nil {
		return empty, nil, fmt.Errorf("jabcode: synchronize resident GPU histogram bounds: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.balanceKernel, bindings.balance,
		resident.primaryBinarizerIndirect, gpuPrimaryBinarizerIndirectCanvas,
	); err != nil {
		return empty, nil, fmt.Errorf("jabcode: dispatch resident GPU RGB balance: %w", err)
	}
	if err := recorder.Barrier(resident.balanced); err != nil {
		return empty, nil, fmt.Errorf("jabcode: synchronize resident GPU RGB balance: %w", err)
	}
	chainChannels, err := resident.recordPreparedBinarizationIndirectLocked(
		recorder, preparedBindings, scanChannels,
		resident.primaryBinarizerIndirect,
		gpuBinarizerIndirectOffsets{
			canvas: gpuPrimaryBinarizerIndirectCanvas,
			blocks: gpuPrimaryBinarizerIndirectBlocks,
			pack:   gpuPrimaryBinarizerIndirectPack,
			scan:   gpuPrimaryBinarizerIndirectScan,
			chain:  gpuPrimaryBinarizerIndirectChain,
		},
		true,
	)
	if err != nil {
		return empty, nil, err
	}
	// Checked before anything runs: with every scanned channel chained, the
	// hits stay resident and need no result from this submission, which is what
	// lets a caller-owned recording defer it.
	if chainChannels&scanChannels != scanChannels {
		return empty, nil, fmt.Errorf(
			"jabcode: resident GPU primary row chain is unavailable",
		)
	}
	if into == nil {
		if err := submitAndWait(recorder); err != nil {
			return empty, nil, fmt.Errorf("jabcode: run resident GPU binarizer: %w", err)
		}
	}
	channels, materialize := resident.lazyChannelsLocked(width, height)
	return channels, materialize, nil
}

// lazyChannelsLocked returns the pass's binarized channels as shape-only
// bitmaps plus the materializer that fetches and expands the packed words into
// them on first need. The masks stay on the device until then, and the packed
// host buffer is reused per pass, so the materializer is valid only until this
// binarizer's next pass and fails deterministically afterward.
func (resident *gpuResidentBinarizer) lazyChannelsLocked(
	width, height int,
) ([3]*core.Bitmap, func() error) {
	resident.generation++
	generation := resident.generation
	resident.masksOnHost = false
	var channels [3]*core.Bitmap
	for c := range channels {
		channels[c] = &core.Bitmap{Width: width, Height: height, Channels: 1}
	}
	materialize := func() error {
		resident.mu.Lock()
		defer resident.mu.Unlock()
		if resident.closed || resident.generation != generation {
			return fmt.Errorf("jabcode: resident GPU mask pass was superseded before materialization")
		}
		packedMasks, err := resident.packedMasksLocked(width, height)
		if err != nil {
			return err
		}
		shape := core.Bitmap{Width: width, Height: height}
		filled := unpackGPUBinarizerMasks(&shape, packedMasks)
		for c := range channels {
			channels[c].Pix = filled[c].Pix
		}
		return nil
	}
	return channels, materialize
}

// packedMasksLocked hands back this pass's packed mask words, fetching them
// from the device on the first request and reusing them afterward.
//
// The masks are what every host stage that reads d.Ch needs, and on a decode
// that keeps the finder work on the device no stage asks at all: the row scan,
// the directional sweeps, the sampler and the side-size walk all read the
// device buffer directly. Downloading them with the pass therefore moved the
// largest remaining transfer for nothing on the routes that matter, so the
// fetch waits here for a caller that reads pixels.
func (resident *gpuResidentBinarizer) packedMasksLocked(width, height int) ([]byte, error) {
	packedMasks := resident.binarizer.hostMasks[:((width*height+7)/8)*4]
	if resident.masksOnHost {
		return packedMasks, nil
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create resident GPU mask downloader: %w", err)
	}
	defer recorder.Close()
	phaseprobe.Count("download.packed_masks", len(packedMasks))
	if err := recorder.Download(resident.binarizer.packedMasks, 0, packedMasks); err != nil {
		return nil, fmt.Errorf("jabcode: record resident GPU binarizer mask download: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: download resident GPU binarizer masks: %w", err)
	}
	resident.masksOnHost = true
	return packedMasks, nil
}

func (resident *gpuResidentBinarizer) recordPreparedBinarizationIndirectLocked(
	recorder *vulki.Recorder,
	bindings gpuResidentPreparedBindings,
	scanChannels uint32,
	indirect *vulki.Buffer,
	offsets gpuBinarizerIndirectOffsets,
	clearPacked bool,
) (uint32, error) {
	if err := recorder.DispatchIndirect(
		resident.blocksKernel,
		bindings.blocks,
		indirect,
		offsets.blocks,
	); err != nil {
		return 0, fmt.Errorf("jabcode: dispatch indirect resident GPU block thresholds: %w", err)
	}
	if err := recorder.Barrier(resident.binarizer.thresholds); err != nil {
		return 0, fmt.Errorf("jabcode: synchronize indirect resident GPU block thresholds: %w", err)
	}
	if err := resident.binarizer.recordComputeWithClassifierIndirect(
		recorder, bindings.classifier, indirect, offsets, clearPacked,
	); err != nil {
		return 0, err
	}
	if scanChannels == 0 {
		return 0, nil
	}
	return resident.binarizer.recordFinderScanIndirect(
		recorder, scanChannels, indirect, offsets,
	)
}

// SetRowStride records the consumer's finder walk spacing for the passes that
// follow. A detector sets it once, before its first binarize.
func (resident *gpuResidentBinarizer) SetRowStride(stride int) {
	if resident == nil {
		return
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	resident.rowStride = stride
}

func (resident *gpuResidentBinarizer) DownloadBalanced(
	width, height int,
) (*core.Bitmap, error) {
	if resident == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	return resident.DownloadPrepared(resident.balanced, width, height)
}

func (resident *gpuResidentBinarizer) DownloadPrepared(
	input *vulki.Buffer,
	width, height int,
) (*core.Bitmap, error) {
	if resident == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || input == nil || resident.binarizer == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	if width <= 0 || height <= 0 || width > resident.binarizer.maxWidth || height > resident.binarizer.maxHeight {
		return nil, fmt.Errorf(
			"jabcode: resident GPU image %dx%d exceeds configured maximum %dx%d",
			width, height, resident.binarizer.maxWidth, resident.binarizer.maxHeight,
		)
	}
	bm := core.NewBitmap(width, height, 4)
	if input.Size() < uint64(len(bm.Pix)) {
		return nil, fmt.Errorf("jabcode: resident GPU prepared input buffer is too small")
	}
	phaseprobe.Count("download.prepared_image", len(bm.Pix))
	if err := input.Download(bm.Pix); err != nil {
		return nil, fmt.Errorf("jabcode: download resident GPU prepared image: %w", err)
	}
	return bm, nil
}

func (resident *gpuResidentBinarizer) Close() error {
	if resident == nil {
		return nil
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed {
		return nil
	}
	resident.closed = true
	return resident.closeResources()
}

func (resident *gpuResidentBinarizer) closeResources() error {
	var closeErrors []error
	// Lanes first. Their binding sets reference this workspace's buffers and the
	// binarizer's image parameters, and both are closed below, so anything left
	// holding them here reads as a live reference on a buffer being freed.
	for slot, lane := range resident.finderLanes {
		lane.close()
		resident.finderLanes[slot] = nil
	}
	resident.finderScanStage.close()
	resident.finderScanStage = nil
	for input, bindings := range resident.preparedBindings {
		closeErrors = append(closeErrors, bindings.classifier.Close(), bindings.blocks.Close())
		delete(resident.preparedBindings, input)
	}
	for input, bindings := range resident.inputBindings {
		closeErrors = append(closeErrors, bindings.balance.Close(), bindings.histogram.Close())
		delete(resident.inputBindings, input)
	}
	for _, bindings := range []*vulki.BindingSet{
		resident.boundsBindings, resident.sampleBindings,
		resident.offsetBindings, resident.offsetSelectBindings,
		resident.alignBindings, resident.alignPrepareBindings,
		resident.alignConfirmBindings,
		resident.alignRectsBindings, resident.alignSampleBindings,
		resident.ldpcBindings, resident.ldpcSoftBindings,
		resident.ldpcSoftGraphBindings, resident.ldpcSoftPrepareBindings,
		resident.ldpcMatrixBindings, resident.ldpcTailMatrixBindings,
		resident.payloadMapBindings, resident.payloadPermuteBindings,
		resident.payloadBitsBindings, resident.payloadReliabilityBindings,
		resident.admissionFixedBindings,
		resident.metadataParamsBindings,
		resident.metadataControl.rowsBindings, resident.metadataControl.correctionBindings,
		resident.metadataPart1Bindings,
		resident.metadataPaletteBindings, resident.metadataPart2Bindings,
		resident.metadataFinishBindings, resident.metadataHistoricalBindings,
		resident.metadataLDPCBindings,
		resident.metadataPayloadBindings,
		resident.primaryResultBindings,
		resident.secondaryBSIPrepareBindings,
		resident.secondaryBSICrossBindings,
		resident.secondaryBSIMetadataBindings,
		resident.secondaryBSIFarBindings,
		resident.secondaryBSIFinishBindings,
		resident.secondaryBSIPayloadBindings,
		resident.secondaryBSIFinalizeBindings,
		resident.historicalCompactBindings,
		resident.binarizerPrimaryBindings,
		resident.moduleCountResidentBindings,
		resident.finderGeometryBindings,
	} {
		if bindings != nil {
			closeErrors = append(closeErrors, bindings.Close())
		}
	}
	closeErrors = append(closeErrors, resident.consensus.close())
	resident.boundsBindings = nil
	resident.sampleBindings = nil
	resident.offsetBindings = nil
	resident.offsetSelectBindings = nil
	resident.alignBindings = nil
	resident.alignPrepareBindings = nil
	resident.alignConfirmBindings = nil
	resident.alignRectsBindings = nil
	resident.alignSampleBindings = nil
	resident.ldpcBindings = nil
	resident.ldpcSoftBindings = nil
	resident.ldpcSoftGraphBindings = nil
	resident.ldpcSoftPrepareBindings = nil
	resident.ldpcMatrixBindings = nil
	resident.ldpcTailMatrixBindings = nil
	resident.payloadMapBindings = nil
	resident.payloadPermuteBindings = nil
	resident.payloadBitsBindings = nil
	resident.payloadReliabilityBindings = nil
	resident.admissionFixedBindings = nil
	resident.metadataParamsBindings = nil
	resident.metadataControl.rowsBindings = nil
	resident.metadataControl.correctionBindings = nil
	resident.metadataPart1Bindings = nil
	resident.metadataPaletteBindings = nil
	resident.metadataPart2Bindings = nil
	resident.metadataFinishBindings = nil
	resident.metadataHistoricalBindings = nil
	resident.metadataLDPCBindings = nil
	resident.metadataPayloadBindings = nil
	resident.primaryResultBindings = nil
	resident.secondaryBSIPrepareBindings = nil
	resident.secondaryBSICrossBindings = nil
	resident.secondaryBSIMetadataBindings = nil
	resident.secondaryBSIFarBindings = nil
	resident.secondaryBSIFinishBindings = nil
	resident.secondaryBSIPayloadBindings = nil
	resident.secondaryBSIFinalizeBindings = nil
	resident.historicalCompactBindings = nil
	resident.binarizerPrimaryBindings = nil
	resident.moduleCountResidentBindings = nil
	resident.finderGeometryBindings = nil
	resident.assemblyKernel = nil
	resident.poolKernel = nil
	resident.cornerKernel = nil
	resident.seekKernel = nil
	resident.finderDecisionKernel = nil
	resident.moduleCountResidentKernel = nil
	resident.finderGeometryKernel = nil
	resident.binarizerPrimaryKernel = nil
	// The kernels belong to the shared per-device set; this instance only
	// drops its references.
	resident.metadataPart1Kernel = nil
	resident.metadataParamsKernel = nil
	resident.metadataControl.rowsKernel = nil
	resident.metadataControl.correctionKernel = nil
	resident.metadataPaletteKernel = nil
	resident.metadataPart2Kernel = nil
	resident.metadataFinishKernel = nil
	resident.metadataHistoricalKernel = nil
	resident.metadataPayloadKernel = nil
	resident.primaryResultKernel = nil
	resident.secondaryBSIPrepareKernel = nil
	resident.secondaryBSICrossKernel = nil
	resident.secondaryBSIMetadataKernel = nil
	resident.secondaryBSIFarKernel = nil
	resident.secondaryBSIFinishKernel = nil
	resident.secondaryBSIPayloadKernel = nil
	resident.secondaryBSIFinalizeKernel = nil
	resident.historicalCompactKernel = nil
	resident.alignKernel = nil
	resident.alignPrepareKernel = nil
	resident.alignConfirmKernel = nil
	resident.alignRectsKernel = nil
	resident.alignSampleKernel = nil
	resident.ldpcKernel = nil
	resident.ldpcSoftKernel = nil
	resident.ldpcSoftGraphKernel = nil
	resident.ldpcSoftPrepareKernel = nil
	resident.ldpcMatrixKernel = nil
	resident.ldpcTailMatrixKernel = nil
	resident.payloadMapKernel = nil
	resident.payloadPermuteKernel = nil
	resident.payloadBitsKernel = nil
	resident.payloadReliabilityKernel = nil
	resident.admissionFixedKernel = nil
	resident.sampleKernel = nil
	resident.blocksKernel = nil
	resident.balanceKernel = nil
	resident.boundsKernel = nil
	resident.histogramKernel = nil
	// The binarizer goes first: its chain binding set references the balanced
	// image, and a buffer cannot be released while a binding still holds it.
	if resident.binarizer != nil {
		closeErrors = append(closeErrors, resident.binarizer.Close())
		resident.binarizer = nil
	}
	for _, buffer := range []*vulki.Buffer{
		resident.balanced, resident.bounds, resident.histogram,
		resident.sampleResult, resident.sampleParams,
		resident.moduleCountResult,
		resident.alignCells, resident.alignParams, resident.alignTiles,
		resident.alignRects, resident.alignIndirect,
		resident.ldpcRows, resident.ldpcBits, resident.ldpcReliability,
		resident.ldpcSoftGraph, resident.ldpcMessages, resident.ldpcSoftIndirect,
		resident.ldpcParams, resident.ldpcNet,
		resident.ldpcMatrixScratch, resident.ldpcMatrixCache,
		resident.payloadParams, resident.payloadMap, resident.payloadPermutation,
		resident.payloadPermutationCache,
		resident.primaryResult, resident.primaryResultControl,
		resident.secondaryIndirect, resident.historicalCompact,
		resident.primaryLevelSuccess, resident.primaryBinarizerIndirect,
		resident.metadataParams, resident.metadataStatic,
		resident.metadataRecord, resident.metadataRows,
		resident.offsetScores, resident.offsetParams,
		resident.foldParams, resident.foldCandidates, resident.foldPatterns,
		resident.foldRecord, resident.foldSelection, resident.foldWeak,
		resident.assemblyParams, resident.assemblyRecord,
		resident.familyPoolParams, resident.groupParams, resident.contextualParams,
		resident.familyPool, resident.familyPoolRecord,
		resident.contextualGroups, resident.contextualGroupsRecord,
		resident.contextualPool, resident.contextualPoolRecord,
		resident.cornerParams, resident.cornerRecord,
		resident.finderDecision, resident.finderDecisionIndirect,
		resident.finderRowIndirect, resident.finderDirectionalCursor,
		resident.finderFoldCursor, resident.finderFamilySelect,
		resident.finderGeometryIndirect,
	} {
		if buffer != nil {
			closeErrors = append(closeErrors, buffer.Close())
		}
	}
	resident.balanced = nil
	resident.bounds = nil
	resident.histogram = nil
	resident.sampleResult = nil
	resident.sampleParams = nil
	resident.moduleCountResult = nil
	resident.offsetScores = nil
	resident.offsetParams = nil
	resident.alignCells = nil
	resident.alignParams = nil
	resident.alignTiles = nil
	resident.alignRects = nil
	resident.alignIndirect = nil
	// The alignment tables are the kernel set's, borrowed here; the set closes
	// them, exactly as it does the pivot catalog.
	resident.alignTable = nil
	resident.ldpcRows = nil
	resident.ldpcBits = nil
	resident.ldpcReliability = nil
	resident.ldpcSoftGraph = nil
	resident.ldpcMessages = nil
	resident.ldpcSoftIndirect = nil
	resident.ldpcParams = nil
	resident.ldpcNet = nil
	resident.ldpcMatrixScratch = nil
	resident.ldpcMatrixCache = nil
	// The catalog is the kernel set's, borrowed here; the set closes it.
	resident.ldpcCatalog = nil
	resident.payloadParams = nil
	resident.payloadMap = nil
	resident.payloadPermutation = nil
	resident.payloadPermutationCache = nil
	resident.primaryResult = nil
	resident.primaryResultControl = nil
	resident.secondaryIndirect = nil
	resident.historicalCompact = nil
	resident.primaryLevelSuccess = nil
	resident.primaryBinarizerIndirect = nil
	resident.primaryPyramidSuccess = nil
	resident.metadataParams = nil
	resident.metadataStatic = nil
	resident.metadataRecord = nil
	resident.metadataRows = nil
	resident.foldParams = nil
	resident.foldCandidates = nil
	resident.foldPatterns = nil
	resident.foldRecord = nil
	resident.foldSelection = nil
	resident.foldWeak = nil
	resident.assemblyParams = nil
	resident.assemblyRecord = nil
	resident.familyPoolParams = nil
	resident.groupParams = nil
	resident.contextualParams = nil
	resident.familyPool = nil
	resident.familyPoolRecord = nil
	resident.contextualGroups = nil
	resident.contextualGroupsRecord = nil
	resident.contextualPool = nil
	resident.contextualPoolRecord = nil
	resident.cornerParams = nil
	resident.cornerRecord = nil
	resident.finderDecision = nil
	resident.finderDecisionIndirect = nil
	resident.finderRowIndirect = nil
	resident.finderDirectionalCursor = nil
	resident.finderFoldCursor = nil
	resident.finderFamilySelect = nil
	resident.finderGeometryIndirect = nil
	resident.permutationCacheDirty = false
	resident.ldpcMatrixCacheDirty = false
	if resident.ownsKernels {
		closeErrors = append(closeErrors, resident.kernels.Close())
	}
	resident.kernels = nil
	resident.device = nil
	return errors.Join(closeErrors...)
}
