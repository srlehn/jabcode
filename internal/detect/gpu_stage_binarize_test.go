//go:build !js

package detect

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
)

// The single-stage drivers in the gpu_stage_*_test.go files run one resident
// kernel at a time and download what it wrote, so a parity test can hold each
// stage to its host counterpart. The batch records the same kernels into one
// submission and downloads only its result.

// finderChainOutcome is one raw hit's device cross-check chain outcome: the
// per-hit stat flags and, for a surviving hit, the refined finder pattern.
type finderChainOutcome struct {
	flags      uint32
	typ        int
	direction  int
	centerX    float64
	centerY    float64
	moduleSize float64
}

func parseFinderChainOutcome(slot []byte) finderChainOutcome {
	single := func(at int) float64 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(slot[at:])))
	}
	return finderChainOutcome{
		flags:      binary.LittleEndian.Uint32(slot),
		typ:        int(binary.LittleEndian.Uint32(slot[4:])),
		direction:  int(int32(binary.LittleEndian.Uint32(slot[8:]))),
		centerX:    single(12),
		centerY:    single(16),
		moduleSize: single(20),
	}
}

// pattern is the finder pattern a surviving or seeded hit saves.
func (outcome finderChainOutcome) pattern() FinderPattern {
	return FinderPattern{
		Typ:        outcome.typ,
		ModuleSize: outcome.moduleSize,
		Center:     core.PointF{X: outcome.centerX, Y: outcome.centerY},
		FoundCount: 1,
		direction:  outcome.direction,
	}
}

// finderPassRowHits is one binarized pass's row scan: every raw hit per
// channel, or, where the chain ran, the candidates it compacted with their
// outcomes and the counters it folded every hit into.
type finderPassRowHits struct {
	channels        [3][]finderRowHit
	outcomes        []finderChainOutcome
	summaries       [3]*finderDirSummary
	outcomeChannels uint32
}

func (hits *finderPassRowHits) chained(channel int) bool {
	return hits.outcomeChannels&(1<<channel) != 0
}

// Binarize balances and binarizes one image at fixed or block thresholds, and
// scans the requested channels' rows through the device chain.
func (resident *gpuResidentBinarizer) Binarize(
	input *vulki.Buffer,
	width, height int,
	blkThs []float32,
	printLevels bool,
	scanChannels uint32,
) ([3]*core.Bitmap, *finderPassRowHits, func() error, error) {
	return resident.binarizeStage(input, width, height, blkThs, printLevels, scanChannels, true)
}

// BinarizePrepared binarizes an image already balanced, such as the resident
// balanced one or a descreened copy.
func (resident *gpuResidentBinarizer) BinarizePrepared(
	prepared *vulki.Buffer,
	width, height int,
	blkThs []float32,
	printLevels bool,
) ([3]*core.Bitmap, func() error, error) {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return [3]*core.Bitmap{}, nil, err
	}
	defer recorder.Close()
	params, blocksX, blocksY := gpuResidentBinarizerParams(width, height, blkThs, printLevels, 1)
	if err := recordGPUUpdate(
		recorder, "upload.binarizer_params", resident.binarizer.params, 0, params[:],
	); err != nil {
		return [3]*core.Bitmap{}, nil, err
	}
	if err := resident.recordPreparedMasks(
		recorder, prepared, width, height, blkThs == nil, blocksX, blocksY,
	); err != nil {
		return [3]*core.Bitmap{}, nil, err
	}
	if err := submitAndWait(recorder); err != nil {
		return [3]*core.Bitmap{}, nil, err
	}
	channels, materialize := resident.lazyChannelsLocked(width, height)
	return channels, materialize, nil
}

// binarizeStage is Binarize with the chain optional: without it every raw hit
// comes back instead of the candidates the chain kept.
func (resident *gpuResidentBinarizer) binarizeStage(
	input *vulki.Buffer,
	width, height int,
	blkThs []float32,
	printLevels bool,
	scanChannels uint32,
	chained bool,
) ([3]*core.Bitmap, *finderPassRowHits, func() error, error) {
	var empty [3]*core.Bitmap
	resident.mu.Lock()
	defer resident.mu.Unlock()
	bindings, err := resident.bindingsFor(input)
	if err != nil {
		return empty, nil, nil, err
	}
	rowStride := max(resident.rowStride, 1)
	params, blocksX, blocksY := gpuResidentBinarizerParams(width, height, blkThs, printLevels, rowStride)
	binary.LittleEndian.PutUint32(params[gpuBinarizerScanChannelsOffset:], scanChannels)
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return empty, nil, nil, err
	}
	defer recorder.Close()
	if err := recorder.Fill(resident.histogram, 0, gpuRGBHistogramBytes, 0); err != nil {
		return empty, nil, nil, err
	}
	if err := recordGPUUpdate(
		recorder, "upload.binarizer_params", resident.binarizer.params, 0, params[:],
	); err != nil {
		return empty, nil, nil, err
	}
	canvas := gpuCanvasWorkgroups(width, height)
	for _, stage := range []struct {
		kernel   *vulki.Kernel
		bindings *vulki.BindingSet
		groups   vulki.Workgroups
		output   *vulki.Buffer
	}{
		{resident.histogramKernel, bindings.histogram, canvas, resident.histogram},
		{resident.boundsKernel, resident.boundsBindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}, resident.bounds},
		{resident.balanceKernel, bindings.balance, canvas, resident.balanced},
	} {
		if err := recorder.Dispatch(stage.kernel, stage.bindings, stage.groups); err != nil {
			return empty, nil, nil, err
		}
		if err := recorder.Barrier(stage.output); err != nil {
			return empty, nil, nil, err
		}
	}
	if err := resident.recordPreparedMasks(
		recorder, resident.balanced, width, height, blkThs == nil, blocksX, blocksY,
	); err != nil {
		return empty, nil, nil, err
	}
	var chainChannels uint32
	if scanChannels != 0 {
		if chained {
			if chainChannels = resident.binarizer.chainChannels(scanChannels); chainChannels != scanChannels {
				return empty, nil, nil, fmt.Errorf("the row chain covers channels %#x of %#x", chainChannels, scanChannels)
			}
		}
		if err := resident.binarizer.recordRowScanStage(
			recorder, width, height, scanChannels, chainChannels, printLevels, rowStride,
		); err != nil {
			return empty, nil, nil, err
		}
	}
	if err := submitAndWait(recorder); err != nil {
		return empty, nil, nil, err
	}
	channels, materialize := resident.lazyChannelsLocked(width, height)
	if scanChannels == 0 {
		return channels, nil, materialize, nil
	}
	hits, err := resident.binarizer.readRowScanStage(chainChannels)
	return channels, hits, materialize, err
}

// recordPreparedMasks binarizes and packs a balanced image with the batch's own
// threshold, classifier, filter and packer kernels.
func (resident *gpuResidentBinarizer) recordPreparedMasks(
	recorder *vulki.Recorder,
	prepared *vulki.Buffer,
	width, height int,
	blockThresholds bool,
	blocksX, blocksY int,
) error {
	bindings, err := resident.preparedBindingsFor(prepared)
	if err != nil {
		return err
	}
	if blockThresholds {
		if err := recorder.Dispatch(
			resident.blocksKernel, bindings.blocks,
			vulki.Workgroups{X: uint32(blocksX), Y: uint32(blocksY), Z: 1},
		); err != nil {
			return err
		}
		if err := recorder.Barrier(resident.binarizer.thresholds); err != nil {
			return err
		}
	}
	return resident.binarizer.recordComputeWithClassifier(recorder, bindings.classifier, width, height)
}

func gpuResidentBinarizerParams(
	width, height int,
	blkThs []float32,
	printLevels bool,
	rowStride int,
) (params [gpuBinarizerParamsSize]byte, blocksX, blocksY int) {
	put := func(at int, value uint32) { binary.LittleEndian.PutUint32(params[at:], value) }
	put(0, uint32(width))
	put(4, uint32(height))
	flags := uint32(0)
	blockSize := 1
	blocksX, blocksY = 1, 1
	if blkThs == nil {
		blockSize = capInt(min(width, height)/binThresholdDivisor, binMinBlock, binMaxBlock)
		blocksX = (width + blockSize - 1) / blockSize
		blocksY = (height + blockSize - 1) / blockSize
	} else {
		flags |= 1
		for channel := range 3 {
			put(gpuBinarizerFixedThresholdOffset+channel*4, math.Float32bits(blkThs[channel]))
		}
	}
	if printLevels {
		flags |= 2
	}
	put(8, uint32(blockSize))
	put(12, uint32(blocksX))
	put(16, uint32(blocksY))
	put(20, flags)
	put(36, uint32(max(rowStride, 1)))
	return params, blocksX, blocksY
}

// recordRowScanStage scans the packed masks' rows and, for chainChannels, runs
// the per-hit chain over the records in the same submission.
func (b *gpuBinarizer) recordRowScanStage(
	recorder *vulki.Recorder,
	width, height int,
	channelMask, chainChannels uint32,
	printLevels bool,
	rowStride int,
) error {
	var params [gpuFinderScanParamsSize]byte
	for at, value := range []int{width, height, int(channelMask), b.scanCapacity} {
		binary.LittleEndian.PutUint32(params[at*4:], uint32(value))
	}
	if err := recordGPUUpdate(recorder, "upload.row_scan_params", b.scanParams, 0, params[:]); err != nil {
		return err
	}
	chainParams := gpuFinderChainParams(width, height, b.scanCapacity, printLevels)
	flags := binary.LittleEndian.Uint32(chainParams[12:]) |
		gpuFinderChainFlagColorSource | uint32(max(rowStride, 1))<<gpuChainFlagStrideShift
	binary.LittleEndian.PutUint32(chainParams[12:], flags)
	binary.LittleEndian.PutUint32(chainParams[28:], gpuRowCompactCapacity)
	if err := recordGPUUpdate(recorder, "upload.row_chain_params", b.chainParams, 0, chainParams[:]); err != nil {
		return err
	}
	if err := recorder.Fill(b.rowSummary, 0, gpuRowSummaryBytes, 0); err != nil {
		return err
	}
	if err := recorder.Fill(b.scanRecords, 0, gpuFinderScanHeaderBytes, 0); err != nil {
		return err
	}
	if err := recorder.Barrier(b.rowSummary, b.scanRecords, b.packedMasks); err != nil {
		return err
	}
	if err := recorder.Dispatch(b.scan.kernel, b.scan.bindings, vulki.Workgroups{
		X: uint32((height + gpuFinderScanWorkgroupSize - 1) / gpuFinderScanWorkgroupSize), Y: 1, Z: 1,
	}); err != nil {
		return err
	}
	if err := recorder.Barrier(b.scanRecords); err != nil {
		return err
	}
	chainGroups := vulki.Workgroups{
		X: uint32((b.scanCapacity + gpuFinderChainWorkgroupSize - 1) / gpuFinderChainWorkgroupSize), Y: 1, Z: 1,
	}
	for channel, stage := range map[int]gpuBinarizerStage{
		currentFamilySeekChannel: b.chain, bsiFamilySeekChannel: b.chainBSI,
	} {
		if chainChannels&(1<<channel) == 0 {
			continue
		}
		if err := recorder.Dispatch(stage.kernel, stage.bindings, chainGroups); err != nil {
			return err
		}
	}
	return recorder.Barrier(b.chainOutcomes, b.rowSummary, b.rowCompacted, b.seedHistogram)
}

// readRowScanStage downloads what the scan left: the raw records where no chain
// ran, and the compacted candidates with their counters where one did.
func (b *gpuBinarizer) readRowScanStage(chainChannels uint32) (*finderPassRowHits, error) {
	hits := &finderPassRowHits{outcomeChannels: chainChannels}
	if chainChannels == 0 {
		header := make([]byte, gpuFinderScanHeaderBytes)
		if err := b.scanRecords.Download(header); err != nil {
			return nil, err
		}
		count := int(binary.LittleEndian.Uint32(header))
		if count > b.scanCapacity {
			return nil, fmt.Errorf("the row scan produced %d hits for %d records", count, b.scanCapacity)
		}
		records := make([]byte, gpuFinderScanHeaderBytes+count*gpuFinderScanRecordWords*4)
		if err := b.scanRecords.Download(records); err != nil {
			return nil, err
		}
		for index := range count {
			record := records[gpuFinderScanHeaderBytes+index*gpuFinderScanRecordWords*4:]
			channel := int(binary.LittleEndian.Uint32(record))
			hits.channels[channel] = append(hits.channels[channel], rowHitAt(record[4:], index))
		}
	} else {
		summary := make([]byte, gpuRowSummaryBytes)
		if err := b.rowSummary.Download(summary); err != nil {
			return nil, err
		}
		compact := make([]byte, gpuRowCompactBytes)
		if err := b.rowCompacted.Download(compact); err != nil {
			return nil, err
		}
		for channel := range gpuRowSummaryChannels {
			if chainChannels&(1<<channel) == 0 {
				continue
			}
			word := func(index int) int {
				return int(binary.LittleEndian.Uint32(summary[(channel*gpuRowSummaryWords+index)*4:]))
			}
			if word(gpuRowSummaryOverflow) != 0 {
				return nil, fmt.Errorf("channel %d overflowed its compacted region", channel)
			}
			hits.summaries[channel] = &finderDirSummary{
				rawHits:       word(gpuRowSummaryRawHits),
				branchBlue:    word(gpuRowSummaryBranchBlue),
				branchRed:     word(gpuRowSummaryBranchRed),
				redColor:      word(gpuRowSummaryRedColor),
				redClassified: word(gpuRowSummaryRedClassified),
			}
			for index := range word(gpuRowSummaryCompacted) {
				record := compact[(channel*gpuRowCompactCapacity+index)*gpuRowCompactWords*4:]
				hits.channels[channel] = append(hits.channels[channel],
					rowHitAt(record[gpuFinderChainOutcomeWords*4:], len(hits.outcomes)))
				hits.outcomes = append(hits.outcomes, parseFinderChainOutcome(record))
			}
		}
	}
	// Device lanes append unordered, so the walk's order is restored here.
	for _, channel := range hits.channels {
		slices.SortFunc(channel, func(a, b finderRowHit) int {
			return cmp.Or(cmp.Compare(a.y, b.y), cmp.Compare(a.seq, b.seq))
		})
	}
	return hits, nil
}

// rowHitAt decodes the hit words a raw record and a compacted candidate share.
func rowHitAt(words []byte, rec int) finderRowHit {
	word := func(index int) int { return int(binary.LittleEndian.Uint32(words[index*4:])) }
	return finderRowHit{
		y: word(0), seq: word(1), endPos: word(2),
		s2: word(3), s3: word(4), s4: word(5), inside: word(6), rec: rec,
	}
}
