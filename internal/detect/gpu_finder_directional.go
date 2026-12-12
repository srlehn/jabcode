//go:build !js

package detect

import (
	"errors"
	"fmt"

	"github.com/srlehn/vulki"
)

// The device form of sweepDirection's seek and packed-mask chain stages. The
// fused window kernel produces every along-line candidate; once the shared
// chain kernels are ready, a second dispatch performs the branch walks,
// classification and final cross-check over the other mask channels. Source
// RGB signal validation remains on the host.
//
// The kernel is dispatched with FLAG_SKIP_CROSS_CHECK, so no off-line walk runs
// and every window that passes along the line is reported. The walks exist and
// work, but they confirm on the seek channel while the host chain confirms on
// the other two, and measurement on real captures shows them rejecting
// candidates the host chain keeps. Filtering on the device is where this is
// going; it is not what ships first.

// finderRunsGeometry is the sweep a directional kernel is asked to walk: the
// step along a line, the perpendicular basis the lines are indexed on, and how
// many lines and samples that gives. It mirrors the Params block the shader
// reads, so one struct describes the sweep on both sides.
type finderRunsGeometry struct {
	dx, dy     float32
	nx, ny     float32
	qLo, qStep float32
	lineCount  int
	lineLength int
}

// gpuFinderDirectionalFloor is the smallest number of records one direction
// may produce.
const gpuFinderDirectionalFloor = 1 << 18

// gpuFinderDirectionalCapacity is how many records one direction of a canvas
// may produce. finder_region_capacity.wgsl computes the same value.
func gpuFinderDirectionalCapacity(width, height int) int {
	return max(gpuFinderDirectionalFloor, width*height/gpuFinderScanPixelsPerRecord)
}

// gpuFinderScanRegions is how many families one combined scan records for, each
// with the full capacity and its own counters. A shared stream would give both
// families one overflow, so a noisy one could truncate its sibling's list or
// leave it looking covered on records never written.
const gpuFinderScanRegions = 2

// gpuFinderScanCounterWords is one region's block: total, strict, square and
// windows.
const gpuFinderScanCounterWords = 4

// The scan, directional and fold controls share one region-capacity expression
// so the stride the scan writes with and the bound its readers check cannot
// drift apart.
func gpuFinderScanControlSource() string {
	return finderRegionCapacityWGSL + finderScanControlWGSL
}

func gpuFinderDirectionalControlSource() string {
	return finderRegionCapacityWGSL + finderDirectionalControlWGSL
}

func gpuFinderFoldControlSource() string {
	return finderRegionCapacityWGSL + finderFoldControlWGSL
}

// gpuFinderDirectionalCompactCapacity bounds the candidates one direction may
// hand back after the device has compacted them, and is set to everything the
// host could consume: a scan retains at most maxFinderPatterns survivors and
// maxContextualFinderSeeds weak candidates, so a longer list could not be acted
// on in full however large this buffer were.
//
// Sizing it by what the host publishes instead was measured wrong. Survivors
// are indeed few, but contextual seeds are not - a full-resolution level of a
// 12 MP display capture compacts over eleven thousand candidates in a single
// direction - and an overflow does not degrade that direction gracefully. It
// abandons the device for the whole level, which then walks every direction on
// the host and pulls the entire balanced frame back to answer the finder colour
// signal. The overflow was costing a 30 MB download and tens of thousands of
// host cross-checks, not a few candidates.
const gpuFinderDirectionalCompactCapacity = maxFinderPatterns + maxContextualFinderSeeds

// gpuFinderDirectionalPrefixCapacity is how much of that list rides back in the
// sweep's own submission, before the compacted count is known on the host. A
// direction that produced more comes back for the remainder in a second,
// exactly sized transfer.
//
// The distribution is what sets this, and it is severely skewed: on a rotated
// 12 MP display capture the median direction compacts five records and three
// quarters compact under twenty-five, while the few crowded ones run to eleven
// thousand. A prefix wide enough to swallow those made every sparse direction
// pay for them, which is nearly the whole cost: the same capture's directions
// hold 31,359 records in total, against the megabytes a 4096-record prefix
// moved. Sized here the prefix covers the sparse majority outright, and the
// bytes that remain are the records themselves rather than the padding around
// them. Lowering it further trades a shrinking prefix against the same
// irreducible tail.
const gpuFinderDirectionalPrefixCapacity = 256

// gpuFinderDirectionalBatchMax preserves the conditional column sweep beside
// the five off-axis retries. The row decision controls whether its fold runs;
// retaining all six lets that decision stay on the device.
const gpuFinderDirectionalBatchMax = 6

// gpuFinderDirectionalBatchRetainedBytes is what a batched retry keeps on the
// device once it has run: one summary and one compacted region per direction.
const gpuFinderDirectionalBatchRetainedBytes = gpuFinderDirectionalBatchMax *
	(gpuFinderDirectionalSummaryBytes + gpuFinderDirectionalOutcomeBytes)

// The summary block: the compacted count, the raw hit count, four branch
// counters, the raw record count the dispatch-argument kernel publishes, and
// the module-size histogram.
const (
	gpuFinderDirectionalSummaryCompacted = 0
	gpuFinderDirectionalSummaryRequired  = 6
	gpuFinderDirectionalSummaryHeader    = 7
	// The module-size histogram is not here: it accumulates in the shared seed
	// histogram across every direction of a locate, because its one consumer
	// reads it once and a per-direction copy of a thousand buckets was most of
	// what a summary cost.
	gpuFinderDirectionalSummaryWords = gpuFinderDirectionalSummaryHeader
	gpuFinderDirectionalSummaryBytes = gpuFinderDirectionalSummaryWords * 4
)

// gpuFinderDirectionalRecordBytes is one region per family in one allocation:
// the allocation keeps binding and lifetime single, the regions keep overflow
// independent.
func gpuFinderDirectionalRecordBytes(capacity int) int {
	return gpuFinderScanRegions * capacity * finderWindowRecordWords * 4
}

// gpuFinderDirectionalRetainedBytes is what the directional buffers keep on the
// device for a region capacity.
func gpuFinderDirectionalRetainedBytes(capacity int) int {
	return gpuFinderDirectionalRecordBytes(capacity) +
		gpuFinderDirectionalCounterBytes + finderScanParamsBytes +
		gpuFinderDirectionalOutcomeBytes + gpuFinderDirectionalChainParamsBytes +
		gpuFinderDirectionalSummaryBytes + gpuFinderDirectionalArgsBytes
}

const (
	gpuFinderDirectionalCounterBytes = gpuFinderScanRegions * gpuFinderScanCounterWords * 4
	gpuFinderDirectionalOutcomeBytes = gpuFinderDirectionalCompactCapacity * gpuFinderChainOutcomeWords * 4
	gpuFinderDirectionalPrefixBytes  = gpuFinderDirectionalPrefixCapacity * gpuFinderChainOutcomeWords * 4
	// Three workgroup counts for the indirect dispatch plus the invocation
	// bound the chain kernel reads back out of them.
	gpuFinderDirectionalArgsBytes = 4 * 4
	// The common block, six sweep-basis scalars, four directions of three
	// scalars each, and the record base this family's chain reads from.
	gpuFinderDirectionalChainParamsBytes = gpuFinderChainParamsSize + 6*4 + 4*3*4 + 4
)

func (b *gpuBinarizer) ensureDirectionalBuffers(kernel *vulki.Kernel) error {
	if b.dirBindings != nil {
		return nil
	}
	// Sized for the largest canvas this binarizer serves: a smaller canvas's
	// regions are smaller and fit inside it.
	recordBytes := gpuFinderDirectionalRecordBytes(gpuFinderDirectionalCapacity(b.maxWidth, b.maxHeight))
	records, err := b.device.NewBuffer(uint64(recordBytes))
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU directional scan records: %w", err)
	}
	counters, err := b.device.NewBuffer(gpuFinderDirectionalCounterBytes)
	if err != nil {
		_ = records.Close()
		return fmt.Errorf("jabcode: allocate GPU directional scan counters: %w", err)
	}
	params, err := b.device.NewBuffer(finderScanParamsBytes)
	if err != nil {
		_ = records.Close()
		_ = counters.Close()
		return fmt.Errorf("jabcode: allocate GPU directional scan parameters: %w", err)
	}
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, b.packedMasks),
		vulki.BindBuffer(1, records),
		vulki.BindBuffer(2, params),
		vulki.BindBuffer(3, counters),
	)
	if err != nil {
		_ = records.Close()
		_ = counters.Close()
		_ = params.Close()
		return fmt.Errorf("jabcode: bind GPU directional scan: %w", err)
	}
	b.dirRecords, b.dirCounters, b.dirParams, b.dirBindings = records, counters, params, bindings
	if b.onRetainedAllocation != nil {
		b.onRetainedAllocation(uint64(recordBytes +
			gpuFinderDirectionalCounterBytes + finderScanParamsBytes))
	}
	return nil
}

// ensureDirectionalBatchBuffers allocates the per-direction preservation slots
// with the first batch.
func (b *gpuBinarizer) ensureDirectionalBatchBuffers() error {
	if b.dirBatchOutcomes != nil {
		return nil
	}
	summary, err := b.device.NewBuffer(gpuFinderDirectionalBatchMax * gpuFinderDirectionalSummaryBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU directional batch summaries: %w", err)
	}
	outcomes, err := b.device.NewBuffer(gpuFinderDirectionalBatchMax * gpuFinderDirectionalOutcomeBytes)
	if err != nil {
		_ = summary.Close()
		return fmt.Errorf("jabcode: allocate GPU directional batch outcomes: %w", err)
	}
	b.dirBatchSummary, b.dirBatchOutcomes = summary, outcomes
	// A binarizer built outside the route pool has no hook to report to, which
	// is every one of the other three allocation sites' assumption too.
	if b.onRetainedAllocation != nil {
		b.onRetainedAllocation(gpuFinderDirectionalBatchRetainedBytes)
	}
	return nil
}

// ensureDirectionalChainBuffers allocates the lead lane's chain state with the
// first batch. Each lane binds its own chain over its own state.
func (b *gpuBinarizer) ensureDirectionalChainBuffers() error {
	if b.dirChainOutcomes != nil {
		return nil
	}
	outcomes, err := b.device.NewBuffer(gpuFinderDirectionalOutcomeBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU directional chain outcomes: %w", err)
	}
	params, err := b.device.NewBuffer(gpuFinderDirectionalChainParamsBytes)
	if err != nil {
		_ = outcomes.Close()
		return fmt.Errorf("jabcode: allocate GPU directional chain parameters: %w", err)
	}
	summary, err := b.device.NewBuffer(gpuFinderDirectionalSummaryBytes)
	if err != nil {
		_ = outcomes.Close()
		_ = params.Close()
		return fmt.Errorf("jabcode: allocate GPU directional summary: %w", err)
	}
	args, err := b.device.NewBuffer(gpuFinderDirectionalArgsBytes)
	if err != nil {
		_ = outcomes.Close()
		_ = params.Close()
		_ = summary.Close()
		return fmt.Errorf("jabcode: allocate GPU directional dispatch arguments: %w", err)
	}
	b.dirChainOutcomes, b.dirChainParams, b.dirSummary, b.dirArgs = outcomes, params, summary, args
	if b.onRetainedAllocation != nil {
		b.onRetainedAllocation(gpuFinderDirectionalOutcomeBytes +
			gpuFinderDirectionalChainParamsBytes + gpuFinderDirectionalSummaryBytes +
			gpuFinderDirectionalArgsBytes)
	}
	return nil
}

func (b *gpuBinarizer) closeDirectional() error {
	if b.dirBindings == nil {
		return nil
	}
	closeErrors := []error{b.dirBindings.Close()}
	b.dirBindings = nil
	for _, buf := range []**vulki.Buffer{
		&b.dirChainOutcomes, &b.dirChainParams, &b.dirSummary, &b.dirArgs,
		&b.dirRecords, &b.dirCounters, &b.dirParams,
	} {
		if *buf != nil {
			closeErrors = append(closeErrors, (*buf).Close())
			*buf = nil
		}
	}
	return errors.Join(closeErrors...)
}
