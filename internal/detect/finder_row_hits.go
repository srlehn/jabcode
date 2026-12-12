package detect

// Finder records cross between kernels in this fixed byte layout, which the
// record shaders are generated with.
const (
	gpuFinderScanRecordWords   = 8
	gpuFinderScanHeaderBytes   = 16
	gpuFinderChainOutcomeWords = 6
)

// Outcome flag bits, mirroring the per-hit stat counters of the CPU chain.
// The colour bits are the device's verdict on the source-level signal an FP1 or
// FP2 candidate must show: evaluated says the kernel had the balanced image and
// decided, ok says the candidate passed.
const (
	chainFlagBranchBlue     = 1 << 0
	chainFlagBranchRed      = 1 << 1
	chainFlagRedColor       = 1 << 2
	chainFlagRedClassified  = 1 << 3
	chainFlagSurvivor       = 1 << 4
	chainFlagContextualSeed = 1 << 5
	chainFlagColorEvaluated = 1 << 6
	chainFlagColorOK        = 1 << 7
)

// gpuFinderChainFlagColorSource is the parameter bit that tells the chain
// kernel its colour source is bound.
const gpuFinderChainFlagColorSource = 1 << 1

const (
	// The row chain folds every hit into one counter block per scan channel and
	// compacts only the candidates the finder fold can act on. The module-size
	// histogram accumulates in the shared seed histogram across every scan of a
	// locate instead.
	gpuRowSummaryWords    = 7
	gpuRowSummaryChannels = 3
	gpuRowSummaryBytes    = gpuRowSummaryChannels * gpuRowSummaryWords * 4

	// gpuRowCompactCapacity bounds one channel's compacted candidates. A pass
	// retains at most maxFinderPatterns survivors and maxContextualFinderSeeds
	// weak candidates, so a longer list could not be acted on in full.
	gpuRowCompactCapacity = maxFinderPatterns + maxContextualFinderSeeds
	gpuRowCompactWords    = 13
	gpuRowCompactBytes    = gpuRowSummaryChannels * gpuRowCompactCapacity * gpuRowCompactWords * 4

	// Summary word offsets within a channel's block, matching
	// finder_chain_row.wgsl.
	gpuRowSummaryCompacted     = 0
	gpuRowSummaryRawHits       = 1
	gpuRowSummaryBranchBlue    = 2
	gpuRowSummaryBranchRed     = 3
	gpuRowSummaryRedColor      = 4
	gpuRowSummaryRedClassified = 5
	gpuRowSummaryOverflow      = 6
)

// bsiFamilyFinderCoreColors are the default-palette color indexes of the four
// BSI TR-03137 primary finder cores. The table lives untagged because the
// chain kernel parameter block always carries both classification tables;
// the BSI chain kernel itself is compiled in only by the BSI decoder tags.
var bsiFamilyFinderCoreColors = [4]int{1, 2, 5, 6}

// finderScanChannelMask maps the requested finder families to the channels
// their row scans seed on: the current family seeks on green, the BSI-era
// family on red.
func finderScanChannelMask(wantCurrent, wantBSI bool) uint32 {
	var mask uint32
	if wantCurrent {
		mask |= 1 << 1
	}
	if wantBSI {
		mask |= 1 << 0
	}
	return mask
}
