//go:build !js

package detect

import "github.com/srlehn/jabcode/internal/ldpccatalog"

// A payload code has wc < wr <= MaxRowWeight, so no variable participates in
// more checks than this. Keeping this format bound beside the allocation makes a
// future parity construction fail closed instead of indexing beyond resident
// scratch.
const gpuLDPCSoftMaxColumnDegree = ldpccatalog.MaxRowWeight - 1

const (
	gpuLDPCSoftMaxEdges          = gpuLDPCMaxSub * gpuLDPCSoftMaxColumnDegree
	gpuLDPCSoftColumnWords       = gpuLDPCMaxSub * (1 + gpuLDPCSoftMaxColumnDegree)
	gpuLDPCSoftColumnBufferWords = 2 * gpuLDPCSoftColumnWords
	gpuLDPCSoftMessageWords      = gpuLDPCMaxBlocks * gpuLDPCSoftMaxEdges
	gpuLDPCSoftIndirectWords     = 12
)

const (
	gpuLDPCSoftReliabilityIndirectOffset = iota * 3 * 4
	gpuLDPCSoftGraphIndirectOffset
	gpuLDPCSoftCorrectionIndirectOffset
	gpuPayloadClassificationIndirectOffset
)

// gpuLDPCSoftRetainedBytes is one bounded column-to-edge view for each parity
// shape, one reliability word per resident codeword bit, one signed message per
// edge, and the three indirect dispatch records. The column view is built on the
// device only when hard correction fails.
const gpuLDPCSoftRetainedBytes = (gpuLDPCSoftColumnBufferWords +
	gpuLDPCMaxBlocks*gpuLDPCMaxSub + gpuLDPCSoftMessageWords +
	gpuLDPCSoftIndirectWords) * 4
