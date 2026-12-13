//go:build jabcode_non_iso_encode

package encode

import (
	"testing"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestCurrentCSecondaryInheritsHostECC(t *testing.T) {
	sweepInheritedSecondaryECC(t, wire.EncodeCurrentC, secondaryMetadataSE0)
}

func TestBSISecondaryInheritsHostECC(t *testing.T) {
	sweepInheritedSecondaryECC(t, wire.EncodeBSI, bsiSecondaryMetadataSE0)
}

// bsiSecondaryMetadataSE0 reports whether the BSI writer wrote SE=0. Part I
// of a BSI secondary's metadata, SS, SE and SF, leads the metadata
// LDPC-encoded at rate 1/2, and is decoded here as the reader decodes it.
func bsiSecondaryMetadataSE0(e *encoder) bool {
	const part1Bits, encodedPart1Bits = 3, 3 * 2
	part1, ok := ecc.DecodeLDPCHardVariant(e.symbols[1].metadata[:encodedPart1Bits], 2, -1, wire.BSI, false)
	return ok && len(part1) >= part1Bits && part1[1] == 0
}
