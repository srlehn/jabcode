package decode

import (
	"math/bits"
	"testing"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestPartIColorModeRepair holds Part I decoding to the variant's accepted
// colour modes. One error must decode to the sent mode whenever its codeword is
// the only accepted one at distance 1, and to one of the nearest otherwise. ISO
// and current C accept four and eight colours only, whose codewords are far
// enough apart that every single error is repaired; the high-colour variant
// accepts every mode, where the code's distance of 2 leaves some errors one
// flip from two accepted modes.
func TestPartIColorModeRepair(t *testing.T) {
	for _, variant := range []wire.Variant{wire.ISO23634, wire.CurrentC, wire.ISOHighColor} {
		codewords, ok := ecc.PartICodewords(variant)
		if !ok {
			t.Fatalf("%s: no Part I codewords", variant)
		}
		for sent, codeword := range codewords {
			if !variant.AcceptsColorMode(sent) {
				continue
			}
			for bit := range spec.PrimaryMetadataPart1Length {
				word := codeword ^ 1<<bit
				received := make([]byte, spec.PrimaryMetadataPart1Length)
				for i := range received {
					received[i] = byte(word>>i) & 1
				}
				dec, _ := ecc.DecodeLDPCHardVariant(received, 3, 0, variant)
				got := int(dec[0])<<2 | int(dec[1])<<1 | int(dec[2])
				if nc, repaired := nearestAcceptedColorMode(received, got, variant); repaired {
					got = nc
				}
				var nearest []int
				for mode, other := range codewords {
					if variant.AcceptsColorMode(mode) && bits.OnesCount32(word^other) == 1 {
						nearest = append(nearest, mode)
					}
				}
				unique := len(nearest) == 1
				if variant.LowColorOnly() && !unique {
					t.Fatalf("%s: one error at bit %d of mode %d is one flip from modes %v", variant, bit, sent, nearest)
				}
				if (unique && got != sent) || (!unique && got != nearest[0] && got != nearest[1]) {
					t.Errorf("%s: mode %d with an error at bit %d decoded as %d, nearest %v", variant, sent, bit, got, nearest)
				}
			}
		}
	}
}
