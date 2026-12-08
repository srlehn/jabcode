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
// the only accepted one within one flip, and must leave the decoder's own
// answer untouched where two accepted modes are equally near. ISO and current C
// accept four and eight colours only, whose codewords are far enough apart that
// every single error is repaired; the high-colour variant accepts every mode,
// where the code's distance of 2 leaves some errors one flip from two.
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
				decoded := int(dec[0])<<2 | int(dec[1])<<1 | int(dec[2])
				got := decoded
				if nc, repaired := nearestAcceptedColorMode(received, decoded, variant); repaired {
					got = nc
				}
				near := 0
				for mode, other := range codewords {
					if variant.AcceptsColorMode(mode) && bits.OnesCount32(word^other) <= 1 {
						near++
					}
				}
				if len(variant.ColorModes()) == 2 && near != 1 {
					t.Fatalf("%s: one error at bit %d of mode %d is within one flip of %d modes", variant, bit, sent, near)
				}
				want := sent
				if near != 1 {
					want = decoded
				}
				if got != want {
					t.Errorf("%s: mode %d with an error at bit %d decoded as %d, want %d", variant, sent, bit, got, want)
				}
			}
		}
	}
}
