//go:build jabcode_non_iso_encode

package encode

import (
	"testing"

	"github.com/srlehn/jabcode/internal/wire"
)

func TestCurrentCSecondaryInheritsHostECC(t *testing.T) {
	sweepInheritedSecondaryECC(t, wire.EncodeCurrentC, secondaryMetadataSE0)
}

// The BSI writer writes SE=0 exactly when the secondary's pair equals its
// host's, and places that bit only in LDPC-encoded metadata.
func TestBSISecondaryInheritsHostECC(t *testing.T) {
	sweepInheritedSecondaryECC(t, wire.EncodeBSI, func(e *encoder) bool {
		return e.symbols[1].wcwr == e.symbols[0].wcwr
	})
}
