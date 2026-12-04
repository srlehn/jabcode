//go:build !js && !jabcode_bsi && !jabcode_legacy

package detect

import (
	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/wire"
)

const gpuSecondaryRetainedBytes = 0
const gpuSecondaryBufferCount = 0

var (
	secondaryBSIPrepareWGSL  string
	secondaryBSICrossWGSL    string
	secondaryBSIMetadataWGSL string
	secondaryBSIFarWGSL      string
	secondaryBSIFinishWGSL   string
	secondaryBSIPayloadWGSL  string
	secondaryBSIFinalizeWGSL string
)

func gpuSecondaryBSIShaderSource(string) string { return "" }

func (resident *gpuResidentBinarizer) initializeSecondaryBSI() error { return nil }

func (resident *gpuResidentBinarizer) recordSecondaryBSIRoot(*vulki.Recorder, int, int, wire.Variant) error {
	return nil
}
