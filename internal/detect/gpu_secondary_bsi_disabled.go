//go:build !jabcode_bsi && !js

package detect

import "github.com/srlehn/vulki"

const gpuSecondaryRetainedBytes = 0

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

func (resident *gpuResidentBinarizer) recordSecondaryBSIRoot(*vulki.Recorder, int) error {
	return nil
}
