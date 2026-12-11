//go:build !js && !jabcode_bsi && !jabcode_legacy

package detect

import (
	"github.com/srlehn/vulki"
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

func gpuDiagSecondaryShaderSource() string { return "" }

func (resident *gpuResidentBinarizer) initializeSecondaryBSI() error { return nil }

func (resident *gpuResidentBinarizer) recordSecondaryQueue(*vulki.Recorder, int, int, int, bool, *gpuPassCapture) error {
	return nil
}

func (capture *gpuPassCapture) collectSecondaries(*BatchDiagnostics, []PrimaryBatchAttempt) error {
	return nil
}
