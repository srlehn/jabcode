//go:build !jabcode_bsi && !jabcode_legacy && !js

package detect

import "github.com/srlehn/jabcode/internal/wire"

// This build has no BSI-era decoder, so the fixed result batch reserves nothing
// for a second family and no second traversal is recorded.
const (
	gpuPrimaryResultSecondSlots = 0
	gpuPrimaryResultBSIWords    = 0
	gpuSecondaryResultSlots     = 0
	gpuSecondaryControlWords    = 0
)

var gpuFinderBSIResidentFamily = gpuFinderResidentFamily{channel: -1}

func gpuPrimaryBatchSecondFamily([]byte, []wire.Variant) (PrimaryBatchSecondFamily, error) {
	return PrimaryBatchSecondFamily{}, nil
}
