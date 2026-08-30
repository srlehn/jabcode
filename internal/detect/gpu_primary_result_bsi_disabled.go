//go:build !jabcode_bsi && !jabcode_legacy && !js

package detect

// This build has no BSI-era decoder, so the fixed result batch reserves nothing
// for a second family and no second traversal is recorded.
const gpuPrimaryResultBSIWords = 0

var gpuFinderBSIResidentFamily = gpuFinderResidentFamily{channel: -1}

func gpuPrimaryBatchSecondFamily([]byte) (PrimaryBatchSecondFamily, error) {
	return PrimaryBatchSecondFamily{}, nil
}
