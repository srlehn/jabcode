//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import "github.com/srlehn/vulki"

// finderChainDirectionalFor picks the chain kernel a seek channel is read by,
// without the binding set that goes with it: a lane brings its own.
func (set *gpuDecodeKernels) finderChainDirectionalFor(channel int) (*vulki.Kernel, error) {
	if channel == bsiFamilySeekChannel {
		return set.finderChainDirectionalBSI()
	}
	return set.finderChainDirectional()
}
