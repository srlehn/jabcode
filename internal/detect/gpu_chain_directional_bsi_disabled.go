//go:build !jabcode_bsi && !jabcode_legacy && !js

package detect

import "github.com/srlehn/vulki"

// finderChainDirectionalFor has one family to pick from in this build.
func (set *gpuDecodeKernels) finderChainDirectionalFor(int) (*vulki.Kernel, error) {
	return set.finderChainDirectional()
}
