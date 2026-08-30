//go:build (!jabcode_bsi && !jabcode_legacy) || js

package detect

// AdoptSecondFamilyBatch has no second family to adopt in this build.
func (d *PrimaryDetector) AdoptSecondFamilyBatch(PrimaryBatchSecondFamily) bool {
	return false
}
