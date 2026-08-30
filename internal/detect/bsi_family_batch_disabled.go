//go:build (!jabcode_bsi && !jabcode_legacy) || js

package detect

// ResidentSecondFamily reports whether the resident locate batch weighs a
// second wire family. This build compiles none.
func ResidentSecondFamily() bool { return false }

// AdoptSecondFamilyBatch has no second family to adopt in this build.
func (d *PrimaryDetector) AdoptSecondFamilyBatch(PrimaryBatchSecondFamily) bool {
	return false
}
