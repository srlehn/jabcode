//go:build !js

package detect

import (
	"github.com/srlehn/vulki"
)

// The ballot kernels compact boundaries in lane order. Their fast path derives
// a subgroup index as local_invocation_index / subgroup_size, but Vulkan does
// not define that relationship. Each workgroup therefore measures the mapping
// before using it and selects its portable scan path on the device when the
// relationship does not hold.
//
// Keeping that decision in the same dispatch matters to the resident transfer
// contract: a host probe would need its own submit, wait, and download before
// the first image could run.

// finderBallotMinSubgroupSize is the smallest subgroup the ballot kernels can
// run on. They size their per-subgroup total array as WORKGROUP / 4, so a
// smaller subgroup yields more subgroups than the array holds and indexes past
// it. Vulkan permits sizes 1 and 2, so this is a real device class.
const finderBallotMinSubgroupSize = 4

// finderBallotWorkgroup mirrors WORKGROUP in the ballot shaders. The workgroup
// size is declared in WGSL, but full subgroups require it to divide into whole
// subgroups, so the host needs the same number to decide that before building
// anything.
const finderBallotWorkgroup = 256

// finderScanWorkgroupSupported reports whether this device can launch the
// directional scan kernels at all.
//
// **Every kernel in this stage declares a 256-lane workgroup**, the ballot and
// scan window kernels alike, so this is a prerequisite for the whole stage and
// not a choice between variants. Vulkan Core guarantees only 128 for both
// MaxComputeWorkGroupInvocations and the x dimension of MaxComputeWorkGroupSize,
// so a conformant device may refuse every one of them. Such a device keeps the
// CPU route, which is unaffected; supporting it on the device would mean a
// second set of kernels at 128 lanes, which is worth building only if one turns
// up.
func finderScanWorkgroupSupported(limits vulki.Limits) bool {
	return limits.MaxComputeWorkGroupInvocations >= finderBallotWorkgroup &&
		limits.MaxComputeWorkGroupSize[0] >= finderBallotWorkgroup
}

// finderBallotUsable reports whether the ballot kernels may be built here.
//
// **The size a compute pipeline runs at is the device's own SubgroupSize**, not
// anything in the size-control range. A pipeline only draws from
// MinSubgroupSize..MaxSubgroupSize when it opts in with
// ALLOW_VARYING_SUBGROUP_SIZE, which vulki never sets. So SubgroupSize is the
// only size this decision may look at, and treating the range's low end as
// reachable - as this did briefly - rules out capable devices for a size they
// will never be given.
func (set *gpuDecodeKernels) finderBallotUsable() bool {
	if set == nil || set.device == nil {
		return false
	}
	return finderBallotUsableFor(set.device.Info().Limits)
}

// finderBallotUsableFor decides the same thing from limits alone, so the device
// classes the development hardware cannot present stay reachable in a test.
func finderBallotUsableFor(limits vulki.Limits) bool {
	if !finderScanWorkgroupSupported(limits) {
		return false
	}
	// A zero size means the implementation reported nothing, which is unknown
	// rather than supported.
	if limits.SubgroupSize == 0 {
		return false
	}
	if limits.SubgroupOperations&finderBallotOperations != finderBallotOperations ||
		!limits.FullSubgroupsSupported {
		return false
	}
	// Full subgroups require the workgroup to be a whole number of subgroups,
	// and the per-subgroup array bounds how small they may be.
	return limits.SubgroupSize >= finderBallotMinSubgroupSize &&
		finderBallotWorkgroup%limits.SubgroupSize == 0
}
