//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"fmt"
	"math"

	"github.com/srlehn/jabcode/internal/core"
)

// gpuPrimaryResultBSIWords reserves the BSI-era family's traversal decision at
// the end of the fixed result batch. That batch is the locate's only
// host-facing transfer, so publishing the second family's selection into it is
// what lets a BSI read reach its geometry without a readback of its own.
const gpuPrimaryResultBSIWords = gpuFinderDecisionWords

// gpuFinderBSIResidentFamily is the BSI-era signature's resident traversal: it
// seeks in red, and its chain stamps no source-RGB verdict, so the assembly
// must judge its FP1 and FP2 survivors rather than defer them.
var gpuFinderBSIResidentFamily = gpuFinderResidentFamily{
	channel:              bsiFamilySeekChannel,
	noSourceColorVerdict: true,
}

// gpuPrimaryBatchSecondFamily reads the second family's section of the fixed
// result batch. A section the traversal never reached reports Have false, which
// is a fixed decline rather than an invitation to sweep the family on the host.
func gpuPrimaryBatchSecondFamily(out []byte) (PrimaryBatchSecondFamily, error) {
	var family PrimaryBatchSecondFamily
	section := out[gpuPrimaryResultBSIStatus*4:]
	word := func(index int) uint32 {
		value, _ := gpuPrimaryResultWord(section, index)
		return value
	}
	have := word(gpuFinderDecisionHave)
	consistent := word(gpuFinderDecisionConsistent)
	missing := word(gpuFinderDecisionMissing)
	corner := word(gpuFinderDecisionCornerSource)
	if have > 1 || consistent > have || missing > 4 ||
		word(gpuFinderDecisionDeclined)&^uint32(gpuFinderDeclineMask) != 0 {
		return family, fmt.Errorf("jabcode: GPU second family selection is invalid")
	}
	family.Have = have != 0
	family.Consistent = consistent != 0
	family.Declined = word(gpuFinderDecisionDeclined)
	family.Missing = int(missing)
	family.Corner = CornerSource(corner)
	if !family.Have {
		return family, nil
	}
	for pattern := range family.Patterns {
		base := gpuFinderDecisionPatterns + pattern*gpuFinderFoldPatternWords
		typ := word(base)
		x := math.Float32frombits(word(base + 2))
		y := math.Float32frombits(word(base + 3))
		module := math.Float32frombits(word(base + 4))
		found := word(base + 5)
		if typ != uint32(pattern) || found == 0 || module <= 0 ||
			math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) ||
			math.IsNaN(float64(y)) || math.IsInf(float64(y), 0) ||
			math.IsNaN(float64(module)) || math.IsInf(float64(module), 0) {
			return PrimaryBatchSecondFamily{}, fmt.Errorf(
				"jabcode: GPU second family finder %d is invalid", pattern)
		}
		family.Patterns[pattern] = FinderPattern{
			Typ:        pattern,
			direction:  int(int32(word(base + 1))),
			Center:     core.PointF{X: float64(x), Y: float64(y)},
			ModuleSize: float64(module),
			FoundCount: int(found),
		}
	}
	return family, nil
}
