//go:build !jabcode_bsi && !jabcode_legacy

package read

import (
	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
)

func decodeVariantDockedSecondary(bm *core.Bitmap, masks detect.Masks, host, secondary *core.DecodedSymbol, dockedPosition int, trace *decode.ModuleClassificationTrace) (*core.Bitmap, *core.Bitmap, int) {
	matrix, result := decodeCurrentDockedSecondary(bm, masks, host, secondary, dockedPosition, trace)
	return matrix, nil, result
}

// replayVariantDockedSecondary reads a historical secondary from the grids
// another route sampled for it; this build reads no historical family.
func replayVariantDockedSecondary(*core.DecodedSymbol, *core.DecodedSymbol, *core.Bitmap, *core.Bitmap, *decode.ModuleClassificationTrace) int {
	return core.Failure
}
