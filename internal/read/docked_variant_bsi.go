//go:build jabcode_bsi && !jabcode_legacy

package read

import (
	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

func decodeVariantDockedSecondary(bm *core.Bitmap, masks detect.Masks, host, secondary *core.DecodedSymbol, dockedPosition int, trace *decode.ModuleClassificationTrace) (*core.Bitmap, *core.Bitmap, int) {
	if secondary.WireVariant == wire.BSI {
		return decodeBSIDockedSecondary(bm, masks, host, secondary, dockedPosition, trace)
	}
	matrix, result := decodeCurrentDockedSecondary(bm, masks, host, secondary, dockedPosition, trace)
	return matrix, nil, result
}

// replayVariantDockedSecondary reads a historical secondary from the grids
// another route sampled for it, as decodeVariantDockedSecondary reads the
// grids it samples itself.
func replayVariantDockedSecondary(host, secondary *core.DecodedSymbol, metadata, matrix *core.Bitmap, trace *decode.ModuleClassificationTrace) int {
	if secondary.WireVariant == wire.BSI {
		return replayBSIDockedSecondary(host, secondary, metadata, matrix, trace)
	}
	return core.Failure
}
