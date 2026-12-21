//go:build jabcode_legacy

package read

import (
	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

func decodeVariantDockedSecondary(bm *core.Bitmap, masks detect.Masks, host, secondary *core.DecodedSymbol, dockedPosition int, trace *decode.ModuleClassificationTrace) (*core.Bitmap, *core.Bitmap, int) {
	switch secondary.WireVariant {
	case wire.PreV2C:
		matrix := detect.DetectPreV2CSecondary(bm, masks, host, secondary, dockedPosition)
		if matrix == nil {
			return nil, nil, core.Failure
		}
		if trace != nil {
			return matrix, nil, decode.DecodePreV2CSecondaryTraced(matrix, secondary, trace)
		}
		return matrix, nil, decode.DecodePreV2CSecondary(matrix, secondary)
	case wire.BSI:
		return decodeBSIDockedSecondary(bm, masks, host, secondary, dockedPosition, trace)
	default:
		matrix, result := decodeCurrentDockedSecondary(bm, masks, host, secondary, dockedPosition, trace)
		return matrix, nil, result
	}
}

// replayVariantDockedSecondary reads a historical secondary from the grids
// another route sampled for it, as decodeVariantDockedSecondary reads the
// grids it samples itself.
func replayVariantDockedSecondary(host, secondary *core.DecodedSymbol, metadata, matrix *core.Bitmap, trace *decode.ModuleClassificationTrace) int {
	switch secondary.WireVariant {
	case wire.PreV2C:
		if matrix == nil {
			return core.Failure
		}
		return decode.DecodePreV2CSecondaryTraced(matrix, secondary, trace)
	case wire.BSI:
		return replayBSIDockedSecondary(host, secondary, metadata, matrix, trace)
	default:
		return core.Failure
	}
}
