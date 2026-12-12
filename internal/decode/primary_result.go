package decode

import (
	"image"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// DecodePrimaryResult applies and parses one primary symbol a device batch
// decoded. handled is false when the result does not describe this matrix, in
// which case the symbol is untouched; an answered failure is handled, so its
// hard correction is never repeated on the host.
func DecodePrimaryResult(
	result core.PrimaryDeviceResult,
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
) (ret int, handled bool) {
	if matrix == nil || symbol == nil ||
		!spec.ValidSideSize(matrix.Width) || !spec.ValidSideSize(matrix.Height) ||
		!applyPrimaryMetadata(matrix, symbol, result.Metadata) {
		return core.Failure, false
	}
	if result.Metadata.Rejected {
		symbol.SideSize = image.Pt(
			spec.VersionToSize(result.Metadata.SideVersion.X),
			spec.VersionToSize(result.Metadata.SideVersion.Y),
		)
		return core.Failure, true
	}
	if !result.Evidence.Admitted() || !result.PayloadOK || len(result.Payload) == 0 {
		return core.Failure, true
	}
	if symbol.WireVariant == wire.BSI || symbol.WireVariant == wire.PreV2C {
		// A pre-v2.0 C stream announces its own docking, which the device
		// parsed and stripped from the payload, so it stands even where the
		// default metadata above has none.
		if symbol.WireVariant == wire.PreV2C {
			symbol.Meta.DockedPosition = result.Metadata.DockedPosition
		}
		symbol.Data = append(symbol.Data[:0], result.Payload...)
		return core.Success, true
	}
	return decodeSymbolStream(result.Payload, symbol, 0), true
}

func applyPrimaryMetadata(
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
	meta core.PrimaryMetadata,
) bool {
	if meta.NC < 0 || meta.NC >= 8 {
		return false
	}
	colorNumber := 1 << (meta.NC + 1)
	copies := spec.PaletteCopies(colorNumber)
	if meta.Colors != colorNumber || len(meta.Palette) < colorNumber*3*copies {
		return false
	}
	// Default mode carries no explicit shape, so the format constants load here.
	if meta.Defaulted {
		LoadDefaultPrimaryMetadata(matrix, symbol)
	} else {
		symbol.Meta.DefaultMode = false
		symbol.Meta.NC = meta.NC
		symbol.Meta.SideVersion = meta.SideVersion
		symbol.Meta.ECL = meta.ECL
		symbol.Meta.MaskType = meta.MaskType
		symbol.Meta.DockedPosition = meta.DockedPosition
	}
	symbol.SideSize = image.Pt(matrix.Width, matrix.Height)
	symbol.Palette = meta.Palette
	return true
}
