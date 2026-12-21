//go:build !jabcode_bsi

package read

import (
	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
)

func decodeBSIDockedSecondary(*core.Bitmap, detect.Masks, *core.DecodedSymbol, *core.DecodedSymbol, int, *decode.ModuleClassificationTrace) (*core.Bitmap, *core.Bitmap, int) {
	return nil, nil, core.Failure
}

func replayBSIDockedSecondary(*core.DecodedSymbol, *core.DecodedSymbol, *core.Bitmap, *core.Bitmap, *decode.ModuleClassificationTrace) int {
	return core.Failure
}
