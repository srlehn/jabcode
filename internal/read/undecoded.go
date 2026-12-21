package read

import (
	"fmt"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// currentFamilyVariants lists every wire variant of the current finder family,
// compiled into this build or not.
var currentFamilyVariants = [...]wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC}

// variantTag names the build tag that compiles an optional decoder variant.
func variantTag(v wire.Variant) string {
	switch v {
	case wire.ISOHighColor:
		return "jabcode_high_color"
	case wire.BSI:
		return "jabcode_bsi"
	case wire.CurrentC, wire.PreV2C:
		return "jabcode_legacy"
	}
	return ""
}

// undecoded is a sampled primary whose colour mode no enabled wire variant
// defines, and a variant the read left out that interprets it. It lets a read
// that failed everywhere tell a decoder it lacks from a capture it could not
// read; the zero value means no such primary was seen.
type undecoded struct {
	colors  int
	variant wire.Variant
}

// merge keeps the larger declared colour count, so the result does not depend
// on the order in which concurrent routes report.
func (u *undecoded) merge(o undecoded) {
	if u != nil && o.colors > u.colors {
		*u = o
	}
}

// err is the error of a read that decoded nothing.
func (u undecoded) err() error {
	if u.colors == 0 {
		return errDecodeFailed
	}
	return fmt.Errorf("%w: the code declares %d module colours, which the enabled decoders do not read; the %s build tag adds them",
		errDecodeFailed, u.colors, variantTag(u.variant))
}

// undecodedPrimary reports a sampled current-family primary whose metadata
// declares a colour mode none of capabilities' variants defines. Noise must
// not produce the report, so a left-out variant has to read both metadata
// parts explicitly with satisfied parity, the evidence on which the payload
// admission waives its palette and fixed-pattern checks. Those checks are not
// asked here: camera captures of such codes fail them often enough to hide
// the report from the reads it is for. It is asked only after every enabled
// interpretation of the sample failed, and Part I read alone screens the
// sample before any observation runs.
func undecodedPrimary(matrix *core.Bitmap, base core.DecodedSymbol, capabilities wire.Capabilities) undecoded {
	if matrix == nil || !matrix.HasPixels() || !spec.ValidSideSize(matrix.Width) || !spec.ValidSideSize(matrix.Height) {
		return undecoded{}
	}
	for _, v := range currentFamilyVariants {
		if capabilities.Has(v) {
			continue
		}
		nc, clean := declaredColorMode(matrix, v)
		if !clean || !v.AcceptsColorMode(nc) || enabledColorMode(capabilities, nc) {
			continue
		}
		symbol := base
		symbol.WireVariant = v
		var trace decode.PrimaryTrace
		_, res := decode.ObservePrimaryTraced(matrix, &symbol, &trace)
		if res != core.Success || !trace.PartISyndromeOK || !trace.PartIISyndromeOK {
			continue
		}
		return undecoded{colors: 1 << (nc + 1), variant: v}
	}
	return undecoded{}
}

// declaredColorMode reads Part I of a sampled primary alone under variant v:
// the colour mode it declares, and whether it decoded explicitly with
// satisfied parity.
func declaredColorMode(matrix *core.Bitmap, v wire.Variant) (nc int, clean bool) {
	symbol := core.DecodedSymbol{WireVariant: v}
	dataMap := make([]byte, matrix.Width*matrix.Height)
	x, y, count := spec.PrimaryMetadataX, spec.PrimaryMetadataY, 0
	ret, syndromeOK := decode.DecodePrimaryMetadataPartI(matrix, &symbol, dataMap, &count, &x, &y)
	return symbol.Meta.NC, ret == core.Success && syndromeOK
}

func enabledColorMode(capabilities wire.Capabilities, nc int) bool {
	for _, v := range currentFamilyVariants {
		if capabilities.Has(v) && v.AcceptsColorMode(nc) {
			return true
		}
	}
	return false
}
