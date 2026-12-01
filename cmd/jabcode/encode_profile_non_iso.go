//go:build jabcode_non_iso_encode

package main

import (
	"fmt"
	"io"

	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/wire"
)

// encodeProfiles lists the profiles this build's encoder writes.
var encodeProfiles = []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC, wire.BSI}

func encodeProfileOption(variant wire.Variant) jabcode.Option {
	switch variant {
	case wire.ISOHighColor:
		return jabcode.WithProfile(jabcode.ProfileHighColor)
	case wire.CurrentC:
		return jabcode.WithProfile(jabcode.ProfileCurrentC)
	case wire.BSI:
		return jabcode.WithProfile(jabcode.ProfileBSI)
	default:
		return jabcode.WithProfile(jabcode.ProfileISO23634)
	}
}

func encodeColorsUsage(w io.Writer) {
	fmt.Fprintln(w, "  -c, --colors n            module colors: 4 or 8; hc and bsi also 16, 32, 64,")
	fmt.Fprintln(w, "                            128 or 256")
}
