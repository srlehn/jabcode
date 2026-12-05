//go:build !jabcode_non_iso_encode

package main

import (
	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/wire"
)

// encodeProfiles lists the profiles this build's encoder writes.
var encodeProfiles = []wire.Variant{wire.ISO23634}

// encodeProfileOption has nothing to select: the untagged encoder is ISO only
// and does not export a profile option.
func encodeProfileOption(wire.Variant) jabcode.Option { return nil }

const encodeColorsUsage = "  -c, --colors n            module colors: 4 or 8\n"
