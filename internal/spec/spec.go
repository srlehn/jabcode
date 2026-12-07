// Package spec holds JAB Code symbol geometry, metadata layout, masking and
// finder core-color constants shared by the encoder and decoder.
package spec

import (
	"image"
	"math/bits"
)

// A side of side version v holds SideBase + SideStep*v modules, for v from
// MinSideVersion to MaxSideVersion.
const (
	SideBase       = 17
	SideStep       = 4
	MinSideVersion = 1
	MaxSideVersion = 32
	MinSideSize    = SideBase + SideStep*MinSideVersion
	MaxSideSize    = SideBase + SideStep*MaxSideVersion
)

// MaxBitsPerModule is the bit depth of the largest colour mode.
const (
	MaxBitsPerModule = 8
	MaxColors        = 1 << MaxBitsPerModule
)

// MaxCodewordBits bounds a symbol's codeword: every module of the largest
// symbol at the largest bit depth.
const MaxCodewordBits = MaxSideSize * MaxSideSize * MaxBitsPerModule

// VersionToSize returns the module side length of a symbol of the given side
// version.
func VersionToSize(v int) int { return SideBase + SideStep*v }

// SizeToVersion returns the side version of a symbol with the given module side
// length.
func SizeToVersion(s int) int { return (s - SideBase) / SideStep }

// ValidSideSize reports whether s is a legal module side length, the size of
// some side version from MinSideVersion to MaxSideVersion.
func ValidSideSize(s int) bool {
	return s >= MinSideSize && s <= MaxSideSize && (s-SideBase)%SideStep == 0
}

// The E metadata field stores wc-MinColWeight in its first half and
// wr-MinRowWeight in its second, so these are the smallest weights a symbol
// can state, and the field's width fixes the largest.
const (
	MinColWeight = 3
	MinRowWeight = 4
)

// StandardMaxRowWeight is the largest row weight ISO/IEC 23634 section 5.4.2
// and BSI TR-03137 Part 2 section 4.4.1 let an encoder choose. Both give wc 3
// to 8 and wr 4 to 9, and a usable code has wc below wr, so this one bound
// implies the column weight's. ISO section 6.6 h) 3) fails decoding on an
// invalid parameter, and section 5.4.2's range is the only one ISO gives, so
// ISO-base readers apply this bound too. wire.Variant.MaxRowWeight gives each
// family's reader bound.
const StandardMaxRowWeight = 9

// ErrorCorrectionBits is the width of the E metadata field of ISO and of the
// C-lineage formats that share its layout.
const ErrorCorrectionBits = 6

// MaxRowWeight is the largest row weight a 6-bit E field can state. The LDPC
// catalog covers every code up to it.
const MaxRowWeight = 1<<(ErrorCorrectionBits/2) - 1 + MinRowWeight

// bsiMinErrorCorrectionBits is the narrowest BSI E field, the width the
// smallest symbols carry.
const bsiMinErrorCorrectionBits = 10

// BSIMaxRowWeight bounds the row weight decoded from BSI metadata: the most
// the narrowest E field can state. The wider fields of larger symbols can state
// more, and a reader refuses that as implausible, so one bound holds for every
// symbol size.
const BSIMaxRowWeight = 1<<(bsiMinErrorCorrectionBits/2) - 1 + MinRowWeight

// BSIErrorCorrectionBitLength returns the width of the BSI E metadata field
// for a symbol with the given side versions.
func BSIErrorCorrectionBitLength(sideVersion image.Point) int {
	switch maximum := max(sideVersion.X, sideVersion.Y); {
	case maximum <= 4:
		return bsiMinErrorCorrectionBits
	case maximum <= 8:
		return 12
	case maximum <= 16:
		return 14
	default:
		return 16
	}
}

// Log2Int returns log2(n) for a power-of-two n (the bits-per-module count).
func Log2Int(n int) int { return bits.Len(uint(n)) - 1 }

// DefaultModuleColorMode is the Nc of a default-mode primary symbol, so its
// color count is 2^(Nc+1) = 8.
const DefaultModuleColorMode = 2

// DefaultECCLevel is the error-correction level of a default-mode primary symbol.
const DefaultECCLevel = 3

// DefaultMaskingReference is the fixed mask pattern used in default mode.
const DefaultMaskingReference = 7

// Encoding modes shared by the encoder's mode optimizer and the decoder; they
// index the per-character cost and decoding tables (encoder.h, decoder.h).
const (
	ModeUpper = iota
	ModeLower
	ModeNumeric
	ModePunct
	ModeMixed
	ModeAlphanumeric
	ModeByte
)

// ECCWeights maps an error-correction level to its LDPC (wc, wr) weights.
var ECCWeights = [11][2]int{ // ecclevel2wcwr (encoder.h)
	{4, 9}, {3, 8}, {3, 7}, {4, 9}, {3, 6}, {4, 7}, {4, 6}, {3, 4}, {4, 5}, {5, 6}, {6, 7},
}

// Symbol layout constants (jabcode.h, decoder.h).
const (
	ColorPaletteNumber = 4
	DistanceToBorder   = 4

	PrimaryMetadataX                 = 6
	PrimaryMetadataY                 = 1
	PrimaryMetadataPart1Length       = 6
	PrimaryMetadataPart2Length       = 38
	PrimaryMetadataPart1ModuleNumber = 4
)

// Finder-pattern core color indices in the 8-color default palette, used as
// fixed scalars during detection and masking (the Nc=2 column of
// tables.FPCoreColor).
const (
	FP0CoreColor = 0 // black
	FP1CoreColor = 0 // black
	FP2CoreColor = 6 // yellow
	FP3CoreColor = 3 // cyan
)

// PaletteCopies returns how many redundant copies of the colour palette a symbol
// embeds. The 4- and 8-colour modes embed four, which ISO/IEC 23634 4.3.9
// requires outright. The higher modes embed two: ISO covers them only in
// informative Annex G, whose budget is 128 modules for two palettes, while BSI
// TR-03137 Part 2 3.3.8 says normatively that two shall be placed. With two
// copies the up-to-64 embedded colours fit the primary symbol's fixed metadata
// region, which four copies overflow. The count is the same on encode and
// decode, so the palette round-trips.
func PaletteCopies(colorNumber int) int {
	if colorNumber <= 8 {
		return ColorPaletteNumber
	}
	return HighColorPaletteCopies
}

// HighColorPaletteCopies is how many palette copies a mode above eight colours
// embeds, and MaxPaletteBytes the largest embedded palette: the largest colour
// mode, three bytes per colour, in those copies.
const (
	HighColorPaletteCopies = 2
	MaxPaletteBytes        = MaxColors * 3 * HighColorPaletteCopies
)

// PaletteFinderColors returns how many of a symbol's palette colors are carried
// by the finder (primary) or alignment (secondary) patterns rather than embedded
// in the metadata region. ISO/IEC 23634 4.3.9 has each embedded palette carry
// every colour "except the two colours used by the nearest finder pattern or
// alignment pattern U or L", so the 4- and 8-colour modes carry two there. The
// higher modes carry none, because their finder cores are not palette colors 0
// and 1 (ISO/IEC 23634 Annex G embeds every color in the palettes).
func PaletteFinderColors(colorNumber int) int {
	if colorNumber <= 8 {
		return 2
	}
	return 0
}

// PalettePlacementSlots is how many palette colors a symbol embeds at most. The
// 128- and 256-color modes embed 64 representatives and interpolate the rest, so
// no mode ever walks more slots than this.
const PalettePlacementSlots = 64

// NextMetadataModuleInPrimary advances (x, y) to the next metadata/palette
// module position in a primary symbol. count is the running module index.
func NextMetadataModuleInPrimary(height, width, count int, x, y *int) {
	// Ports the primary-symbol metadata module walk in decoder.c.
	if count%4 == 0 || count%4 == 2 {
		*y = height - 1 - *y
	}
	if count%4 == 1 || count%4 == 3 {
		*x = width - 1 - *x
	}
	if count%4 == 0 {
		switch {
		case count <= 20 || (count >= 44 && count <= 68) || (count >= 96 && count <= 124) || (count >= 156 && count <= 172):
			*y++
		case (count > 20 && count < 44) || (count > 68 && count < 96) || (count > 124 && count < 156):
			*x--
		}
	}
	if count == 44 || count == 96 || count == 156 {
		*x, *y = *y, *x
	}
}

// NextMetadataModuleInSecondary advances (x, y) along the metadata strip of a
// BSI-era secondary symbol. count is the running module index.
func NextMetadataModuleInSecondary(count int, x, y *int) {
	// Ports getNextMetadataModuleInSlave in decoder.c.
	if count == 38 {
		*x = 2
		*y = 5
		return
	}
	if count&1 != 0 {
		*x++
		return
	}
	*x--
	*y++
}

// MaskValue returns the mask offset for module (x, y) under the given pattern.
func MaskValue(maskType, x, y int) int {
	// Ports maskSymbols/demaskSymbol in mask.c.
	switch maskType {
	case 0:
		return x + y
	case 1:
		return x
	case 2:
		return y
	case 3:
		return x/2 + y/3
	case 4:
		return x/3 + y/2
	case 5:
		return (x+y)/2 + (x+y)/3
	case 6:
		return (x*x*y)%7 + (2*x*x+2*y)%19
	case 7:
		return (x*y*y)%5 + (2*x+y*y)%13
	}
	return 0
}
