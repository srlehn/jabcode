package decode

import (
	"image"
	"math/bits"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// Decoder status/constant values.
const MetadataFailed = -1

// fillDataMap marks the finder/alignment pattern modules as reserved (non-data)
// in the data map. type 0 = primary, 1 = secondary.
func fillDataMap(dataMap []byte, w, h, typ int) {
	// Ports fillDataMap in decoder.c.
	vx := spec.SizeToVersion(w) - 1
	vy := spec.SizeToVersion(h) - 1
	nApX := tables.APNum[vx]
	nApY := tables.APNum[vy]
	set := func(x, y int) { dataMap[y*w+x] = 1 }

	for i := range nApY {
		for j := range nApX {
			xo := tables.APPos[vx][j] - 1
			yo := tables.APPos[vy][i] - 1
			set(xo, yo)
			set(xo-1, yo)
			set(xo+1, yo)
			set(xo, yo-1)
			set(xo, yo+1)

			switch {
			case i == 0 && (j == 0 || j == nApX-1): // FP0/FP1 corners
				set(xo-1, yo-1)
				set(xo+1, yo+1)
				if typ == 0 {
					set(xo-2, yo-2)
					set(xo-1, yo-2)
					set(xo, yo-2)
					set(xo-2, yo-1)
					set(xo-2, yo)
					set(xo+2, yo+2)
					set(xo+1, yo+2)
					set(xo, yo+2)
					set(xo+2, yo+1)
					set(xo+2, yo)
				}
			case i == nApY-1 && (j == 0 || j == nApX-1): // FP2/FP3 corners
				set(xo+1, yo-1)
				set(xo-1, yo+1)
				if typ == 0 {
					set(xo+2, yo-2)
					set(xo+1, yo-2)
					set(xo, yo-2)
					set(xo+2, yo-1)
					set(xo+2, yo)
					set(xo-2, yo+2)
					set(xo-1, yo+2)
					set(xo, yo+2)
					set(xo-2, yo+1)
					set(xo-2, yo)
				}
			default:
				if (i%2 == 0 && j%2 == 0) || (i%2 == 1 && j%2 == 1) {
					set(xo-1, yo-1)
					set(xo+1, yo+1)
				} else {
					set(xo+1, yo-1)
					set(xo-1, yo+1)
				}
			}
		}
	}
}

// LoadDefaultPrimaryMetadata sets the metadata used when a primary symbol carries
// no explicit metadata.
func LoadDefaultPrimaryMetadata(matrix *core.Bitmap, symbol *core.DecodedSymbol) {
	// Ports loadDefaultPrimaryMetadata in decoder.c.
	symbol.Meta.DefaultMode = true
	symbol.Meta.NC = spec.DefaultModuleColorMode
	symbol.Meta.ECL = image.Pt(spec.ECCWeights[spec.DefaultECCLevel][0], spec.ECCWeights[spec.DefaultECCLevel][1])
	symbol.Meta.MaskType = spec.DefaultMaskingReference
	symbol.Meta.DockedPosition = 0
	symbol.Meta.SideVersion = image.Pt(spec.SizeToVersion(matrix.Width), spec.SizeToVersion(matrix.Height))
}

// ncPairValues validates the four Part I module colours (each must be one of the
// three Nc-encoding colours) and maps them to the two encoded 3-bit values.
func ncPairValues(moduleColor [spec.PrimaryMetadataPart1ModuleNumber]byte) (b0, b1 byte, ok bool) {
	for _, c := range moduleColor {
		if c != 0 && c != 3 && c != 6 {
			return 0, 0, false
		}
	}
	b0 = decodeNcModuleColor(moduleColor[0], moduleColor[1])
	b1 = decodeNcModuleColor(moduleColor[2], moduleColor[3])
	return b0, b1, b0 <= 7 && b1 <= 7
}

// decodeNcModuleColor maps a pair of metadata module colors to the encoded 3-bit
// value, or 8 if invalid.
func decodeNcModuleColor(m1, m2 byte) byte {
	// Ports decodeNcModuleColor in decoder.c.
	for i := range 8 {
		if int(m1) == tables.NcColorEncode[i][0] && int(m2) == tables.NcColorEncode[i][1] {
			return byte(i)
		}
	}
	return 8
}

// DecodePrimaryMetadataPartI decodes Nc from the four Part I metadata modules.
// Returns Success, Failure, or MetadataFailed (the latter triggers
// the default-metadata fallback, which is what happens for default-mode symbols).
// syndromeOK reports whether the hard-decoded part satisfied its LDPC parity
// checks - recorded for the caller's observation, not enforced here.
//
// The plain per-module classification decides from absolute channel values, which
// a display cast can defeat (a screen's black is bright enough in blue to fail the
// black test). When it produces an invalid Part I, the same four modules are
// re-classified against references derived from the symbol's own finder cores
// (partIColorRefs) before falling back to default metadata: a default-mode
// symbol has palette colours in these positions that still classify outside the
// Part I set, so the fallback semantics are preserved.
func DecodePrimaryMetadataPartI(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, moduleCount, x, y *int) (ret int, syndromeOK bool) {
	// Ports decodePrimaryMetadataPartI in decoder.c, plus the reference-anchored retry.
	var moduleColor [spec.PrimaryMetadataPart1ModuleNumber]byte
	var moduleRGB [spec.PrimaryMetadataPart1ModuleNumber][3]byte
	bpp := matrix.Channels
	bytesPerRow := matrix.Width * bpp
	for *moduleCount < spec.PrimaryMetadataPart1ModuleNumber {
		off := (*y)*bytesPerRow + (*x)*bpp
		copy(moduleRGB[*moduleCount][:], matrix.Pix[off:off+3])
		moduleColor[*moduleCount] = DecodeModuleNC(matrix.Pix[off : off+3])
		dataMap[(*y)*matrix.Width+(*x)] = 1
		(*moduleCount)++
		spec.NextMetadataModuleInPrimary(matrix.Height, matrix.Width, *moduleCount, x, y)
	}
	b0, b1, ok := ncPairValues(moduleColor)
	if !ok {
		if refs, refsOK := partIColorRefs(matrix); refsOK {
			for i := range moduleColor {
				moduleColor[i] = decodeModuleNCRef(moduleRGB[i][:], &refs)
			}
			b0, b1, ok = ncPairValues(moduleColor)
		}
		if !ok {
			return MetadataFailed, false
		}
	}
	part1 := make([]byte, spec.PrimaryMetadataPart1Length)
	bc := 0
	for _, b := range [2]byte{b0, b1} {
		for i := range 3 {
			part1[bc] = (b >> (2 - i)) & 1
			bc++
		}
	}
	wc := 3
	if spec.PrimaryMetadataPart1Length > 36 {
		wc = 4
	}
	// The syndrome result is not enforced here: metadata has fallback ladders
	// of its own, and gating them is a separate measured change.
	dec, syndromeOK := ecc.DecodeLDPCHardVariant(part1, wc, 0, symbol.WireVariant)
	if len(dec) < 3 {
		return core.Failure, false
	}
	symbol.Meta.NC = int(dec[0])<<2 + int(dec[1])<<1 + int(dec[2])
	if nc, repaired := nearestAcceptedColorMode(part1, symbol.Meta.NC, symbol.WireVariant); repaired {
		symbol.Meta.NC = nc
		syndromeOK = true
	}
	return core.Success, syndromeOK
}

// nearestAcceptedColorMode corrects a Part I colour mode when one error
// separates the received word from a mode the variant accepts. The Part I code
// alone has distance 2, so bit-flipping can settle on a mode two flips away, or
// on one the variant never declares, while the sent mode is one flip away. Among
// the accepted modes nearest the received word, the decoder's answer stays when
// it is one of them, so nothing it already reads changes; otherwise the lowest
// nearest mode is taken. Beyond one error the decoder's answer stands.
// metadata_palette.wgsl applies the same rule on the device.
func nearestAcceptedColorMode(received []byte, nc int, variant wire.Variant) (int, bool) {
	codewords, ok := ecc.PartICodewords(variant)
	if !ok {
		return nc, false
	}
	var word uint32
	for i, bit := range received {
		word |= uint32(bit&1) << i
	}
	distance := func(mode int) int { return bits.OnesCount32(word ^ codewords[mode]) }
	nearest, best := -1, len(received)+1
	for mode := range codewords {
		if variant.AcceptsColorMode(mode) && distance(mode) < best {
			nearest, best = mode, distance(mode)
		}
	}
	if nearest < 0 || best > 1 || (variant.AcceptsColorMode(nc) && distance(nc) == best) {
		return nc, false
	}
	return nearest, true
}

// DecodePrimaryMetadataPartII decodes the version, ECC level and mask reference
// from Part II of the primary metadata. syndromeOK reports whether the
// hard-decoded part satisfied its LDPC parity checks - recorded for the
// caller's observation, not enforced here.
func DecodePrimaryMetadataPartII(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64, moduleCount, x, y *int) (ret int, syndromeOK bool) {
	// Ports decodePrimaryMetadataPartII in decoder.c.
	part2 := make([]byte, spec.PrimaryMetadataPart2Length)
	colorNumber := 1 << (symbol.Meta.NC + 1)
	bitsPerModule := spec.Log2Int(colorNumber)

	bitCount := 0
	for bitCount < spec.PrimaryMetadataPart2Length {
		bits := DecodeModuleHD(matrix, symbol.Palette, colorNumber, normPalette, palThs, *x, *y)
		for i := 0; i < bitsPerModule && bitCount < spec.PrimaryMetadataPart2Length; i++ {
			part2[bitCount] = (bits >> (bitsPerModule - 1 - i)) & 1
			bitCount++
		}
		dataMap[(*y)*matrix.Width+(*x)] = 1
		(*moduleCount)++
		spec.NextMetadataModuleInPrimary(matrix.Height, matrix.Width, *moduleCount, x, y)
	}

	wc := 3
	if spec.PrimaryMetadataPart2Length > 36 {
		wc = 4
	}
	// The syndrome result is not enforced here either (see Part I).
	dec, syndromeOK := ecc.DecodeLDPCHardVariant(part2, wc, 0, symbol.WireVariant)
	if len(dec) == 0 {
		return MetadataFailed, false
	}

	const vLen, eLen = 10, spec.ErrorCorrectionBits
	v := 0
	for i := range vLen / 2 {
		v += int(dec[i]) << (vLen/2 - 1 - i)
	}
	symbol.Meta.SideVersion.X = v + 1
	v = 0
	for i := range vLen / 2 {
		v += int(dec[i+vLen/2]) << (vLen/2 - 1 - i)
	}
	symbol.Meta.SideVersion.Y = v + 1

	e := 0
	for i := range eLen / 2 {
		e += int(dec[vLen+i]) << (eLen/2 - 1 - i)
	}
	symbol.Meta.ECL.X = e + spec.MinColWeight
	e = 0
	for i := range eLen / 2 {
		e += int(dec[vLen+eLen/2+i]) << (eLen/2 - 1 - i)
	}
	symbol.Meta.ECL.Y = e + spec.MinRowWeight

	bi := vLen + eLen
	symbol.Meta.MaskType = int(dec[bi])<<2 + int(dec[bi+1])<<1 + int(dec[bi+2])
	symbol.Meta.DockedPosition = 0

	symbol.SideSize = image.Pt(spec.VersionToSize(symbol.Meta.SideVersion.X), spec.VersionToSize(symbol.Meta.SideVersion.Y))
	if matrix.Width != symbol.SideSize.X || matrix.Height != symbol.SideSize.Y {
		return core.Failure, syndromeOK
	}
	if symbol.Meta.ECL.X >= symbol.Meta.ECL.Y || symbol.Meta.ECL.Y > symbol.WireVariant.MaxRowWeight() {
		return MetadataFailed, syndromeOK
	}
	return core.Success, syndromeOK
}

// decodeSecondaryMetadata decodes a docked secondary symbol's metadata from the
// host data stream, returning the number of bits read or MetadataFailed.
func decodeSecondaryMetadata(symbol *core.DecodedSymbol, dockedPosition int, data []byte, offset int) int {
	// Ports decodeSlaveMetadata in decoder.c.
	symbol.SecondaryMeta[dockedPosition].NC = symbol.Meta.NC
	symbol.SecondaryMeta[dockedPosition].MaskType = symbol.Meta.MaskType
	symbol.SecondaryMeta[dockedPosition].DockedPosition = 0

	index := offset
	if index < 0 {
		return MetadataFailed
	}
	ss := data[index]
	index--
	if ss == 0 {
		symbol.SecondaryMeta[dockedPosition].SideVersion = symbol.Meta.SideVersion
	}
	if index < 0 {
		return MetadataFailed
	}
	se := data[index]
	index--
	if se == 0 {
		symbol.SecondaryMeta[dockedPosition].ECL = symbol.Meta.ECL
	}

	if ss == 1 {
		if index-4 < 0 {
			return MetadataFailed
		}
		v := 0
		for i := range 5 {
			v += int(data[index]) << (4 - i)
			index--
		}
		sideVersion := v + 1
		if dockedPosition == 2 || dockedPosition == 3 {
			symbol.SecondaryMeta[dockedPosition].SideVersion.Y = symbol.Meta.SideVersion.Y
			symbol.SecondaryMeta[dockedPosition].SideVersion.X = sideVersion
		} else {
			symbol.SecondaryMeta[dockedPosition].SideVersion.X = symbol.Meta.SideVersion.X
			symbol.SecondaryMeta[dockedPosition].SideVersion.Y = sideVersion
		}
	}
	if se == 1 {
		const half = spec.ErrorCorrectionBits / 2
		if index-(spec.ErrorCorrectionBits-1) < 0 {
			return MetadataFailed
		}
		e := 0
		for i := range half {
			e += int(data[index]) << (half - 1 - i)
			index--
		}
		symbol.SecondaryMeta[dockedPosition].ECL.X = e + spec.MinColWeight
		e = 0
		for i := range half {
			e += int(data[index]) << (half - 1 - i)
			index--
		}
		symbol.SecondaryMeta[dockedPosition].ECL.Y = e + spec.MinRowWeight
		if ecl := symbol.SecondaryMeta[dockedPosition].ECL; ecl.X >= ecl.Y || ecl.Y > symbol.WireVariant.MaxRowWeight() {
			return MetadataFailed
		}
	}
	return offset - index
}

// ModuleClassificationTrace records the actual hard classification of each
// data module. Reserved modules keep the unset value 255.
type ModuleClassificationTrace struct {
	Side           image.Point
	DataMap        []byte
	Colors         []byte
	ReusedEvidence bool
}

// readRawModuleData reads the color index of every data module in column-major
// order.
func readRawModuleData(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64) []byte {
	return readRawModuleDataTraced(matrix, symbol, dataMap, normPalette, palThs, nil)
}

func readRawModuleDataTraced(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64, trace *ModuleClassificationTrace) []byte {
	// Ports readRawModuleData in decoder.c.
	colorNumber := 1 << (symbol.Meta.NC + 1)
	data := make([]byte, 0, matrix.Width*matrix.Height)
	for j := 0; j < matrix.Width; j++ {
		for i := 0; i < matrix.Height; i++ {
			if dataMap[i*matrix.Width+j] == 0 {
				colorIndex := DecodeModuleHD(matrix, symbol.Palette, colorNumber, normPalette, palThs, j, i)
				data = append(data, colorIndex)
				if trace != nil {
					trace.Colors[i*matrix.Width+j] = colorIndex
				}
			}
		}
	}
	return data
}

// readModuleReliabilities reads the soft-decision per-bit reliabilities of every
// data module in the same column-major order as readRawModuleData, so the result
// aligns bit-for-bit with rawModuleData2RawData's output.
func readModuleReliabilities(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette []float64) []float64 {
	colorNumber := 1 << (symbol.Meta.NC + 1)
	rel := make([]float64, 0, matrix.Width*matrix.Height*(symbol.Meta.NC+1))
	for j := 0; j < matrix.Width; j++ {
		for i := 0; i < matrix.Height; i++ {
			if dataMap[i*matrix.Width+j] == 0 {
				rel = moduleReliabilities(matrix, colorNumber, symbol.Palette, normPalette, j, i, rel)
			}
		}
	}
	return rel
}

// rawModuleData2RawData expands per-module color indices into a one-bit-per-byte
// stream.
func rawModuleData2RawData(raw []byte, bitsPerModule int) []byte {
	// Ports rawModuleData2RawData in decoder.c.
	out := make([]byte, len(raw)*bitsPerModule)
	for i, m := range raw {
		for j := range bitsPerModule {
			out[i*bitsPerModule+j] = (m >> (bitsPerModule - 1 - j)) & 1
		}
	}
	return out
}

// rawModuleData2MaskedRawData applies the module mask while expanding color
// indices into one-bit-per-byte data. Unlike demaskSymbol it leaves the neutral
// classifications untouched so another irreducible wire interpretation can
// consume the same evidence.
func rawModuleData2MaskedRawData(raw, dataMap []byte, size image.Point, maskType, colorNumber, bitsPerModule int) []byte {
	out := make([]byte, len(raw)*bitsPerModule)
	module := 0
	for x := range size.X {
		for y := range size.Y {
			if dataMap[y*size.X+x] != 0 || module >= len(raw) {
				continue
			}
			value := raw[module] ^ byte(spec.MaskValue(maskType, x, y)%colorNumber)
			for bit := range bitsPerModule {
				out[module*bitsPerModule+bit] = (value >> (bitsPerModule - 1 - bit)) & 1
			}
			module++
		}
	}
	return out
}

// validSymbolStructure checks the format invariants payload correction relies
// on, before any parity-matrix work: the sampled matrix is a legal version
// size agreeing with the symbol's side size (the data-map layout indexes
// per-version tables), and the ECC parameters are a legal message-data pair.
// The metadata readers enforce these on their own paths; this guards the
// entry shared by primaries, secondaries and direct callers, so junk
// parameters never reach the LDPC matrix cache.
func validSymbolStructure(matrix *core.Bitmap, symbol *core.DecodedSymbol) bool {
	if matrix == nil || !spec.ValidSideSize(matrix.Width) || !spec.ValidSideSize(matrix.Height) {
		return false
	}
	if symbol.SideSize.X != matrix.Width || symbol.SideSize.Y != matrix.Height {
		return false
	}
	if nc := symbol.Meta.NC; nc < 0 || nc > 7 {
		return false
	} else if colorNumber := 1 << (nc + 1); len(symbol.Palette) < colorNumber*3*spec.PaletteCopies(colorNumber) {
		// The palette must carry every copy the declared colour mode reads,
		// or the classifiers index past it - a symbol whose metadata changed
		// after the palette was read is structurally inconsistent.
		return false
	}
	// This path's matrices cover the 6-bit field's codes, whatever the wire's
	// own bound admits.
	wc, wr := symbol.Meta.ECL.X, symbol.Meta.ECL.Y
	return wc >= spec.MinColWeight && wc < wr && wr <= min(symbol.WireVariant.MaxRowWeight(), spec.MaxRowWeight)
}

// DecodeSymbol reads, demasks, deinterleaves and error-corrects a symbol's data
// modules, storing the net payload in symbol.data.
func DecodeSymbol(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64, typ int) int {
	return decodeSymbol(matrix, symbol, dataMap, normPalette, palThs, typ, nil, nil)
}

// DecodeSymbolTraced is DecodeSymbol with the actual data-module hard
// classifications retained from the same execution.
func DecodeSymbolTraced(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64, typ int, trace *ModuleClassificationTrace) int {
	return decodeSymbol(matrix, symbol, dataMap, normPalette, palThs, typ, trace, nil)
}

func decodeSymbol(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette, palThs []float64, typ int, trace *ModuleClassificationTrace, cache *ModuleEvidenceCache) int {
	// Ports decodeSymbol in decoder.c.
	if trace != nil {
		*trace = ModuleClassificationTrace{}
	}
	if !validSymbolStructure(matrix, symbol) {
		return core.Failure
	}
	fillDataMap(dataMap, matrix.Width, matrix.Height, typ)
	if trace != nil {
		trace.Side = image.Pt(matrix.Width, matrix.Height)
		trace.DataMap = append([]byte(nil), dataMap...)
		trace.Colors = make([]byte, matrix.Width*matrix.Height)
		for i := range trace.Colors {
			trace.Colors[i] = 255
		}
	}

	evidence := cache.find(matrix, symbol, dataMap, typ)
	var rawModuleData []byte
	if evidence != nil {
		rawModuleData = evidence.rawModules
		populateReusedClassificationTrace(trace, dataMap, matrix.Width, matrix.Height, rawModuleData)
	} else {
		rawModuleData = readRawModuleDataTraced(matrix, symbol, dataMap, normPalette, palThs, trace)
		evidence = cache.add(matrix, symbol, dataMap, typ, rawModuleData)
	}
	colorNumber := 1 << (symbol.Meta.NC + 1)
	var rawData []byte
	if cache == nil {
		demaskSymbol(rawModuleData, dataMap, symbol.SideSize, symbol.Meta.MaskType, colorNumber)
		rawData = rawModuleData2RawData(rawModuleData, symbol.Meta.NC+1)
	} else {
		rawData = rawModuleData2MaskedRawData(rawModuleData, dataMap, symbol.SideSize,
			symbol.Meta.MaskType, colorNumber, symbol.Meta.NC+1)
	}

	wc := symbol.Meta.ECL.X
	wr := symbol.Meta.ECL.Y
	Pg := (len(rawData) / wr) * wr
	Pn := Pg * (wr - wc) / wr
	if Pg == 0 {
		// A symbol whose data modules cannot fill one code block has no
		// payload to correct.
		return core.Failure
	}

	rawData = rawData[:Pg] // drop padding bits
	ecc.DeinterleaveVariant(rawData, symbol.WireVariant)

	// A nonzero post-correction syndrome means the bit-flipping corrector gave
	// up: the stream is garbage of the right length, and parsing it can return
	// err=nil with a corrupted payload.
	dec, eccOK := ecc.DecodeLDPCHardVariant(rawData, wc, wr, symbol.WireVariant)
	if !eccOK || len(dec) != Pn {
		// Hard decoding failed. Retry with soft decoding: the classification
		// margins give belief propagation per-bit confidences that recover
		// colour confusions (from misregistration, ink spread) the hard
		// decoder cannot. A clean capture decodes hard and never reaches here,
		// so the clean path stays byte-identical.
		if soft := decodeSymbolSoft(matrix, symbol, dataMap, normPalette, rawData, wc, wr, Pn, evidence); soft != nil {
			return decodeSymbolStream(soft, symbol, typ)
		}
		return core.Failure
	}
	return decodeSymbolStream(dec, symbol, typ)
}

// correctPayloadOnDevice runs the whole chain between the sampled grid and the
// corrected message where the grid already is, and reports whether it answered.
//
// The device owns both hard correction and its soft-decision retry. An error is
// a decline that lets the host answer an unsupported shape; a false syndrome is
// an answered failure and must not materialize the grid to repeat
// classification, deinterleaving and correction on the host. A traced read
// still declines because its report describes per-module classifications that
// only the host chain produces.
func (obs *PrimaryObservation) correctPayloadOnDevice() (int, bool) {
	if obs == nil || obs.device == nil || obs.trace != nil {
		return core.Failure, false
	}
	if !validSymbolStructure(obs.Matrix, obs.Symbol) {
		return core.Failure, false
	}
	// The reserved map the device derives covers geometry and the metadata
	// walk; the host's is the same two contributions, so the two agree on which
	// modules carry payload and therefore on the order the codeword is built
	// in. Only the count is needed here, and reserving is idempotent, so the
	// map is completed exactly as the host chain would complete it.
	fillDataMap(obs.dataMap, obs.Matrix.Width, obs.Matrix.Height, 0)
	dataModules := 0
	for _, reserved := range obs.dataMap {
		if reserved == 0 {
			dataModules++
		}
	}
	dec, ok, err := obs.device.CorrectSymbolPayload(core.PayloadRequest{
		Matrix:                       obs.Matrix,
		Symbol:                       obs.Symbol,
		MetadataModules:              obs.metaModules,
		DataModules:                  dataModules,
		RequireFixedPatternAgreement: obs.deviceFixedAdmissionPending,
		NormalizedPalette:            obs.normPalette,
		PaletteThresholds:            obs.palThs,
	})
	if err != nil {
		if obs.deviceFixedAdmissionPending {
			obs.deviceFixedAdmissionPending = false
			agree, checked := obs.FixedPatternAgreement()
			if !core.FixedPatternsAdmitted(uint64(agree), uint64(checked)) {
				return core.Failure, true
			}
		}
		return core.Failure, false
	}
	obs.deviceFixedAdmissionPending = false
	if !ok || len(dec) == 0 {
		return core.Failure, true
	}
	return decodeSymbolStream(dec, obs.Symbol, 0), true
}

// decodeSymbolSoft re-decodes the data modules with soft-decision LDPC, reusing
// the deinterleaved hard bits as belief propagation's starting point and the
// classification margins as its per-bit reliabilities. It returns the net data
// stream, or nil when soft decoding also fails.
func decodeSymbolSoft(matrix *core.Bitmap, symbol *core.DecodedSymbol, dataMap []byte, normPalette []float64, hard []byte, wc, wr, Pn int, evidence *moduleEvidence) []byte {
	base := []float64(nil)
	if evidence != nil {
		base = evidence.reliabilities
	}
	if base == nil {
		base = readModuleReliabilities(matrix, symbol, dataMap, normPalette)
		if evidence != nil {
			evidence.reliabilities = base
		}
	}
	if len(base) < len(hard) {
		return nil
	}
	rel := base[:len(hard)] // drop padding bits, matching hard's Pg length
	if evidence != nil {
		rel = ecc.DeinterleaveFloatCopyVariant(rel, symbol.WireVariant)
	} else {
		ecc.DeinterleaveFloatVariant(rel, symbol.WireVariant)
	}
	dec, ok := ecc.DecodeLDPCSoftVariant(rel, hard, wc, wr, symbol.WireVariant)
	if !ok || len(dec) != Pn {
		return nil
	}
	return dec
}

func populateReusedClassificationTrace(trace *ModuleClassificationTrace, dataMap []byte, width, height int, rawModules []byte) {
	if trace == nil {
		return
	}
	trace.ReusedEvidence = true
	module := 0
	for x := range width {
		for y := range height {
			if dataMap[y*width+x] != 0 || module >= len(rawModules) {
				continue
			}
			trace.Colors[y*width+x] = rawModules[module]
			module++
		}
	}
}

// decodeSymbolStream parses the error-corrected data stream's in-stream
// metadata (the docked-position field and any docked secondaries' metadata)
// and stores the net payload in symbol.data.
//
// The hard LDPC decode is best-effort, so the stream can be garbage that kept
// the right length: a stream with no set start flag, too few bits for the
// docked-position field, or unparseable secondary metadata is such garbage,
// not a valid symbol stream. All three cases return Failure - a failed
// decode, not a fatal condition - so the caller's alignment-pattern resample
// still gets its chance. (The C reference scans for the start flag unbounded,
// undefined behaviour on an all-zero stream, and propagates a fatal status on
// unparseable secondary metadata, forfeiting that retry.)
func decodeSymbolStream(dec []byte, symbol *core.DecodedSymbol, typ int) int {
	// Locate the start flag (last set bit) of the in-stream metadata.
	metaOffset := len(dec) - 1
	for metaOffset >= 0 && dec[metaOffset] == 0 {
		metaOffset--
	}
	metaOffset-- // skip the flag bit

	symbol.Meta.DockedPosition = 0
	for i := range 4 {
		if typ == 1 && i == symbol.HostPosition {
			continue
		}
		if metaOffset < 0 {
			return core.Failure
		}
		symbol.Meta.DockedPosition += int(dec[metaOffset]) << (3 - i)
		metaOffset--
	}
	for i := range 4 {
		if symbol.Meta.DockedPosition&(0x08>>i) != 0 {
			readBitLength := decodeSecondaryMetadata(symbol, i, dec, metaOffset)
			if readBitLength == MetadataFailed {
				return core.Failure
			}
			metaOffset -= readBitLength
		}
	}

	netDataLength := metaOffset + 1
	symbol.Data = make([]byte, netDataLength)
	copy(symbol.Data, dec[:netDataLength])
	return core.Success
}

// DecodePrimary decodes a primary symbol from its sampled matrix: the
// metadata observation followed immediately by payload correction.
func DecodePrimary(matrix *core.Bitmap, symbol *core.DecodedSymbol) int {
	// Ports decodePrimary in decoder.c.
	obs, ret := ObservePrimary(matrix, symbol)
	if ret != core.Success {
		return ret
	}
	return obs.CorrectPayload()
}
