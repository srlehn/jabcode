// Package ldpccatalog carries the precomputed pivot transcripts of every
// message parity-check code the decoder can select.
//
// Building a decoder parity-check matrix is a Gallager construction followed by
// a systematic reduction. The construction is cheap and the reduction is not,
// yet the reduction discovers only one number per parity row: the column that
// row pivots at. Everything after it - the rank, the dependent rows, the column
// arrangement and both kinds of column swap - is a deterministic function of
// that sequence. So the sequence is precomputed here and the reduction is
// deleted from the decode path rather than made faster.
//
// The catalog covers the complete legal key space rather than a reachable
// subset. A capacity is always a multiple of the row weight and never exceeds
// MaxCapacity, which bounds the space at a size worth storing outright; total
// coverage then discharges the completeness question by construction instead of
// by an enumeration that would have to be re-proved whenever a symbol shape
// changes.
//
// Production embeds the checked-in artifacts because constructing one on first
// decode takes seconds; the test-only jabcatalog_runtime build proves the
// generator carries the same bytes without putting that startup cost in
// user-facing builds.
package ldpccatalog

import (
	"encoding/binary"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// The bounds of a selectable message code. A parity-check matrix outside them
// is refused before it reaches the catalog, so a missing slot is a defect and
// never an ordinary outcome.
const (
	// MinColWeight and MaxRowWeight bound the codes the catalog covers: every
	// code a 6-bit E field can state. BSI readers accept larger row weights,
	// which the catalog does not cover.
	MinColWeight = spec.MinColWeight
	MinRowWeight = spec.MinRowWeight
	MaxRowWeight = spec.MaxRowWeight

	// MaxSubBlocks is how many sub-blocks the longest codeword splits into.
	MaxSubBlocks = spec.MaxCodewordBits/ecc.SubBlockLimit + 1

	// MaxCapacity is the longest sub-block a correction may hold. A uniform
	// block stays under ecc.SubBlockLimit; the trailing block of the longest
	// codeword also absorbs what each other block gives up to the row-weight
	// rounding and the split's division, at most MaxRowWeight bits.
	MaxCapacity = ecc.SubBlockLimit - 1 + (MaxSubBlocks-1)*MaxRowWeight
)

// PivotNone marks a dependent parity row inside a transcript. It is the
// largest value of the PivotBits-wide field a real pivot column shares, which
// no column below MaxCapacity may reach.
//
// SweepNone is how ecc.PivotSweep spells the same thing. The two differ because
// the sweep is not bounded by the catalog's pivot field, and Pivots translates
// between them rather than narrowing the sweep's sentinel.
const (
	pivotFieldMask = 1<<PivotBits - 1
	PivotNone      = pivotFieldMask
	SweepNone      = 0xFFFF
)

// A capacity whose last column reached PivotNone would read back as a
// dependent row; the build fails before that can happen.
const _ uint = PivotNone - MaxCapacity

// The layout the device reads: each generator's header words and the packing
// width of its record area, and the combined prefix of magic, format and one
// base word per generator.
const (
	Magic       = 0x4A424C50 // "JBLP"
	FormatMajor = 1

	HeaderWords = 4
	PivotBits   = 12

	Generators  = int(GeneratorLCG) + 1
	PrefixWords = 2 + Generators
)

// Slot numbers a key within one generator's directory. Keys are dense by
// construction - every multiple of wr up to MaxCapacity is legal for every
// admissible column weight - so the directory is a perfect hash with no
// probing, no collision handling and no stored key to compare against.
//
// The device computes the same number from the payload shape it already holds,
// which is why the arithmetic is kept trivial.
func Slot(wc, wr, capacity int) (int, bool) {
	if wr < MinRowWeight || wr > MaxRowWeight || wc < MinColWeight || wc >= wr {
		return 0, false
	}
	if capacity <= 0 || capacity > MaxCapacity || capacity%wr != 0 {
		return 0, false
	}
	return rowWeightBase(wr) + (wc-MinColWeight)*capacityCount(wr) + capacity/wr - 1, true
}

// capacityCount is how many capacities one row weight admits.
func capacityCount(wr int) int { return MaxCapacity / wr }

// rowWeightBase is where one row weight's block of slots starts.
func rowWeightBase(wr int) int {
	base := 0
	for w := MinRowWeight; w < wr; w++ {
		base += (w - MinColWeight) * capacityCount(w)
	}
	return base
}

// SlotCount is the size of one generator's directory.
func SlotCount() int { return rowWeightBase(MaxRowWeight + 1) }

// StoredRows is how many pivots a key contributes to the record area. The
// leading Gallager block is omitted because ecc.LeadingPivot already gives it.
func StoredRows(wc, wr, capacity int) int { return (wc - 1) * (capacity / wr) }

// Generator names the pseudo-random column permutation a wire variant builds
// its Gallager copies with. The two families need separate catalogs because a
// permutation change moves every pivot.
type Generator uint8

const (
	// GeneratorISO is the ISO/IEC 23634 permutation.
	GeneratorISO Generator = 0
	// GeneratorLCG is the C-family 64-bit permutation.
	GeneratorLCG Generator = 1
)

// GeneratorOf reports which catalog a wire variant reads.
func GeneratorOf(variant wire.Variant) Generator {
	if variant.UsesISO23634Base() {
		return GeneratorISO
	}
	return GeneratorLCG
}

// Variant returns a wire variant that builds its codes with g, for a consumer
// that has a generator and needs to call the matrix builder.
func (g Generator) Variant() wire.Variant {
	if g == GeneratorISO {
		return wire.ISO23634
	}
	return wire.CurrentC
}

// Blob is one generator's catalog as the device receives it: a little-endian
// u32 stream of the header, the directory and the packed record area. Returns
// nil when the build does not compile that generator's wire family.
func Blob(g Generator) []byte { return blob(g) }

// blob is the compiled-in catalog, or the generated catalog in the test-only
// runtime build.
func blob(g Generator) []byte { return catalogBytes(g) }

// Combined is every compiled catalog behind one prefix, as the device receives
// it: magic, format, then one base word per generator giving the word offset of
// that generator's catalog, or zero where the build does not carry it. The
// device buffer is the concatenation of the returned segments. The catalogs are
// returned as compiled in rather than assembled, so an upload reads them in
// place instead of through a host copy.
//
// One buffer rather than one per generator is what lets the device select a
// generator by indexing rather than by binding a second resource, and it is what
// lets the whole catalog ride a single device allocation.
func Combined() [][]byte {
	prefix := make([]byte, PrefixWords*4)
	binary.LittleEndian.PutUint32(prefix[0:], Magic)
	binary.LittleEndian.PutUint32(prefix[4:], FormatMajor)
	segments := [][]byte{prefix}
	at := len(prefix)
	for g := range Generator(Generators) {
		part := blob(g)
		if len(part) == 0 || !Wellformed(g) {
			continue
		}
		binary.LittleEndian.PutUint32(prefix[(2+int(g))*4:], uint32(at/4))
		segments = append(segments, part)
		at += len(part)
	}
	return segments
}

// Wellformed reports whether a catalog is present and its header describes the
// directory and record area this build expects. It is what a consumer checks
// before uploading, so a catalog regenerated under a changed format is caught
// at the boundary rather than as a wrong parity matrix.
func Wellformed(g Generator) bool {
	data := blob(g)
	if len(data) < HeaderWords*4 ||
		binary.LittleEndian.Uint32(data[0:]) != Magic ||
		binary.LittleEndian.Uint32(data[4:]) != FormatMajor ||
		int(binary.LittleEndian.Uint32(data[8:])) != SlotCount() {
		return false
	}
	pivots := binary.LittleEndian.Uint32(data[12:])
	want := recordBase(data) + int((uint64(pivots)*PivotBits+31)/32)*4
	return len(data) == want
}

// pivotStart reads the record-area index where a slot's transcript begins.
func pivotStart(data []byte, slot int) uint32 {
	return binary.LittleEndian.Uint32(data[(HeaderWords+slot)*4:])
}

// recordBase is the byte offset of the packed record area.
func recordBase(data []byte) int {
	return (HeaderWords + int(binary.LittleEndian.Uint32(data[2*4:]))) * 4
}

// pivotAt reads one PivotBits-wide field from the packed record area. The
// stream is filled least-significant bits first, so a field that straddles a
// word boundary continues in the low bits of the next one.
func pivotAt(data []byte, base int, index uint32) uint16 {
	bit := uint64(index) * PivotBits
	at := base + int(bit/32)*4
	value := uint64(binary.LittleEndian.Uint32(data[at:])) >> (bit % 32)
	if bit%32 > 32-PivotBits {
		value |= uint64(binary.LittleEndian.Uint32(data[at+4:])) << (32 - bit%32)
	}
	return uint16(value & pivotFieldMask)
}

// Pivots reconstructs one code's full pivot sequence, leading block included,
// in the form ecc.PivotSweep would have returned. It is the host mirror of what
// the device reconstruction does, and exists so the catalog can be checked
// against the builder it replaces.
func Pivots(g Generator, wc, wr, capacity int) ([]uint16, bool) {
	data := blob(g)
	slot, ok := Slot(wc, wr, capacity)
	if !ok || len(data) == 0 {
		return nil, false
	}
	blockRows := capacity / wr
	pivots := make([]uint16, blockRows*wc)
	for i := range blockRows {
		pivots[i] = uint16(i * wr)
	}
	base, start := recordBase(data), pivotStart(data, slot)
	for i := blockRows; i < len(pivots); i++ {
		value := pivotAt(data, base, start+uint32(i-blockRows))
		if value == PivotNone {
			pivots[i] = SweepNone
			continue
		}
		pivots[i] = value
	}
	return pivots, true
}
