package ecc

import (
	"encoding/binary"
	"math/bits"
	"slices"
	"testing"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// oneModuleHarm decodes every error one misread module can put into a codeword
// and counts the errors the single-error repair turns from a failed block into
// an accepted wrong word. A misread module changes any nonempty subset of the
// bits it carries. module lists, per module, the codeword positions of its
// bits. The decoder is syndrome-driven, so an error decodes on the all-zero
// codeword exactly as on any other.
func oneModuleHarm(length, wc, wr int, variant wire.Variant, modules [][]int) (harm int) {
	for _, positions := range modules {
		for mask := 1; mask < 1<<len(positions); mask++ {
			if harmful(length, wc, wr, variant, positions, mask) {
				harm++
			}
		}
	}
	return harm
}

func harmful(length, wc, wr int, variant wire.Variant, positions []int, mask int) bool {
	e := make([]byte, length)
	for i, at := range positions {
		e[at] = byte(mask >> i & 1)
	}
	if _, ok := DecodeLDPCHardVariant(e, wc, wr, variant, false); ok {
		return false
	}
	dec, ok := DecodeLDPCHardVariant(e, wc, wr, variant, true)
	return ok && slices.Contains(dec, 1)
}

// streamModules places a metadata part of gross bits, starting offset bits
// into a stream of w-bit modules, into the modules it shares.
func streamModules(gross, offset, w int) [][]int {
	var modules [][]int
	for first := offset / w * w; first < offset+gross; first += w {
		var positions []int
		for b := max(first, offset); b < min(first+w, offset+gross); b++ {
			positions = append(positions, b-offset)
		}
		modules = append(modules, positions)
	}
	return modules
}

// TestMetadataRepairOneModuleHarm holds MetadataRepair to the error a capture
// makes, one misread module, on every metadata part a reader decodes: where it
// permits the repair, no such error becomes an accepted wrong word, and every
// part it withholds the repair from, ISO-family and current-C Part I aside,
// has such an error.
func TestMetadataRepairOneModuleHarm(t *testing.T) {
	type part struct {
		variant   wire.Variant
		secondary bool
		index     int
		gross     int
		offset    int
		colors    int
		wc, wr    int
	}
	var parts []part
	for _, variant := range []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC} {
		for _, colors := range variant.ColorModes() {
			parts = append(parts, part{variant, false, 1, spec.PrimaryMetadataPart2Length, 0, colors, 4, 0})
		}
	}
	for _, colors := range wire.PreV2C.ColorModes() {
		parts = append(parts,
			part{wire.PreV2C, false, 0, 6, 0, 2, 3, 0},
			part{wire.PreV2C, false, 1, 12, 0, colors, 3, 0})
		for _, versionLength := range []int{2, 3, 4, 6, 8, 10} {
			gross := versionLength*2 + 12
			wc := 3
			if gross > 36 {
				wc = 4
			}
			parts = append(parts, part{wire.PreV2C, false, 2, gross, 12, colors, wc, 0})
		}
	}
	for _, colors := range []int{2, 4, 8} {
		parts = append(parts,
			part{wire.BSI, false, 0, 6, 0, 2, 2, -1},
			part{wire.BSI, false, 1, 14, 0, colors, 2, -1},
			part{wire.BSI, true, 0, 6, 0, colors, 2, -1})
		for vf := range 4 {
			for _, versionLength := range []int{max(vf+1, 2), vf*2 + 4} {
				for _, docked := range []int{0, 4} {
					gross := (versionLength + vf*2 + 10 + docked) * 2
					parts = append(parts, part{wire.BSI, false, 2, gross, 14, colors, 2, -1})
				}
			}
		}
		// A secondary's part 2 carries five version bits, three position bits,
		// both or neither, and part 3 follows it in the same module stream.
		for _, part2 := range []int{0, 3, 5, 8} {
			if part2 != 0 {
				parts = append(parts, part{wire.BSI, true, 1, part2 * 2, 6, colors, 2, -1})
			}
			for _, ecl := range []int{10, 12, 14, 16} {
				parts = append(parts, part{wire.BSI, true, 2, ecl * 2, 6 + part2*2, colors, 2, -1})
			}
		}
	}

	type withheld struct {
		variant   wire.Variant
		secondary bool
		index     int
	}
	withheldHarm := map[withheld]int{}
	for _, p := range parts {
		w := bits.TrailingZeros(uint(p.colors))
		harm := oneModuleHarm(p.gross, p.wc, p.wr, p.variant, streamModules(p.gross, p.offset, w))
		if MetadataRepair(p.variant, p.secondary, p.index, p.gross, p.colors) {
			if harm != 0 {
				t.Errorf("%s secondary=%t part %d, %d bits at %d colours: the repair is permitted, "+
					"and %d one-module errors become a wrong word", p.variant, p.secondary, p.index,
					p.gross, p.colors, harm)
			}
			continue
		}
		withheldHarm[withheld{p.variant, p.secondary, p.index}] += harm
	}
	for k, harm := range withheldHarm {
		if harm == 0 {
			t.Errorf("%s secondary=%t part %d: the repair is withheld, but no one-module error "+
				"becomes a wrong word with it", k.variant, k.secondary, k.index)
		}
	}
}

// TestPayloadRepairOneModuleHarm holds the payload's permitted repair to the
// same error: a module's bits land in sub-blocks through the deinterleaving
// permutation, and a block carrying two or more of them is the only place the
// repair could accept a wrong word. Two lengths per code, one and two
// sub-blocks, sample the shapes; the repair can act only on an error whose
// syndrome equals exactly one column's, so only those are decoded.
func TestPayloadRepairOneModuleHarm(t *testing.T) {
	for _, variant := range []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC, wire.BSI, wire.PreV2C} {
		for level, weights := range spec.ECCWeights {
			wc, wr := weights[0], weights[1]
			if wr > variant.MaxRowWeight() {
				continue
			}
			for _, target := range []int{700, 1400} {
				pg := target / wr * wr
				for _, colors := range variant.ColorModes() {
					w := bits.TrailingZeros(uint(colors))
					if harm := payloadOneModuleHarm(variant, wc, wr, pg, w); harm != 0 {
						t.Errorf("%s level %d, %d bits at %d colours: %d one-module errors become a wrong word",
							variant, level, pg, colors, harm)
					}
				}
			}
		}
	}
}

func payloadOneModuleHarm(variant wire.Variant, wc, wr, pg, w int) (harm int) {
	layout := HardBlockSplit(pg, wc, wr)
	perm := DeinterleavePermutation(pg, variant)
	type block struct {
		start, length int
		syndromes     [][]uint64
		unique        map[string]bool
	}
	shapeOf := func(start, length int) *block {
		_, rank, idx := systematicParityCheckIndexedVariant(layout.WC, wr, length, variant)
		b := &block{start: start, length: length, syndromes: make([][]uint64, length), unique: map[string]bool{}}
		seen := map[string]int{}
		for c := range length {
			b.syndromes[c] = make([]uint64, (rank+63)/64)
			for _, r := range idx.colRows[c] {
				if int(r) < rank {
					b.syndromes[c][r/64] ^= 1 << (r % 64)
				}
			}
			seen[syndromeKey(b.syndromes[c])]++
		}
		for key, n := range seen {
			b.unique[key] = n == 1
		}
		return b
	}
	blocks := make([]*block, layout.Blocks)
	for i := range blocks {
		length := layout.GrossSub
		if i == layout.trailingBlocks {
			length = pg - i*layout.GrossSub
		}
		if i == 0 || length != blocks[i-1].length {
			blocks[i] = shapeOf(i*layout.GrossSub, length)
		} else {
			shared := *blocks[i-1]
			shared.start = i * layout.GrossSub
			blocks[i] = &shared
		}
	}
	for first := 0; first < pg; first += w {
		byBlock := map[*block][]int{}
		for i := first; i < min(first+w, pg); i++ {
			// An even split leaves the bits past its last block undecoded.
			at := int(perm[i])
			if b := blocks[min(at/layout.GrossSub, len(blocks)-1)]; at < b.start+b.length {
				byBlock[b] = append(byBlock[b], at)
			}
		}
		for b, positions := range byBlock {
			for mask := 1; mask < 1<<len(positions); mask++ {
				if bits.OnesCount(uint(mask)) < 2 {
					continue
				}
				syndrome := make([]uint64, len(b.syndromes[0]))
				for i, at := range positions {
					if mask>>i&1 == 1 {
						for j, word := range b.syndromes[at-b.start] {
							syndrome[j] ^= word
						}
					}
				}
				if !b.unique[syndromeKey(syndrome)] {
					continue
				}
				if harmful(pg, wc, wr, variant, positions, mask) {
					harm++
				}
			}
		}
	}
	return harm
}

func syndromeKey(words []uint64) string {
	key := make([]byte, 8*len(words))
	for i, word := range words {
		binary.LittleEndian.PutUint64(key[8*i:], word)
	}
	return string(key)
}
