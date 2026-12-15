package decode

import (
	"image"
	"math"
	"math/bits"
	"slices"
	"sync"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// Part II is a handful of modules whose code repairs little more than one
// misread one, while the payload behind it survives many. Deciding all of its
// modules at once closes that gap: a message is compared as a whole, as the
// colours its codeword prints, so a module that leans slightly to the wrong
// colour is outvoted by the others. metadata_finish.wgsl takes the same decision.

const (
	partIINetBits     = spec.PrimaryMetadataPart2Length / 2
	partIIVersionBits = 10
	partIIFieldBits   = partIINetBits - partIIVersionBits

	// partIITableBits bounds the index of one cost table.
	partIITableBits = 8
)

// partIIWords holds the codewords of one wire's Part II messages split into
// their version half and their ECC and mask half, the illegal ECC pairs left
// out. XORing one of each gives a message's codeword.
type partIIWords struct {
	version [1 << partIIVersionBits]uint64
	fields  []partIIFields
}

type partIIFields struct {
	message uint32
	word    uint64
}

var partIIWordsOf = func() func(wire.Variant) *partIIWords {
	var cache sync.Map
	return func(variant wire.Variant) *partIIWords {
		if words, ok := cache.Load(variant); ok {
			return words.(*partIIWords)
		}
		unit := ecc.MetadataUnitWords(partIINetBits, variant)
		sum := func(message uint32) (word uint64) {
			for ; message != 0; message &= message - 1 {
				word ^= unit[partIINetBits-1-bits.TrailingZeros32(message)]
			}
			return word
		}
		words := &partIIWords{}
		for v := range words.version {
			words.version[v] = sum(uint32(v) << partIIFieldBits)
		}
		for message := range uint32(1 << partIIFieldBits) {
			if _, ecl, _ := partIIMessageFields(message); ecl.X < ecl.Y && ecl.Y <= variant.MaxRowWeight() {
				words.fields = append(words.fields, partIIFields{message, sum(message)})
			}
		}
		cached, _ := cache.LoadOrStore(variant, words)
		return cached.(*partIIWords)
	}
}()

// partIIMessageFields splits a Part II message, its first bit the highest, into
// the side versions, the ECC weights and the mask reference.
func partIIMessageFields(message uint32) (version, ecl image.Point, mask int) {
	const half = spec.ErrorCorrectionBits / 2
	take := func(width int) int {
		v := message >> (partIINetBits - width)
		message = message << width & (1<<partIINetBits - 1)
		return int(v)
	}
	version.X = take(partIIVersionBits/2) + 1
	version.Y = take(partIIVersionBits/2) + 1
	ecl.X = take(half) + spec.MinColWeight
	ecl.Y = take(half) + spec.MinRowWeight
	return version, ecl, take(3)
}

// The codeword repeats its message behind the parity bits, so these are the bits
// the version alone decides and those, with the unused end of the word, that the
// other fields do.
const (
	partIIVersionMask = uint64(1<<partIIVersionBits-1) << (64 - partIINetBits - partIIVersionBits)
	partIIFieldMask   = uint64(1)<<(64-partIINetBits-partIIVersionBits) - 1
)

// partIICosts sums the costs of neighbouring Part II modules for every way they
// can be printed, indexed by the codeword bits from shift up.
type partIICosts struct {
	sums  []uint32
	shift int
}

func (table partIICosts) index(word uint64) uint64 {
	return word >> table.shift & uint64(len(table.sums)-1)
}

// least returns, for every index, the cheapest sum that agrees with it on the
// known bits of the codeword.
func (table partIICosts) least(known uint64) []uint32 {
	mask := table.index(known)
	least := slices.Repeat([]uint32{math.MaxUint32}, len(table.sums))
	for at, sum := range table.sums {
		least[uint64(at)&mask] = min(least[uint64(at)&mask], sum)
	}
	for at := range least {
		least[at] = least[uint64(at)&mask]
	}
	return least
}

// partIICostTables costs the sampled modules against the palette copies they
// are read by, as squared distances in absolute RGB, and sets the cost a
// message has to stay below.
func partIICostTables(matrix *core.Bitmap, symbol *core.DecodedSymbol, modules []image.Point) (tables []partIICosts, limit uint32) {
	colorNumber := 1 << (symbol.Meta.NC + 1)
	bitsPerModule := spec.Log2Int(colorNumber)
	perTable := max(partIITableBits/bitsPerModule, 1)
	obs := &PrimaryObservation{Matrix: matrix, Symbol: symbol}
	var costs []float64
	for i, at := range modules {
		costs = obs.ModuleCosts(at.X, at.Y, costs[:0])
		// The part ends inside its last module, whose low bits carry nothing:
		// any colour that agrees on the others will do.
		if padding := (i+1)*bitsPerModule - spec.PrimaryMetadataPart2Length; padding > 0 {
			for c := range costs {
				if low := c & (1<<padding - 1); low != 0 {
					costs[c-low] = min(costs[c-low], costs[c])
				}
			}
		}
		if i%perTable == 0 {
			tables = append(tables, partIICosts{sums: []uint32{0}})
		}
		table := &tables[len(tables)-1]
		longer := make([]uint32, 0, len(table.sums)*colorNumber)
		for _, sum := range table.sums {
			for _, cost := range costs {
				longer = append(longer, sum+uint32(cost))
			}
		}
		table.sums, table.shift = longer, 64-(i+1)*bitsPerModule
		for _, cost := range costs {
			limit += uint32(cost)
		}
	}
	return tables, limit / uint32(core.PartIIRandomShare*colorNumber)
}

// closestPartII finds the legal Part II message whose printed colours lie
// closest to the sampled modules, the lower message of two that lie equally
// close. found is false when none comes below the limit. clear reports that the
// runner-up, or else the limit, lies at least twice as far: the noise is
// unknown, and this ratio measures the decision without it.
func closestPartII(matrix *core.Bitmap, symbol *core.DecodedSymbol, modules []image.Point) (message uint32, clear, found bool) {
	tables, limit := partIICostTables(matrix, symbol, modules)
	words := partIIWordsOf(symbol.WireVariant)
	best, second := limit, limit
	// No message costs less than its version's least cost, which leaves the
	// other bits open, plus what its other fields add in the modules they fill
	// alone.
	var versionLeast [len(words.version)]uint32
	fieldsAdd := make([]uint32, len(words.fields))
	for _, table := range tables {
		least := table.least(partIIVersionMask)
		for v, version := range words.version {
			versionLeast[v] += least[table.index(version)]
		}
		if table.index(partIIFieldMask) == uint64(len(table.sums)-1) {
			for f, fields := range words.fields {
				fieldsAdd[f] += table.sums[table.index(fields.word)] - least[0]
			}
		}
	}

	// horizon is the cost beyond which a message changes nothing: past twice
	// the best it cannot blur a clear decision, and a blurred one only a better
	// message can still change.
	horizon := limit
	search := func(v int) {
	fields:
		for f, fields := range words.fields {
			if versionLeast[v]+fieldsAdd[f] > horizon {
				continue
			}
			word := words.version[v] ^ fields.word
			cost := uint32(0)
			for i := range tables {
				if cost += tables[i].sums[tables[i].index(word)]; cost > horizon {
					continue fields
				}
			}
			candidate := uint32(v)<<partIIFieldBits | fields.message
			switch {
			case cost < best || cost == best && candidate < message:
				best, second, message = cost, best, candidate
			case cost < second:
				second = cost
			}
			if horizon = best; second >= 2*best {
				horizon = 2 * best
			}
		}
	}
	// The version that can be cheapest goes first, as a good message found early
	// rules out most of the others.
	first := 0
	for v, least := range versionLeast {
		if least < versionLeast[first] {
			first = v
		}
	}
	search(first)
	for v, least := range versionLeast {
		if v != first && least <= horizon {
			search(v)
		}
	}
	return message, second >= 2*best && second > best, best < limit
}
