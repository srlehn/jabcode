package ecc

import (
	"sync"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// PartICodewords is the primary metadata Part I codeword of every colour mode
// under variant, indexed by NC, with codeword bit i packed at bit i. Part I has
// only eight messages, so a reader can compare a received word against every
// codeword a variant allows instead of trusting bit-flipping alone; the host
// and the device both take the table from here. ok is false for the BSI and
// pre-v2.0 C variants, whose primary metadata is not this code.
func PartICodewords(variant wire.Variant) (table [8]uint32, ok bool) {
	switch variant {
	case wire.ISO23634, wire.ISOHighColor, wire.CurrentC:
	default:
		return table, false
	}
	partICodewordsOnce.Do(func() {
		for _, v := range []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC} {
			partICodewordTables[v] = buildPartICodewords(v)
		}
	})
	return partICodewordTables[variant], true
}

var (
	partICodewordsOnce  sync.Once
	partICodewordTables [wire.PreV2C + 1][8]uint32
)

func buildPartICodewords(variant wire.Variant) [8]uint32 {
	const net = spec.PrimaryMetadataPart1Length / 2
	var table [8]uint32
	for nc := range table {
		msg := make([]byte, net)
		for i := range net {
			msg[i] = byte(nc>>(net-1-i)) & 1
		}
		for i, bit := range EncodeLDPCVariant(msg, 2, -1, variant) {
			table[nc] |= uint32(bit&1) << i
		}
	}
	return table
}
