package ecc

import "github.com/srlehn/jabcode/internal/wire"

// MetadataUnitWords returns the codewords of the one-bit messages of a metadata
// part with net message bits, the part's first bit in the top bit. The code is
// linear, so the codeword of any message is the XOR of its set bits' words.
func MetadataUnitWords(net int, variant wire.Variant) []uint64 {
	words := make([]uint64, net)
	message := make([]byte, net)
	for i := range words {
		message[i] = 1
		for at, bit := range EncodeLDPCVariant(message, 2, -1, variant) {
			words[i] |= uint64(bit) << (63 - at)
		}
		message[i] = 0
	}
	return words
}
