//go:build jabcode_bsi || jabcode_legacy

package read

import (
	"bytes"
	"errors"
	"image"
	"maps"
	"slices"
	"testing"

	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/wire"
)

// coveredLook is a frame of a docked code with one symbol covered, and the
// positions of the symbols still in view.
type coveredLook struct {
	frame  image.Image
	inView []int
}

// checkPartialLooks shows a fresh stream each look and expects the bits of exactly
// the symbols in view. Together the looks must give all of the message, which has
// to reach into the last symbol: a shorter one would read with any bits there.
func checkPartialLooks(t *testing.T, variant wire.Variant, want []byte, looks ...coveredLook) {
	t.Helper()
	bits := map[int][]byte{}
	for i, look := range looks {
		stream := NewStreamOnly(variant)
		_, err := stream.DecodeMessage(look.frame)
		_ = stream.Close()
		var partial *PartialError
		if !errors.As(err, &partial) {
			t.Fatalf("look %d: error %v, want a partial read", i, err)
		}
		var positions []int
		for _, part := range partial.Parts {
			positions = append(positions, part.Position)
			if before, again := bits[part.Position]; again && !bytes.Equal(before, part.Bits) {
				t.Errorf("look %d: position %d reads as other bits than before", i, part.Position)
			}
			bits[part.Position] = part.Bits
		}
		if !slices.Equal(positions, look.inView) {
			t.Fatalf("look %d: positions %v, want %v", i, positions, look.inView)
		}
	}
	var joined []byte
	order := slices.Sorted(maps.Keys(bits))
	for i, position := range order {
		if i == len(order)-1 {
			if message, ok := decode.DecodeMessageVariant(joined, variant); ok && bytes.Equal(message.Data, want) {
				t.Fatal("the message ends before the last symbol, so nothing here checks that one's bits")
			}
		}
		joined = append(joined, bits[position]...)
	}
	message, ok := decode.DecodeMessageVariant(joined, variant)
	if !ok || !bytes.Equal(message.Data, want) {
		t.Errorf("the symbols' bits join to %q, want %q", message.Data, want)
	}
}
