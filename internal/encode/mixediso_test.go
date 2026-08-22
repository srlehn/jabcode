package encode

import (
	"testing"

	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestISOMixedModeTakesUTF8Sequences checks that the ISO encoder actually
// selects the mixed mode for the nine characters ISO/IEC 23634 Table 13 spells
// as UTF-8, rather than falling back to a byte run that happens to decode.
//
// It asserts on the emitted stream, not on a length comparison against another
// variant: an encoder that fell back would produce the same length as the
// C family and slip through such a comparison unnoticed.
func TestISOMixedModeTakesUTF8Sequences(t *testing.T) {
	for i, seq := range tables.MixedISOTransmitted {
		value := tables.MixedISOFirstMultiByte + i
		t.Run(string(rune('a'+i)), func(t *testing.T) {
			input := append(append([]byte("AB"), seq...), 'C')
			seqModes, isoLen := analyzeInputData(input, wire.ISO23634)
			got, err := encodeData(input, isoLen, seqModes, wire.ISO23634)
			if err != nil {
				t.Fatalf("encodeData: %v", err)
			}

			// Upper 'A', upper 'B', shift to mixed, the mixed value, upper 'C'.
			var want bitstream
			want.write(1, 5)  // A
			want.write(2, 5)  // B
			want.write(31, 5) // extended switch out of the uppercase mode
			want.write(1, 2)  // ...to the mixed mode, for one character
			want.write(value, 5)
			want.write(3, 5) // C
			if len(got) < len(want) || string(got[:len(want)]) != string(want) {
				t.Fatalf("stream for %v\n got %v\nwant %v", seq, got, want)
			}

			// And the whole input must cost what those five characters cost:
			// a byte-mode fallback for the sequence could not.
			if isoLen != len(want) {
				t.Errorf("encoded length %d, want %d", isoLen, len(want))
			}
		})
	}
}

// bitstream builds an expected bit-per-byte stream the way writeBits does.
type bitstream []byte

func (b *bitstream) write(value, width int) {
	for shift := width - 1; shift >= 0; shift-- {
		*b = append(*b, byte(value>>shift&1))
	}
}

// TestISOMixedModeLoneLatin9ByteStaysData checks the other half: a single
// ISO-8859-15 byte is not one of those characters under ISO, because ISO spends
// two or three bytes on each, so it must not be encoded as a mixed-mode value.
func TestISOMixedModeLoneLatin9ByteStaysData(t *testing.T) {
	for _, b := range []byte{164, 167, 196, 214, 220, 223, 228, 246, 252} {
		if v := tables.EncodingValue(int(b), 4, wire.ISO23634); v >= tables.MixedISOFirstMultiByte {
			t.Errorf("byte %d reaches ISO mixed value %d from a single byte", b, v)
		}
		if v := tables.EncodingValue(int(b), 4, wire.CurrentC); v < tables.MixedISOFirstMultiByte {
			t.Errorf("byte %d no longer reaches its C-family mixed value (got %d)", b, v)
		}
	}
}
