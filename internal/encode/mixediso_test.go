package encode

import (
	"testing"

	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestISOMixedModeTakesUTF8Sequences checks that the ISO analyser reaches the
// nine mixed-mode characters ISO/IEC 23634 Table 13 spells as UTF-8. Each is
// one mixed-mode character there, so it must cost less than the two or three
// byte-mode characters its UTF-8 spelling would otherwise need, and 5.2 asks
// for the shortest bit stream.
func TestISOMixedModeTakesUTF8Sequences(t *testing.T) {
	for value, seq := range tables.MixedISOTransmitted {
		name := string(rune(tables.MixedISOFirstMultiByte + value))
		t.Run(name, func(t *testing.T) {
			input := append(append([]byte("AB"), seq...), 'C')
			_, isoLen := analyzeInputData(input, wire.ISO23634)
			_, byteModeLen := analyzeInputData(input, wire.CurrentC)
			if isoLen >= byteModeLen+len(seq)*8 {
				t.Errorf("ISO encodes %v in %d bits; a byte-mode fallback would be about %d",
					seq, isoLen, byteModeLen+len(seq)*8)
			}
			// The C family reads the same bytes as plain data, so its own
			// length is the honest lower bound to beat.
			if isoLen > byteModeLen+16 {
				t.Errorf("ISO length %d is far above the C-family length %d", isoLen, byteModeLen)
			}
		})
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
