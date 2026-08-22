package jabcode

import "testing"

// TestISOMixedModeRoundTrip round-trips the nine characters ISO/IEC 23634
// Table 13 spells as UTF-8 in the mixed mode. Encoding them means the analyser
// and the emitter must cut the input at the same byte boundaries, and decoding
// them means the reader must transmit the UTF-8 back, so a mismatch anywhere in
// that chain shows up as a corrupted payload rather than a silent size change.
func TestISOMixedModeRoundTrip(t *testing.T) {
	cases := []struct {
		name string
		text string
	}{
		{"euro sign", "Preis 100 € netto"},
		{"section sign", "siehe § 12 Absatz 3"},
		{"umlauts", "Größere Änderungen über Österreich"},
		{"all nine together", "€§ÄÖÜßäöü"},
		{"umlauts among digits", "12ä34ö5678ü90"},
		{"lone latin9 bytes stay data", string([]byte{'A', 196, 'B', 228, 'C'})},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			img, err := NewEncoder().Encode([]byte(tc.text))
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			got, err := Decode(img)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			if want := isoReaderTransmissionString(tc.text); string(got) != want {
				t.Errorf("round trip:\n got %q\nwant %q", got, want)
			}
		})
	}
}
