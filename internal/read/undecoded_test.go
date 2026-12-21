package read

import (
	"errors"
	"image"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// A read without the high-colour decoder that meets a 16-colour code says so
// and names the tag, instead of reporting no code; a frame without a code
// keeps the plain failure.
func TestFailedReadNamesTheMissingColorFamily(t *testing.T) {
	img, err := encode.Run(encode.Config{
		Colors: 16, ModuleSize: 12, SymbolNumber: 1, Format: wire.EncodeISOHighColor,
	}, []byte("a code the ISO decoder cannot read"))
	if err != nil {
		t.Fatal(err)
	}
	iso := wire.ISO23634.Mask()
	want := func(t *testing.T, err error) {
		t.Helper()
		if !errors.Is(err, errDecodeFailed) {
			t.Fatalf("err = %v, want it to wrap the decode failure", err)
		}
		for _, part := range []string{"16 module colours", "jabcode_high_color"} {
			if !strings.Contains(err.Error(), part) {
				t.Errorf("err = %q, want it to name %q", err, part)
			}
		}
	}
	t.Run("Decode", func(t *testing.T) {
		_, err := DecodeMessageCapabilities(img, iso)
		want(t, err)
	})
	t.Run("Stream", func(t *testing.T) {
		_, err := NewStreamOnly(wire.ISO23634).Decode(img)
		want(t, err)
	})
	t.Run("no code", func(t *testing.T) {
		blank := image.NewNRGBA(img.Bounds())
		if _, err := DecodeMessageCapabilities(blank, iso); err != errDecodeFailed {
			t.Errorf("Decode of a blank frame: err = %v, want %v", err, errDecodeFailed)
		}
		if _, err := NewStreamOnly(wire.ISO23634).Decode(blank); err != errDecodeFailed {
			t.Errorf("Stream of a blank frame: err = %v, want %v", err, errDecodeFailed)
		}
	})
}
