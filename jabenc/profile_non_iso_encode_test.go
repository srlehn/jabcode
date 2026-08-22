//go:build jabcode_non_iso_encode

package jabenc_test

import (
	"testing"

	"github.com/srlehn/jabcode/jabenc"
)

func TestPublicEncoderTaggedProfile(t *testing.T) {
	_, err := jabenc.New(
		jabenc.WithProfile(jabenc.ProfileHighColor),
		jabenc.WithColors(16),
	).Encode([]byte("public high-color encoder"))
	if err != nil {
		t.Fatalf("high-color encode: %v", err)
	}
}
