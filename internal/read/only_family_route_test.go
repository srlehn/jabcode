package read

import (
	"bytes"
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// profileFamilyNames is the `--profile` vocabulary the CLI accepts, in the
// order it lists it. The tests drive the capability masks that flag builds rather than
// the flag parser, because the panic this pins was in the shared detector the
// masks reach, not in the flag's own plumbing.
var profileFamilyNames = []struct {
	name    string
	variant wire.Variant
}{
	{"iso", wire.ISO23634},
	{"hc", wire.ISOHighColor},
	{"current-c", wire.CurrentC},
	{"bsi", wire.BSI},
	{"pre-v2-c", wire.PreV2C},
}

// TestDecodeRestrictedToOneFamily pins the exact outcome of the route behind
// `jabcode decode --profile <family>` on a known ISO symbol, for every family
// this build compiled.
//
// The outcome is pinned rather than allowed to be "a failure or the right
// payload", because a restriction exists to stop a symbol being reported
// through a decoder that was excluded: a family that must reject this symbol
// and instead returns its payload is the failure this test is for.
//
// The two ISO-base variants both read it, and that is correct rather than a
// leak. ISOHighColor is the ISO physical family extended through the
// ISO-reserved colour-mode range and nothing else, so an eight-colour symbol is
// inside both variants' rules. The three variants with their own finder,
// metadata or palette layout must all reject it.
func TestDecodeRestrictedToOneFamily(t *testing.T) {
	payload := []byte("family-restricted decode route")
	img, err := encode.Run(encode.Config{
		Colors:       8,
		ModuleSize:   8,
		SymbolNumber: 1,
	}, payload)
	if err != nil {
		t.Fatalf("encode the ISO symbol: %v", err)
	}
	compiled := CompiledCapabilities()

	for _, family := range profileFamilyNames {
		if !compiled.Has(family.variant) {
			continue
		}
		t.Run(family.name, func(t *testing.T) {
			data, err := DecodeCapabilities(img, family.variant.Mask())
			if !family.variant.UsesISO23634Base() {
				if err == nil {
					t.Fatalf("--profile %s read an ISO symbol and returned %q, want a failure",
						family.name, data)
				}
				return
			}
			if err != nil {
				t.Fatalf("--profile %s failed on an ISO symbol: %v", family.name, err)
			}
			if !bytes.Equal(data, isoPayload(payload)) {
				t.Fatalf("--profile %s returned %q, want %q", family.name, data, isoPayload(payload))
			}
		})
	}
}

// TestDecodeRestrictedToOneFamilyOnNoFinders drives every compiled family's
// restriction against an image holding no finder pattern of any signature, so
// every one of them runs the retry ladder to exhaustion instead of returning at
// the raw pass.
//
// That is what puts each family through the detector's adaptive-average retry,
// which averages over the finders the raw pass found. The BSI-family
// restrictions reach it holding no finder at all - the family scan never wrote
// one - and averaging over that empty slice used to index four slots
// unconditionally and panic inside the shared detector. Every restriction must
// come back with a failure and no payload.
func TestDecodeRestrictedToOneFamilyOnNoFinders(t *testing.T) {
	blank := image.NewNRGBA(image.Rect(0, 0, 240, 240))
	for i := range blank.Pix {
		blank.Pix[i] = 255
	}
	compiled := CompiledCapabilities()

	for _, family := range profileFamilyNames {
		if !compiled.Has(family.variant) {
			continue
		}
		t.Run(family.name, func(t *testing.T) {
			data, trace, err := DecodeWithTraceCapabilities(blank, family.variant.Mask())
			if err == nil {
				t.Fatalf("--profile %s read a blank image and returned %q, want a failure",
					family.name, data)
			}
			// Requiring the retry keeps this from passing at an earlier stage
			// than the one the crash was in.
			if !traceReachedAverageRetry(trace) {
				t.Fatalf("--profile %s never reached the avg-RGB retry", family.name)
			}
		})
	}
}

func traceReachedAverageRetry(trace *DiagnosticTrace) bool {
	if trace == nil {
		return false
	}
	for _, attempt := range trace.Attempts {
		for _, pass := range attempt.Detector.Passes {
			if pass.Label == "avg-RGB retry" {
				return true
			}
		}
	}
	return false
}
