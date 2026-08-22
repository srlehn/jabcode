package read

import (
	"bytes"
	"testing"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// onlyFamilyNames is the `--only` vocabulary the CLI accepts, in the order it
// lists it. The test drives the capability masks that flag builds rather than
// the flag parser, because the panic this pins was in the shared detector the
// masks reach, not in the flag's own plumbing.
var onlyFamilyNames = []struct {
	name    string
	variant wire.Variant
}{
	{"iso", wire.ISO23634},
	{"hc", wire.ISOHighColor},
	{"current-c", wire.CurrentC},
	{"bsi", wire.BSI},
	{"pre-v2-c", wire.PreV2C},
}

// TestDecodeRestrictedToOneFamily drives the route behind `jabcode decode
// --only <family>` for every family this build compiled. Restricting to a
// family the symbol does not use leaves that family's finder list empty, and
// the detector's adaptive-average retry then averages over an empty slice -
// which used to panic inside the shared detector. The route must fail safely
// instead, and a route that does read the symbol must read the right payload:
// a restriction exists to stop a symbol being reported through a decoder that
// was excluded, so a wrong payload here would be worse than the crash.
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

	for _, family := range onlyFamilyNames {
		if !compiled.Has(family.variant) {
			continue
		}
		t.Run(family.name, func(t *testing.T) {
			data, trace, err := DecodeWithTraceCapabilities(img, family.variant.Mask())
			if err == nil && !bytes.Equal(data, isoPayload(payload)) {
				t.Fatalf("--only %s returned %q, want %q or a failure",
					family.name, data, isoPayload(payload))
			}
			if family.variant == wire.ISO23634 && err != nil {
				t.Fatalf("--only iso failed on an ISO symbol: %v", err)
			}
			if !usesBSIFinderFamily(family.variant) {
				return
			}
			// The BSI-family restrictions are the ones that reach the empty
			// finder list on this symbol. Requiring the retry to have run is
			// what keeps this from passing at an earlier stage, before the
			// slice the crash was in ever existed.
			if !traceReachedAverageRetry(trace) {
				t.Fatalf("--only %s never reached the avg-RGB retry, so it did not "+
					"exercise the empty finder list", family.name)
			}
		})
	}
}

// usesBSIFinderFamily reports whether restricting to this variant asks the
// detector for the BSI finder signature alone, which is the restriction that
// leaves a current-family symbol with no finder pattern to average over.
func usesBSIFinderFamily(variant wire.Variant) bool {
	return variant == wire.BSI || variant == wire.PreV2C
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
