//go:build jabcode_ldpc_catalog_blob && jabcatalog_equivalence

package ldpccatalog

import (
	"bytes"
	"testing"
)

// TestEmbeddedCatalogMatchesTheGenerator is the gate standing behind every
// build that reads the embedded artifact instead of sweeping for it.
//
// It is deliberately not in the ordinary suite. Generating a catalog is the
// single most expensive deterministic thing this repository does, and putting
// it back into every run would return the whole cost the embedded build exists
// to avoid. The sampled comparison in `TestPivotsMatchTheBuilder` runs in the
// ordinary suite and checks per-key transcripts against a fresh sweep; this one
// checks the **whole artifact byte for byte**, which is the only form that also
// covers the header, the slot directory and the packing between transcripts.
//
// Run it in release or nightly validation, together with an untagged suite run:
// the untagged build compiles a different `catalogBytes`, and nothing in an
// embedded-build run exercises that one. It needs a C-family tag as well, and
// refuses a build without one up front rather than proving half the artifacts.
func TestEmbeddedCatalogMatchesTheGenerator(t *testing.T) {
	// Refused before any generation rather than skipped inside the C-family
	// subtest. A skip there would be the failure mode this gate exists to
	// prevent - an ISO-only build carries no C-family artifact, so the command
	// proves one catalog and leaves the other unproven while still printing a
	// passing package line - and discovering it after the ISO comparison would
	// spend thirteen seconds to reject a command that was wrong from the start.
	if !lcgSelectable {
		t.Fatal("this build compiles no C-family wire variant, so it carries " +
			"no C-family catalog to prove; add jabcode_bsi or jabcode_legacy")
	}
	for _, test := range []struct {
		name      string
		generator Generator
	}{
		{name: "ISO", generator: GeneratorISO},
		{name: "LCG", generator: GeneratorLCG},
	} {
		t.Run(test.name, func(t *testing.T) {
			embedded := Blob(test.generator)
			if len(embedded) == 0 {
				t.Fatal("the embedded catalog is empty")
			}
			generated, pivots, err := Generate(test.generator)
			if err != nil {
				t.Fatalf("generate the catalog: %v", err)
			}
			if len(generated) != len(embedded) {
				t.Fatalf("generated %d bytes over %d pivots, embedded %d bytes",
					len(generated), pivots, len(embedded))
			}
			if !bytes.Equal(generated, embedded) {
				t.Fatalf("the generated and embedded catalogs differ at byte %d",
					firstDifference(generated, embedded))
			}
		})
	}
}

func firstDifference(a, b []byte) int {
	for i := range a {
		if a[i] != b[i] {
			return i
		}
	}
	return len(a)
}
