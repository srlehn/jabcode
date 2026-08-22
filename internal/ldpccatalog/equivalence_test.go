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
// embedded-build run exercises that one.
func TestEmbeddedCatalogMatchesTheGenerator(t *testing.T) {
	for _, test := range []struct {
		name      string
		generator Generator
	}{
		{name: "ISO", generator: GeneratorISO},
		{name: "LCG", generator: GeneratorLCG},
	} {
		t.Run(test.name, func(t *testing.T) {
			if test.generator == GeneratorLCG && !lcgSelectable {
				t.Skip("this build compiles no C-family wire variant")
			}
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
