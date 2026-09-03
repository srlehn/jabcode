//go:build jabcatalog_runtime

package ldpccatalog

import "sync"

// The test-only runtime build computes catalogs on first use to prove the
// checked-in artifacts remain replaceable by their generator. Production
// embeds them because a first decode cannot absorb a multi-second sweep.
//
// Laziness alone does not keep the C-family catalog out of a build that cannot
// select it. Only a non-ISO wire variant ever asks for that catalog through a
// decode, but Combined assembles both generators for the device upload and asks
// unconditionally, so an ISO-only build was computing a catalog it can never
// read - about a minute of startup for nothing. The compiled families decide
// it instead.
var (
	catalogOnce [2]sync.Once
	catalogs    [2][]byte
)

func catalogBytes(g Generator) []byte {
	if g != GeneratorISO && g != GeneratorLCG {
		return nil
	}
	if g == GeneratorLCG && !lcgSelectable {
		return nil
	}
	catalogOnce[g].Do(func() {
		if blob, _, err := Generate(g); err == nil {
			catalogs[g] = blob
		}
	})
	return catalogs[g]
}
