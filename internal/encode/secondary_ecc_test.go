package encode

import (
	"bytes"
	"fmt"
	"image"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/srlehn/jabcode/internal/read"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestISOSecondaryInheritsHostECC(t *testing.T) {
	sweepInheritedSecondaryECC(t, wire.EncodeISO23634, secondaryMetadataSE0)
}

// sweepInheritedSecondaryECC encodes a primary with a secondary docked below
// it that has no ECC level of its own, at host levels whose pair differs from
// the default one, over every payload length. Each code that encodes must
// read back as exactly its payload, and at each host level some code must
// carry SE=0, so the reader takes the secondary's pair from its host.
func sweepInheritedSecondaryECC(t *testing.T, format wire.Encoding, inherits func(*encoder) bool) {
	if !read.CompiledCapabilities().Has(format.Variant()) {
		t.Skipf("this build has no %v decoder", format.Variant())
	}
	version := image.Pt(4, 4)
	side := spec.VersionToSize(version.X)
	// Lower-case text costs at least 5 bits a character and a symbol carries
	// fewer data bits than its modules hold, so no longer payload fits.
	const bitsPerModule, bitsPerChar = 3, 5
	limit := 2 * side * side * bitsPerModule / bitsPerChar
	for _, hostLevel := range []int{1, 5, 7} {
		t.Run(fmt.Sprintf("host level %d", hostLevel), func(t *testing.T) {
			var encoded, inherited atomic.Int64
			var wg sync.WaitGroup
			workers := runtime.GOMAXPROCS(0)
			for worker := range workers {
				wg.Go(func() {
					for n := 1 + worker; n <= limit; n += workers {
						payload := bytes.Repeat([]byte("q"), n)
						e := newEncoder(Config{
							Colors: 8, ModuleSize: 12, Format: format, SymbolNumber: 2,
							SymbolPositions: []int{0, 2},
							SymbolVersions:  []image.Point{version, version},
							SymbolECCLevels: []int{hostLevel, 0},
						})
						if e.generate(payload) != nil {
							continue
						}
						encoded.Add(1)
						if inherits(e) {
							inherited.Add(1)
						}
						message, err := read.DecodeMessage(e.bitmap)
						if err != nil {
							t.Errorf("%d bytes: %v", n, err)
							return
						}
						if !bytes.Equal(message.Data, payload) {
							t.Errorf("%d bytes read back as %d different bytes", n, len(message.Data))
							return
						}
					}
				})
			}
			wg.Wait()
			if inherited.Load() == 0 {
				t.Errorf("none of %d codes carried SE=0", encoded.Load())
			}
		})
	}
}

// secondaryMetadataSE0 reports whether the ISO and current-C writer wrote
// SE=0, the second bit of the secondary's metadata.
func secondaryMetadataSE0(e *encoder) bool { return e.symbols[1].metadata[1] == 0 }
