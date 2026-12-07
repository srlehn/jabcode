//go:build !js

package detect

import (
	"bytes"
	"testing"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/ldpccatalog"
)

// TestGPULDPCMaxSubCoversEverySubBlock checks the catalog's derived sub-block
// bound against the split itself, over every codeword the payload chain can
// build and every code it admits.
func TestGPULDPCMaxSubCoversEverySubBlock(t *testing.T) {
	longest := 0
	for wr := ldpccatalog.MinRowWeight; wr <= ldpccatalog.MaxRowWeight; wr++ {
		for wc := ldpccatalog.MinColWeight; wc < wr; wc++ {
			for length := wr; length <= gpuPayloadMaxBits; length += wr {
				layout := ecc.HardBlockSplit(length, wc, wr)
				if layout.Blocks > gpuLDPCMaxBlocks {
					t.Fatalf("wc %d wr %d gross %d splits into %d blocks, bound %d",
						wc, wr, layout.Pg, layout.Blocks, gpuLDPCMaxBlocks)
				}
				longest = max(longest, layout.GrossSub, layout.TrailingGrossSub())
			}
		}
	}
	if longest > gpuLDPCMaxSub {
		t.Fatalf("a sub-block reaches %d bits, bound %d", longest, gpuLDPCMaxSub)
	}
}

// TestGPULDPCMatrixCatalogIsAvailable guards the fail-closed boundary from the
// other side: the build compiles a catalog for the ISO generator, so a rejected
// matrix means a wiring defect rather than a missing artifact.
func TestGPULDPCMatrixCatalogIsAvailable(t *testing.T) {
	if !ldpccatalog.Wellformed(ldpccatalog.GeneratorISO) {
		t.Fatal("no ISO pivot catalog is compiled in")
	}
	combined := bytes.Join(ldpccatalog.Combined(), nil)
	if len(combined) < len(ldpccatalog.Blob(ldpccatalog.GeneratorISO)) {
		t.Fatalf("combined catalog is %d bytes, smaller than the ISO catalog alone", len(combined))
	}
}
