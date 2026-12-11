//go:build jabcode_bsi && jabcode_non_iso_encode && !js

package read

import (
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUDiagnosticReportsTheHistoricalSample holds a diagnosed read of a BSI
// symbol on the batched route to the staged report of the historical family:
// the attempt carries the module grid the device sampled at the BSI quad, a
// grid the host's own BSI reading turns into the payload, and no traced walk,
// which the staged route never made of these families.
func TestGPUDiagnosticReportsTheHistoricalSample(t *testing.T) {
	const payload = "the historical family's sample"
	img, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 12, SymbolNumber: 1, Format: wire.EncodeBSI,
		SymbolVersions: []image.Point{{X: 8, Y: 8}},
	}, []byte(payload))
	if err != nil {
		t.Fatalf("encode BSI symbol: %v", err)
	}
	session := openDiagnosticSession(t, img, 1)
	var f finding
	detail := &DiagnosticAttempt{}
	data, _, _, handled, _ := decodeGPUDiagnosedLevel(nil, &f, detail, wire.BSI.Mask(), session, 0)
	if !handled || string(messageTransmission(data)) != payload {
		t.Fatalf("diagnosed level handled %t, read %q", handled, messageTransmission(data))
	}
	if f.family != detect.FinderFamilyBSI || f.attempt.Family != detect.FinderFamilyBSI {
		t.Fatalf("the read published family %v, attempt family %v", f.family, f.attempt.Family)
	}
	var historicalHits int
	for _, pass := range detail.Detector.Passes {
		historical, ok := pass.BSIFamilyStats()
		if !ok || pass.RawHits != 0 {
			t.Fatalf("historical pass %q has missing or mixed finder counters", pass.Label)
		}
		historicalHits += historical.RawHits
	}
	if historicalHits == 0 {
		t.Fatal("the diagnostic report has no historical finder hits")
	}
	grid := detail.Sampled
	if grid == nil || grid.Width != f.side.X || grid.Height != f.side.Y {
		t.Fatalf("sampled grid %v for side %v", grid, f.side)
	}
	if len(detail.Primary) != 0 || len(detail.Alignments) != 0 {
		t.Fatalf("a historical sample reported %d walks and %d alignment searches",
			len(detail.Primary), len(detail.Alignments))
	}
	base := core.DecodedSymbol{SideSize: f.side}
	for i := range f.quad {
		base.PatternPositions[i] = f.quad[i]
		base.ModuleSize += f.sizes[i] / 4
	}
	message, ok := decodeBSISampled(nil, grid, base, nil, func() ([3]*core.Bitmap, bool) {
		return [3]*core.Bitmap{}, false
	})
	if !ok || string(messageTransmission(message)) != payload {
		t.Fatalf("the reported grid reads as %q (%t) on the host", messageTransmission(message), ok)
	}
}
