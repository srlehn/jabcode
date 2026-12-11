//go:build jabcode_bsi && jabcode_non_iso_encode && !js

package read

import (
	"image"
	"image/color"
	"image/draw"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

// dockedBSIPair is a BSI primary with one secondary docked below it, and the
// payload it carries.
func dockedBSIPair(t *testing.T) (image.Image, string) {
	t.Helper()
	const payload = "a BSI secondary docked below its host, read on the device"
	img, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 12, Format: wire.EncodeBSI, SymbolNumber: 2,
		SymbolPositions: []int{0, 2},
		SymbolVersions:  []image.Point{{X: 6, Y: 6}, {X: 6, Y: 6}},
		SymbolECCLevels: []int{0, 0},
	}, []byte(payload))
	if err != nil {
		t.Fatalf("encode docked BSI symbols: %v", err)
	}
	return img, payload
}

// TestGPUDiagnosticReportsTheHistoricalSecondary holds a diagnosed read of a
// docked BSI pair on the batched route, whose device queue reads the
// secondary, to the staged report of it: the secondary's line with its
// metadata strip, its full grid read on the host into its symbol and
// classification, and the device-drawn finder and grid images. A report that
// writes none of the grids' images takes the line from the queue's records
// alone and leaves the grids on the device.
func TestGPUDiagnosticReportsTheHistoricalSecondary(t *testing.T) {
	img, payload := dockedBSIPair(t)
	for _, tc := range []struct {
		name      string
		wantImage func(string) bool
		grids     bool
	}{
		{"images", func(stage string) bool { return stage == "finders" || stage == "grid" || stage == "sampled" }, true},
		{"text only", func(string) bool { return false }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := openDiagnosticSession(t, img, 1)
			var f finding
			detail := DiagnosticAttempt{wantImage: tc.wantImage}
			phaseprobe.Enable()
			data, _, _, handled, _ := decodeGPUDiagnosedLevel(nil, &f, &detail, wire.BSI.Mask(), session, 0)
			counts := phaseprobe.SnapshotCounts()
			phaseprobe.Disable()
			if !handled || !detail.Batched || string(messageTransmission(data)) != payload {
				t.Fatalf("diagnosed docked read handled=%v batched=%v payload=%q",
					handled, detail.Batched, messageTransmission(data))
			}
			if f.attempt.Family != detect.FinderFamilyBSI {
				t.Fatalf("the read published family %v", f.attempt.Family)
			}
			if len(detail.Secondaries) != 1 {
				t.Fatalf("diagnosed read reported %d secondary symbols, want one", len(detail.Secondaries))
			}
			secondary := detail.Secondaries[0]
			if secondary.HostIndex != 0 || secondary.Result != core.Success ||
				secondary.Symbol.WireVariant != wire.BSI || !secondary.HasTransform {
				t.Fatalf("secondary host %d result %d variant %v transform %t",
					secondary.HostIndex, secondary.Result, secondary.Symbol.WireVariant, secondary.HasTransform)
			}
			if got := counts["download.diag_secondary_grid"].Ops; (got != 0) != tc.grids {
				t.Fatalf("%d secondary grids came down", got)
			}
			if !tc.grids {
				if secondary.MetadataMatrix != nil || secondary.Matrix != nil {
					t.Fatal("a text-only report kept the secondary's grids")
				}
				return
			}
			if strip := secondary.MetadataMatrix; strip == nil || !strip.HasPixels() {
				t.Fatal("the secondary has no metadata strip")
			}
			grid := secondary.Matrix
			if grid == nil || !grid.HasPixels() ||
				secondary.Symbol.SideSize != image.Pt(grid.Width, grid.Height) {
				t.Fatalf("secondary grid %v for symbol side %v", grid, secondary.Symbol.SideSize)
			}
			if len(secondary.Symbol.Data) == 0 || len(secondary.Classification.Colors) == 0 {
				t.Fatal("the secondary's grid did not read on the host")
			}
			for _, stage := range []string{"finders", "grid"} {
				if detail.Overlays[SecondaryOverlayName(0, stage)] == nil {
					t.Errorf("no device-drawn secondary %s image", stage)
				}
			}
		})
	}
}

// TestGPUDiagnosticReportsTheHistoricalSecondaryGivenUp breaks the docked
// secondary's far edge, where its far corners lie, after the device queue has
// read its metadata strip at the docking edge. Blanked, the queue gives up
// before the full grid; cropped by less than the finders' distance from the
// edge, it samples a grid the sampler rejects for modules outside the frame.
// The report ends the tree with that secondary failed, its strip kept and no
// grid, as the staged walk ended it.
func TestGPUDiagnosticReportsTheHistoricalSecondaryGivenUp(t *testing.T) {
	img, _ := dockedBSIPair(t)
	bounds := img.Bounds()
	blanked := image.NewNRGBA(bounds)
	draw.Draw(blanked, bounds, img, bounds.Min, draw.Src)
	far := image.Rect(bounds.Min.X, bounds.Max.Y-bounds.Dy()/6, bounds.Max.X, bounds.Max.Y)
	draw.Draw(blanked, far, image.NewUniform(color.White), image.Point{}, draw.Src)
	cropped := image.NewNRGBA(image.Rect(0, 0, bounds.Dx(), bounds.Dy()-20))
	draw.Draw(cropped, cropped.Bounds(), img, bounds.Min, draw.Src)
	for _, tc := range []struct {
		name string
		img  image.Image
	}{
		{"blanked", blanked},
		{"cropped", cropped},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := openDiagnosticSession(t, tc.img, 1)
			var f finding
			detail := DiagnosticAttempt{}
			data, _, _, handled, _ := decodeGPUDiagnosedLevel(nil, &f, &detail, wire.BSI.Mask(), session, 0)
			if !handled || data != nil {
				t.Fatalf("diagnosed read of a broken pair handled=%v payload=%q", handled, messageTransmission(data))
			}
			if len(detail.Secondaries) == 0 {
				t.Fatal("the failed read reported no secondary")
			}
			for i, secondary := range detail.Secondaries {
				if secondary.Result == core.Success || secondary.MetadataMatrix == nil ||
					secondary.Matrix != nil || secondary.HasTransform ||
					len(secondary.Classification.Colors) != 0 {
					t.Fatalf("secondary %d: result %d strip %t grid %t classified %d",
						i, secondary.Result, secondary.MetadataMatrix != nil, secondary.Matrix != nil,
						len(secondary.Classification.Colors))
				}
			}
		})
	}
}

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
