package decode

import (
	"bytes"
	"fmt"
	"image"
	"reflect"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestDecodePrimaryResultKeepsHistoricalPayloadForSymbolAssembly(t *testing.T) {
	for _, variant := range []wire.Variant{wire.BSI, wire.PreV2C} {
		t.Run(fmt.Sprint(variant), func(t *testing.T) {
			raw := []byte{1, 0, 1, 1, 0, 0, 1}
			result := core.PrimaryDeviceResult{
				Metadata: core.PrimaryMetadata{
					NC: 2, Colors: 8, SideVersion: image.Pt(1, 1), ECL: image.Pt(3, 4),
					DockedPosition: 4, Palette: make([]byte, 8*4*3),
				},
				Payload: raw, PayloadOK: true,
				Evidence: core.PrimaryEvidence{
					Available: true, MetadataExplicit: true,
				},
			}
			matrix := &core.Bitmap{Width: 21, Height: 21, Channels: 1}
			symbol := &core.DecodedSymbol{WireVariant: variant}
			ret, handled := DecodePrimaryResult(result, matrix, symbol)
			if !handled || ret != core.Success || !bytes.Equal(symbol.Data, raw) ||
				symbol.Meta.DockedPosition != 4 {
				t.Fatalf("historical resident result = handled %v ret %d data %v docked %d",
					handled, ret, symbol.Data, symbol.Meta.DockedPosition)
			}
		})
	}
}

// TestDecodePrimaryResultKeepsPreV2StreamDockingInDefaultMode holds a
// defaulted pre-v2.0 C primary to the docking its stream announced. Default
// mode loads no docking of its own, and taking that over the stream's read a
// docked code as single and rejected the secondaries the device decoded.
func TestDecodePrimaryResultKeepsPreV2StreamDockingInDefaultMode(t *testing.T) {
	result := core.PrimaryDeviceResult{
		Metadata: core.PrimaryMetadata{
			Defaulted: true, NC: 2, Colors: 8, DockedPosition: 6,
			Palette: make([]byte, 8*4*3),
		},
		Payload: []byte{1, 0, 1}, PayloadOK: true,
		Evidence: core.PrimaryEvidence{Available: true, MetadataDefaultAllowed: true},
	}
	matrix := &core.Bitmap{Width: 21, Height: 21, Channels: 1}
	symbol := &core.DecodedSymbol{WireVariant: wire.PreV2C}
	ret, handled := DecodePrimaryResult(result, matrix, symbol)
	if !handled || ret != core.Success || !symbol.Meta.DefaultMode ||
		symbol.Meta.DockedPosition != 6 {
		t.Fatalf("defaulted pre-v2.0 C result = handled %v ret %d default %v docked %d",
			handled, ret, symbol.Meta.DefaultMode, symbol.Meta.DockedPosition)
	}
}

func renderPrimary(t *testing.T, colors int, payload []byte) *core.Bitmap {
	t.Helper()
	r, err := encode.Render(
		encode.Config{Colors: colors, ModuleSize: 1, ECCLevel: 10, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("%d colours: render: %v", colors, err)
	}
	bm := core.NewBitmap(r.SideSize.X, r.SideSize.Y, 4)
	for i, idx := range r.Matrix {
		copy(bm.Pix[i*4:], r.Palette[int(idx)*3:int(idx)*3+3])
		bm.Pix[i*4+3] = 255
	}
	return bm
}

// deviceMetadata is what a batch reports of a primary the host observed: the
// colour mode, the palette bytes and the declared shape.
func deviceMetadata(obs *PrimaryObservation) core.PrimaryMetadata {
	symbol := obs.Symbol
	return core.PrimaryMetadata{
		NC:          symbol.Meta.NC,
		Colors:      1 << (symbol.Meta.NC + 1),
		SideVersion: symbol.Meta.SideVersion,
		ECL:         symbol.Meta.ECL,
		MaskType:    symbol.Meta.MaskType,
		Palette:     append([]byte(nil), symbol.Palette...),
	}
}

func TestDecodePrimaryResultParsesTheSymbolStream(t *testing.T) {
	bm := renderPrimary(t, 4, []byte("fused primary result"))
	reference, ret := ObservePrimary(bm, &core.DecodedSymbol{})
	if ret != core.Success {
		t.Fatalf("host observation failed: %d", ret)
	}
	meta := deviceMetadata(reference)
	stream := []byte{1, 0, 1, 1, 0, 0, 0, 0, 1}
	evidence := core.PrimaryEvidence{
		Available: true, MetadataExplicit: true,
		PaletteSeparation: 32,
	}

	symbol := &core.DecodedSymbol{}
	ret, handled := DecodePrimaryResult(core.PrimaryDeviceResult{
		Metadata: meta, Payload: stream, PayloadOK: true, Evidence: evidence,
	}, bm, symbol)
	if !handled || ret != core.Success || !bytes.Equal(symbol.Data, stream[:4]) {
		t.Fatalf("fused result = ret %d handled %v data %v", ret, handled, symbol.Data)
	}

	ret, handled = DecodePrimaryResult(core.PrimaryDeviceResult{
		Metadata: meta, PayloadOK: false, Evidence: evidence,
	}, bm, &core.DecodedSymbol{})
	if !handled || ret != core.Failure {
		t.Fatalf("answered payload failure = ret %d handled %v", ret, handled)
	}
}

// TestDecodePrimaryResultLadders pins what a result that is not a clean read
// does. One that does not describe the symbol has to leave it as it was, and a
// rejection has to keep the declared version, which is what the batch's
// alignment retry resamples at.
func TestDecodePrimaryResultLadders(t *testing.T) {
	bm := renderPrimary(t, 8, []byte("ladders"))
	host, ret := ObservePrimary(bm, &core.DecodedSymbol{})
	if ret != core.Success {
		t.Fatalf("host observation failed: %d", ret)
	}

	for name, meta := range map[string]core.PrimaryMetadata{
		"defaulted": {Defaulted: true},
		"nopalette": {NC: 2, Colors: 8},
	} {
		t.Run(name, func(t *testing.T) {
			symbol := &core.DecodedSymbol{}
			ret, handled := DecodePrimaryResult(core.PrimaryDeviceResult{Metadata: meta}, bm, symbol)
			if handled || ret != core.Failure {
				t.Fatalf("result without a palette = ret %d handled %v", ret, handled)
			}
			if !reflect.DeepEqual(symbol, &core.DecodedSymbol{}) {
				t.Errorf("an unusable result wrote to the symbol: %+v", symbol)
			}
		})
	}

	t.Run("rejected", func(t *testing.T) {
		meta := deviceMetadata(host)
		meta.Rejected = true
		meta.SideVersion = image.Pt(7, 7)
		symbol := &core.DecodedSymbol{}
		ret, handled := DecodePrimaryResult(core.PrimaryDeviceResult{Metadata: meta}, bm, symbol)
		if !handled || ret != core.Failure {
			t.Fatalf("rejection = ret %d handled %v", ret, handled)
		}
		if symbol.Meta.SideVersion != meta.SideVersion {
			t.Errorf("declared version %v, want %v", symbol.Meta.SideVersion, meta.SideVersion)
		}
		if symbol.SideSize != image.Pt(45, 45) {
			t.Errorf("side size %v, want the declared version's 45x45", symbol.SideSize)
		}
	})
}
