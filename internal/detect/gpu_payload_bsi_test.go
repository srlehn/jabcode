//go:build jabcode_bsi && jabcode_non_iso_encode && !js

package detect

import (
	"bytes"
	"fmt"
	"image"
	"slices"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUBSIPrimaryPayloadMatchesHost isolates the historical metadata and
// payload graph from finder retry scheduling. A clean rendered symbol must
// survive the same resident sample and correction path used by the batch, up
// to the largest version, whose trailing sub-block is the longest.
func TestGPUBSIPrimaryPayloadMatchesHost(t *testing.T) {
	for _, tc := range []struct {
		colors  int
		version int
	}{
		{8, 8},
		{8, 32},
		{64, 32},
		{256, 26},
		{256, 32},
	} {
		t.Run(fmt.Sprintf("%dc_v%d", tc.colors, tc.version), func(t *testing.T) {
			testGPUBSIPrimaryPayloadMatchesHost(t, tc.colors, tc.version)
		})
	}
}

// TestGPUBSIMetadataCorrectionCounts holds the historical metadata walk's
// correction counts to a symbol with one known Part I error. A BSI Part I
// module carries one bit as the palette's first or last colour, so moving the
// first one to the other end is one codeword bit.
func TestGPUBSIMetadataCorrectionCounts(t *testing.T) {
	const colors = 8
	clean, err := encode.Render(encode.Config{
		Colors: colors, ModuleSize: 1, Format: wire.EncodeBSI, SymbolNumber: 1,
	}, []byte("historical metadata corrections"))
	if err != nil {
		t.Fatal(err)
	}
	flipped := clean
	flipped.Matrix = slices.Clone(clean.Matrix)
	at := spec.PrimaryMetadataY*clean.SideSize.X + spec.PrimaryMetadataX
	if index := flipped.Matrix[at]; index != 0 && index != colors-1 {
		t.Fatalf("first Part I module has palette index %d, not an end of the palette", index)
	}
	flipped.Matrix[at] = colors - 1 - flipped.Matrix[at]
	testGPUMetadataCorrectionCounts(t, wire.BSI, []gpuMetadataCountCase{
		{"clean", gpuPayloadFixtureOf(t, clean, colors, 0), 0, 0, false},
		{"one Part I bit flipped", gpuPayloadFixtureOf(t, flipped, colors, 0), 1, 0, false},
	}, func(t *testing.T, matrix *core.Bitmap, got gpuMetadataWalk) {
		symbol := core.DecodedSymbol{WireVariant: wire.BSI}
		if result := decode.DecodeBSIPrimary(matrix, &symbol); result != core.Success {
			t.Fatalf("host BSI primary = %d", result)
		}
		if got.NC != symbol.Meta.NC || got.SideVersion != symbol.Meta.SideVersion ||
			got.ECL != symbol.Meta.ECL || got.MaskType != symbol.Meta.MaskType {
			t.Errorf("device NC %d version %v ECC %v mask %d, host NC %d version %v ECC %v mask %d",
				got.NC, got.SideVersion, got.ECL, got.MaskType,
				symbol.Meta.NC, symbol.Meta.SideVersion, symbol.Meta.ECL, symbol.Meta.MaskType)
		}
	})
}

func testGPUBSIPrimaryPayloadMatchesHost(t *testing.T, colors, version int) {
	want := []byte("resident BSI primary payload")
	rendered, err := encode.Render(encode.Config{
		Colors:         colors,
		ModuleSize:     1,
		Format:         wire.EncodeBSI,
		SymbolNumber:   1,
		SymbolVersions: []image.Point{{X: version, Y: version}},
	}, want)
	if err != nil {
		t.Fatal(err)
	}
	fixture := gpuPayloadFixtureOf(t, rendered, colors, 0)
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	input, err := device.NewBuffer(uint64(len(fixture.frame.Pix)))
	if err != nil {
		_ = device.Close()
		t.Fatal(err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(
		device,
		fixture.frame.Width,
		fixture.frame.Height,
	)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := input.Close(); err != nil {
			t.Errorf("close GPU input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	if err := input.Upload(fixture.frame.Pix); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := resident.Binarize(
		input,
		fixture.frame.Width,
		fixture.frame.Height,
		nil,
		false,
		0,
	); err != nil {
		t.Fatal(err)
	}
	transform := core.PerspectiveTransform(
		fixture.quad[0],
		fixture.quad[1],
		fixture.quad[2],
		fixture.quad[3],
		fixture.side,
	)
	matrix, err := resident.SampleSymbol(
		fixture.frame.Width,
		fixture.frame.Height,
		transform,
		fixture.side,
		[3]core.PointF{},
	)
	if err != nil {
		t.Fatal(err)
	}
	symbol := core.DecodedSymbol{WireVariant: wire.BSI}
	result, handled, err := resident.DecodePrimary(matrix, &symbol)
	if err != nil || !handled || result != core.Success {
		t.Fatalf("resident BSI primary = %d, handled %v: %v", result, handled, err)
	}
	got, ok := decode.DecodeDataVariant(symbol.Data, wire.BSI)
	if !ok || !bytes.Equal(got, want) {
		t.Fatalf("resident BSI payload = %q, %v; want %q, true", got, ok, want)
	}
}
