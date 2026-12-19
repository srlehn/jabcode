package encode

import (
	"bytes"
	"fmt"
	"image"
	"runtime"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/read"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestSecondaryReadsBackAtEveryVersion decodes a secondary from the writer's own
// module grid at every square version and color count. The writer sizes the
// codeword from its layout, and the reader from the modules it finds free, so
// where the two count differently no capture, however clean, can be read.
// Decoding the grid keeps the detector's limits out of it.
func TestSecondaryReadsBackAtEveryVersion(t *testing.T) {
	payload := []byte("a secondary reads back at every version")
	slots := make(chan struct{}, runtime.GOMAXPROCS(0))
	for _, format := range []wire.Encoding{wire.EncodeISO23634, wire.EncodeISOHighColor} {
		if !read.CompiledCapabilities().Has(format.Variant()) {
			continue
		}
		for _, colors := range format.Variant().ColorModes() {
			if format == wire.EncodeISOHighColor && colors <= 8 {
				continue
			}
			for side := 1; side <= 32; side++ {
				t.Run(fmt.Sprintf("%d colors/version %d", colors, side), func(t *testing.T) {
					t.Parallel()
					slots <- struct{}{}
					defer func() { <-slots }()
					version := image.Pt(side, side)
					e := newEncoder(Config{
						Colors: colors, ModuleSize: 1, Format: format, SymbolNumber: 2,
						SymbolPositions: []int{0, 2},
						SymbolVersions:  []image.Point{version, version},
						SymbolECCLevels: []int{3, 3},
					})
					if err := e.generate(payload); err != nil {
						t.Fatal(err)
					}
					written := &e.symbols[1]
					grid := &core.Bitmap{Width: written.sideSize.X, Height: written.sideSize.Y, Channels: 4}
					for _, module := range written.matrix {
						grid.Pix = append(append(grid.Pix, e.palette[int(module)*3:int(module)*3+3]...), 255)
					}
					secondary := core.DecodedSymbol{
						WireVariant: format.Variant(), SideSize: written.sideSize, HostPosition: 0,
						Meta: core.Metadata{
							NC: spec.Log2Int(colors) - 1, MaskType: e.mask, SideVersion: version,
							ECL: image.Pt(written.wcwr[0], written.wcwr[1]),
						},
					}
					if decode.DecodeSecondary(grid, &secondary) != core.Success {
						t.Fatal("the secondary does not decode")
					}
					// The message share ends before the three dock bits of the free
					// sides and the flag, the last bit set.
					end := bytes.LastIndexByte(written.data, 1) - 3
					if end <= 0 || !bytes.Equal(secondary.Data, written.data[:end]) {
						t.Fatalf("the secondary decodes to %d bits, not the %d written", len(secondary.Data), end)
					}
				})
			}
		}
	}
}

// TestDockedCodeReadsBackWhereItsPaletteOverlaps reads a whole code at a version
// whose secondary palette shares modules with alignment patterns, so that the
// secondary's error-correction weights come from the primary.
func TestDockedCodeReadsBackWhereItsPaletteOverlaps(t *testing.T) {
	if !read.CompiledCapabilities().Has(wire.ISOHighColor) {
		t.Skip("this build has no high-color decoder")
	}
	payload := bytes.Repeat([]byte("sixteen colors at version 20 "), 40)
	version := image.Pt(20, 20)
	img, err := Run(Config{
		Colors: 16, ModuleSize: 6, Format: wire.EncodeISOHighColor, SymbolNumber: 2,
		SymbolPositions: []int{0, 4}, SymbolVersions: []image.Point{version, version}, SymbolECCLevels: []int{3, 5},
	}, payload)
	if err != nil {
		t.Fatal(err)
	}
	message, err := read.DecodeMessage(img)
	if err != nil || !bytes.Equal(message.Data, payload) {
		t.Fatalf("read %v", err)
	}
}
