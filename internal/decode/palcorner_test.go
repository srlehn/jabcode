package decode

import (
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

// TestSecondaryHighColorPaletteFollowsCorner checks that a high-colour secondary
// classifies each module against the palette copy physically nearest it. The
// four palette regions carry each colour twice in diagonally opposite regions,
// so the two embedded copies split the symbol into an upper and a lower half; a
// module in the upper half must not be measured against the lower half's
// samples, which is exactly what a capture with a vertical illumination
// gradient makes visible.
func TestSecondaryHighColorPaletteFollowsCorner(t *testing.T) {
	const (
		colorNumber = 16
		side        = 33
	)
	// A grey ramp makes the intended answer unambiguous, and the darkened
	// lower-half copy shifts every entry by a whole ramp step so a mismatched
	// copy cannot land on the right index by luck.
	trueRGB := func(c int) [3]byte { v := byte(16 * c); return [3]byte{v, v, v} }
	dimRGB := func(c int) [3]byte { v := byte(16 * c * 3 / 5); return [3]byte{v, v, v} }

	matrix := core.NewBitmap(side, side, 4)
	paint := func(x, y int, rgb [3]byte) {
		o := y*side*matrix.Channels + x*matrix.Channels
		matrix.Pix[o+0], matrix.Pix[o+1], matrix.Pix[o+2] = rgb[0], rgb[1], rgb[2]
		matrix.Pix[o+3] = 255
	}
	for c := range colorNumber {
		pts, n := tables.SecondaryPaletteModules(c, 0, colorNumber, side, side)
		if n != 2 {
			t.Fatalf("colour %d: %d embedded copies, want 2", c, n)
		}
		for _, pt := range pts[:n] {
			if pt.Y < side/2 {
				paint(pt.X, pt.Y, trueRGB(c))
			} else {
				paint(pt.X, pt.Y, dimRGB(c))
			}
		}
	}

	sym := &core.DecodedSymbol{}
	sym.Meta.NC = 3 // 16 colours
	if ret := readColorPaletteInSecondary(matrix, sym, make([]byte, side*side)); ret != core.Success {
		t.Fatalf("readColorPaletteInSecondary returned %d", ret)
	}

	normPalette := make([]float64, colorNumber*4*spec.ColorPaletteNumber)
	palThs := make([]float64, 3*spec.ColorPaletteNumber)
	// One probe per corner, each carrying that half's own rendering of colour 8.
	probes := []struct {
		name string
		x, y int
		rgb  [3]byte
	}{
		{"upper left", spec.DistanceToBorder + 2, spec.DistanceToBorder - 1, trueRGB(8)},
		{"upper right", side - spec.DistanceToBorder - 3, spec.DistanceToBorder - 1, trueRGB(8)},
		{"lower right", side - spec.DistanceToBorder - 3, side - spec.DistanceToBorder, dimRGB(8)},
		{"lower left", spec.DistanceToBorder + 2, side - spec.DistanceToBorder, dimRGB(8)},
	}
	for _, p := range probes {
		paint(p.x, p.y, p.rgb)
		if got := DecodeModuleHD(matrix, sym.Palette, colorNumber, normPalette, palThs, p.x, p.y); got != 8 {
			t.Errorf("%s: colour 8 classified as %d", p.name, got)
		}
	}
}
