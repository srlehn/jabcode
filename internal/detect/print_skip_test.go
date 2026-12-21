package detect

import (
	"image"
	"image/color"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
)

// grainedCode is a code with a share grain of its pixels turned white, as
// coarse print grain or dropout leaves it.
func grainedCode(t *testing.T, grain float64) *image.NRGBA {
	t.Helper()
	code, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 8, SymbolNumber: 1}, []byte("print grain"))
	if err != nil {
		t.Fatal(err)
	}
	b := code.Bounds()
	img := image.NewNRGBA(b)
	rng := rand.New(rand.NewPCG(1, 2))
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			c := color.NRGBAModel.Convert(code.At(x, y)).(color.NRGBA)
			if rng.Float64() < grain {
				c = color.NRGBA{R: 255, G: 255, B: 255, A: 255}
			}
			img.SetNRGBA(x, y, c)
		}
	}
	return img
}

func ladderPasses(t *testing.T, img image.Image, skip bool) []string {
	t.Helper()
	bm := core.BitmapFromImage(img)
	BalanceRGB(bm)
	ch, ok := BinarizerRGBUntil(bm, nil, nil)
	if !ok {
		t.Fatal("binarization failed")
	}
	d := &PrimaryDetector{BM: bm, Ch: ch, Mode: IntensiveDetect, SkipPrintPasses: skip}
	d.LocateFinderFamilies(FinderFamilyCurrent.Mask())
	var labels []string
	for _, pass := range d.Stats.Passes {
		labels = append(labels, pass.Label)
	}
	return labels
}

// A ladder that skips the print passes runs every other pass it ran before,
// the descreen passes included, and stops where the print binarizations would
// start.
func TestSkipPrintPassesEndsTheLadderBeforeThePrintBinarizations(t *testing.T) {
	// Grain this heavy leaves finder-like runs and no confirmed pattern on any
	// pass, so the full ladder walks through descreen into the print passes.
	img := grainedCode(t, 0.6)
	isPrint := func(label string) bool { return strings.HasPrefix(label, "print") }
	full, skipped := ladderPasses(t, img, false), ladderPasses(t, img, true)
	first := slices.IndexFunc(full, isPrint)
	if first < 0 {
		t.Fatalf("the full ladder ran no print pass: %q", full)
	}
	if !slices.Equal(skipped, full[:first]) {
		t.Errorf("ladder without print passes = %q, want %q", skipped, full[:first])
	}
}
