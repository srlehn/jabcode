package detect

import (
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
)

// A family-restricted locate reaches the adaptive-average retry with no finder
// pattern behind it. retrySeedFinders hands that retry the wanted family's
// patterns, and a family that never scanned - because it was not wanted, or
// because it is not compiled - holds none, so the average is taken over an
// empty slice. The average pass used to index four slots unconditionally and
// panicked there, inside the shared detector rather than inside the
// restriction's own plumbing.
//
// The wanted set below is BSI alone, which is what the decode capabilities for
// `--profile bsi` and `--profile pre-v2-c` produce and what the current-family batch
// narrows to once it has weighed and rejected its own family. It reaches the
// empty seed slice in every build: with the BSI family compiled the family
// scans a current-family symbol and finds nothing, and without it the family is
// dropped before the raw pass and holds nothing either.
func TestFamilyRestrictedLocateAveragesEmptySeeds(t *testing.T) {
	r, err := encode.Render(encode.Config{
		Colors: 8, ModuleSize: 8, SymbolNumber: 1,
		SymbolVersions: []image.Point{image.Pt(5, 5)},
	}, []byte("family-restricted average retry"))
	if err != nil {
		t.Fatalf("render the current-family symbol: %v", err)
	}
	bm := core.BitmapFromImage(r.Image)
	BalanceRGB(bm)
	d := &PrimaryDetector{BM: bm, Ch: BinarizerRGB(bm, nil), Mode: IntensiveDetect}

	found, err := d.locateFinderFamilies(FinderFamilyBSI.Mask(), cpuFinderPassPreparer{bm: bm})
	if err != nil {
		t.Fatalf("BSI-only locate: %v", err)
	}
	if found != 0 {
		t.Fatalf("BSI-only locate on a current-family symbol found %v, want nothing", found)
	}

	// Reaching the retry is the whole point. A locate that returned before it
	// would pass against the crash this test exists for.
	labels := make([]string, 0, len(d.Stats.Passes))
	sawAverage := false
	for _, pass := range d.Stats.Passes {
		labels = append(labels, pass.Label)
		if pass.Label == "avg-RGB retry" {
			sawAverage = true
		}
	}
	if !sawAverage {
		t.Fatalf("locate passes = %v, want the avg-RGB retry among them", labels)
	}
	if d.Stats.RGBAvg != ([3]float32{}) {
		t.Fatalf("average over no finder pattern = %v, want zero", d.Stats.RGBAvg)
	}
}

// TestZeroAverageBinarizationClassifiesNothingBlack pins the mechanism that
// makes the empty-seed average retry safe rather than merely non-fatal.
//
// The average over no finder pattern is zero, and the retry then binarizes on
// it as a flat per-channel black gate. A gate of zero admits nothing: no pixel
// is below it, so no module is black, and both finder signatures are runs of
// dark modules. The pass therefore cannot produce a candidate for the retry
// ladder to act on - it is wasted work, not an invented threshold that could
// admit a false quad. The device twin computes the same zero from the same
// absent rectangles, so this is one algorithm rather than a host quirk.
func TestZeroAverageBinarizationClassifiesNothingBlack(t *testing.T) {
	r, err := encode.Render(encode.Config{
		Colors: 8, ModuleSize: 8, SymbolNumber: 1,
		SymbolVersions: []image.Point{image.Pt(5, 5)},
	}, []byte("zero threshold binarization"))
	if err != nil {
		t.Fatalf("render the current-family symbol: %v", err)
	}
	bm := core.BitmapFromImage(r.Image)
	BalanceRGB(bm)

	adaptive := BinarizerRGB(bm, nil)
	if blackModuleCount(adaptive) == 0 {
		t.Fatal("the adaptive binarization found no black pixel, so the zero case proves nothing")
	}
	zero := BinarizerRGB(bm, []float32{0, 0, 0})
	if got := blackModuleCount(zero); got != 0 {
		t.Fatalf("binarizing on a zero average left %d black pixels, want none", got)
	}
}

func blackModuleCount(ch [3]*core.Bitmap) int {
	count := 0
	for i := range ch[0].Pix {
		if ch[0].Pix[i] == 0 && ch[1].Pix[i] == 0 && ch[2].Pix[i] == 0 {
			count++
		}
	}
	return count
}
