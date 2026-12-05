//go:build jabharness

package decode

import (
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"testing"

	_ "github.com/kolesa-team/go-webp/v2/webp"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/testutil"
)

// berLoadImage decodes a capture fixture (png/jpeg/webp).
func berLoadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

// berLocateAndSample runs the standard pre-decode chain on img and samples at
// the given side size from the located finder quad, mirroring detectPrimary's
// sampling branch. Returns nil when finders or the sample fail.
func berLocateAndSample(img image.Image, side image.Point) (*core.Bitmap, image.Point) {
	bm := core.BitmapFromImage(img)
	detect.BalanceRGB(bm)
	ch := detect.BinarizerRGB(bm, nil)
	d := &detect.PrimaryDetector{BM: bm, Ch: ch, Mode: detect.IntensiveDetect}
	if !d.LocateFinders() {
		return nil, image.Point{}
	}
	est := detect.CalculateSideSize(bm, d.FPs)
	if side.X <= 0 || side.Y <= 0 {
		side = est
	}
	pt := core.PerspectiveTransform(d.FPs[0].Center, d.FPs[1].Center, d.FPs[2].Center, d.FPs[3].Center, side)
	var matrix *core.Bitmap
	if d.PrintDetected() {
		matrix = detect.SampleSymbolOffset(bm, pt, side, detect.SearchChannelOffsets(bm, pt, side))
	} else {
		matrix = detect.SampleSymbol(bm, pt, side)
	}
	return matrix, est
}

var (
	berColorPrefix = regexp.MustCompile(`^(\d+)c_`)
	berVersionTag  = regexp.MustCompile(`_v(\d+)_`)
)

// berColorCount parses the <N>c_ colour-count prefix every corpus file name
// carries, or returns 0.
func berColorCount(name string) int {
	m := berColorPrefix.FindStringSubmatch(filepath.Base(name))
	if m == nil {
		return 0
	}
	colors, _ := strconv.Atoi(m[1])
	return colors
}

// berTruth is one colour count's true module grid plus the decode-side layout
// derived from it.
type berTruth struct {
	colors  int
	side    image.Point
	matrix  []byte // masked module colour indices, row-major
	meta    core.Metadata
	dataMap []byte // 1 = reserved, complete (metadata, palette, finder, alignment)
}

// berTruthFromSource reads the true module grid straight from a source
// symbol: a paletted PNG without quiet zone whose palette order is the
// encoder's colour-index order, so the index under each module centre is that
// module's true colour whatever wire format wrote it, and nothing is
// re-encoded. The square side comes from the _v<N>_ version tag. Mask, colour
// mode and the complete dataMap come from replaying the metadata walk on the
// grid.
func berTruthFromSource(t *testing.T, path string, colors int) berTruth {
	m := berVersionTag.FindStringSubmatch(filepath.Base(path))
	if m == nil {
		t.Fatalf("%s: no _v<N>_ version tag", path)
	}
	version, _ := strconv.Atoi(m[1])
	size := spec.VersionToSize(version)
	side := image.Pt(size, size)
	img, err := berLoadImage(path)
	if err != nil {
		t.Fatalf("load %s: %v", path, err)
	}
	src, ok := img.(*image.Paletted)
	if !ok {
		t.Fatalf("%s: %T is not paletted", path, img)
	}
	b := src.Bounds()
	ms := b.Dx() / side.X
	if ms < 1 || b.Dx() != ms*side.X || b.Dy() != ms*side.Y {
		t.Fatalf("%s: %v is not a whole number of %v modules", path, b.Size(), side)
	}
	matrix := make([]byte, side.X*side.Y)
	bm := core.NewBitmap(side.X, side.Y, 4)
	for y := range side.Y {
		for x := range side.X {
			i := y*side.X + x
			matrix[i] = src.ColorIndexAt(b.Min.X+x*ms+ms/2, b.Min.Y+y*ms+ms/2)
			c := color.NRGBAModel.Convert(src.Palette[matrix[i]]).(color.NRGBA)
			bm.Pix[i*4+0], bm.Pix[i*4+1], bm.Pix[i*4+2], bm.Pix[i*4+3] = c.R, c.G, c.B, 255
		}
	}
	sym := &core.DecodedSymbol{SideSize: side}
	dataMap := make([]byte, side.X*side.Y)
	x, y, count := spec.PrimaryMetadataX, spec.PrimaryMetadataY, 0
	if partIRet, _ := DecodePrimaryMetadataPartI(bm, sym, dataMap, &count, &x, &y); partIRet != core.Success {
		t.Fatalf("%dc: Part I failed on the true matrix", colors)
	}
	if ReadColorPaletteInPrimary(bm, sym, dataMap, &count, &x, &y) != core.Success {
		t.Fatalf("%dc: palette read failed on the true matrix", colors)
	}
	colorNumber := 1 << (sym.Meta.NC + 1)
	if colorNumber != colors {
		t.Fatalf("%dc: true matrix reads Nc=%d", colors, sym.Meta.NC)
	}
	copies := spec.PaletteCopies(colorNumber)
	normPalette := make([]float64, colorNumber*4*copies)
	NormalizeColorPalette(sym, normPalette, colorNumber)
	palThs := make([]float64, 3*spec.ColorPaletteNumber)
	for i := range copies {
		th := PaletteThreshold(sym.Palette[colorNumber*3*i:], colorNumber)
		palThs[i*3+0], palThs[i*3+1], palThs[i*3+2] = th[0], th[1], th[2]
	}
	if partIIRet, _ := DecodePrimaryMetadataPartII(bm, sym, dataMap, normPalette, palThs, &count, &x, &y); partIIRet <= 0 {
		t.Fatalf("%dc: Part II failed on the true matrix", colors)
	}
	fillDataMap(dataMap, side.X, side.Y, 0)
	return berTruth{colors: colors, side: side, matrix: matrix, meta: sym.Meta, dataMap: dataMap}
}

// berCapturedPalette reads the embedded palette copies from a captured sample
// with the colour mode forced to the known truth when Part I misreads (all
// fixtures here are known non-default symbols).
func berCapturedPalette(matrix *core.Bitmap, side image.Point, trueNC int) (*core.DecodedSymbol, bool) {
	sym := &core.DecodedSymbol{SideSize: side}
	dataMap := make([]byte, side.X*side.Y)
	x, y, count := spec.PrimaryMetadataX, spec.PrimaryMetadataY, 0
	ret, _ := DecodePrimaryMetadataPartI(matrix, sym, dataMap, &count, &x, &y)
	partIOK := ret == core.Success && sym.Meta.NC == trueNC
	if !partIOK {
		sym.Meta.NC = trueNC
		x, y, count = spec.PrimaryMetadataX, spec.PrimaryMetadataY, 0
		for count < spec.PrimaryMetadataPart1ModuleNumber {
			count++
			spec.NextMetadataModuleInPrimary(side.Y, side.X, count, &x, &y)
		}
	}
	if ReadColorPaletteInPrimary(matrix, sym, dataMap, &count, &x, &y) != core.Success {
		return nil, partIOK
	}
	return sym, partIOK
}

// berFinderRegistration scores the sample against the true matrix over the
// four finder 5x5 neighbourhoods, classified against the captured palette's
// first copy in absolute RGB (the decoder's own view of the symbol).
func berFinderRegistration(matrix *core.Bitmap, truth berTruth, pal []byte) (mismatch, total int) {
	cx := [4]int{spec.DistanceToBorder - 1, truth.side.X - spec.DistanceToBorder, truth.side.X - spec.DistanceToBorder, spec.DistanceToBorder - 1}
	cy := [4]int{spec.DistanceToBorder - 1, spec.DistanceToBorder - 1, truth.side.Y - spec.DistanceToBorder, truth.side.Y - spec.DistanceToBorder}
	bpp := matrix.Channels
	for corner := range 4 {
		for dy := -2; dy <= 2; dy++ {
			for dx := -2; dx <= 2; dx++ {
				x, y := cx[corner]+dx, cy[corner]+dy
				if x < 0 || y < 0 || x >= truth.side.X || y >= truth.side.Y {
					continue
				}
				off := y*matrix.Width*bpp + x*bpp
				best, bi := math.Inf(1), 0
				for i := range truth.colors {
					dr := float64(matrix.Pix[off+0]) - float64(pal[i*3+0])
					dg := float64(matrix.Pix[off+1]) - float64(pal[i*3+1])
					db := float64(matrix.Pix[off+2]) - float64(pal[i*3+2])
					if d := dr*dr + dg*dg + db*db; d < best {
						best, bi = d, i
					}
				}
				total++
				if byte(bi) != truth.matrix[y*truth.side.X+x] {
					mismatch++
				}
			}
		}
	}
	return mismatch, total
}

// TestDataModuleBERExperiment measures, on every high-colour fixture of the
// capture corpus, how many data modules and bits the decoder's own
// captured-palette classification gets wrong against the source symbol's
// true grid, which separates sampling errors from colours that cannot be
// told apart. It forces the true side onto the located quad, reports finder
// registration against the captured palette, and compares module indices and
// bits. The mask XORs out identically on both sides, so masked and demasked
// comparisons are the same; the demask call is kept to match the decode
// path. Sources are the zero-error controls; decoding rows calibrate the
// correctable range. Temporary diagnostic, not part of any gate.
func TestDataModuleBERExperiment(t *testing.T) {
	dir := testutil.CapturePath(t)
	sources, err := filepath.Glob(filepath.Join(dir, "source", "*.png"))
	if err != nil {
		t.Fatalf("glob sources: %v", err)
	}
	truths := map[int]berTruth{}
	for _, path := range sources {
		if colors := berColorCount(path); colors > 8 {
			truths[colors] = berTruthFromSource(t, path, colors)
		}
	}
	if len(truths) == 0 {
		t.Skipf("no high-colour source symbols under %s", filepath.Join(dir, "source"))
	}
	type berCase struct {
		rel    string
		colors int
	}
	var cases []berCase
	err = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		if colors := berColorCount(path); truths[colors].colors != 0 {
			rel, err := filepath.Rel(dir, path)
			if err != nil {
				return err
			}
			cases = append(cases, berCase{rel, colors})
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk %s: %v", dir, err)
	}
	for _, c := range cases {
		img, err := berLoadImage(filepath.Join(dir, c.rel))
		if err != nil {
			t.Errorf("load %s: %v", c.rel, err)
			continue
		}
		truth := truths[c.colors]
		matrix, est := berLocateAndSample(img, truth.side)
		if matrix == nil {
			t.Logf("%s: no finders or sample failed", c.rel)
			continue
		}
		sym, partIOK := berCapturedPalette(matrix, truth.side, truth.meta.NC)
		if sym == nil {
			t.Logf("%s: captured palette walk failed", c.rel)
			continue
		}
		mism, tot := berFinderRegistration(matrix, truth, sym.Palette[:c.colors*3])
		t.Logf("%s: est side %v (true %v), partI ok=%v, finder registration %d/%d mismatched",
			c.rel, est, truth.side, partIOK, mism, tot)

		colorNumber := c.colors
		copies := spec.PaletteCopies(colorNumber)
		normPalette := make([]float64, colorNumber*4*copies)
		NormalizeColorPalette(sym, normPalette, colorNumber)
		palThs := make([]float64, 3*spec.ColorPaletteNumber)
		for i := range copies {
			th := PaletteThreshold(sym.Palette[colorNumber*3*i:], colorNumber)
			palThs[i*3+0], palThs[i*3+1], palThs[i*3+2] = th[0], th[1], th[2]
		}
		dataMap := make([]byte, len(truth.dataMap))
		copy(dataMap, truth.dataMap)
		capRaw := readRawModuleData(matrix, sym, dataMap, normPalette, palThs)

		trueRaw := make([]byte, 0, len(capRaw))
		for j := 0; j < truth.side.X; j++ {
			for i := 0; i < truth.side.Y; i++ {
				if truth.dataMap[i*truth.side.X+j] == 0 {
					trueRaw = append(trueRaw, truth.matrix[i*truth.side.X+j])
				}
			}
		}
		if len(capRaw) != len(trueRaw) {
			t.Errorf("%s: raw length %d vs truth %d", c.rel, len(capRaw), len(trueRaw))
			continue
		}
		demaskSymbol(capRaw, dataMap, truth.side, truth.meta.MaskType, colorNumber)
		demaskSymbol(trueRaw, dataMap, truth.side, truth.meta.MaskType, colorNumber)

		bitsPerModule := truth.meta.NC + 1
		capBits := rawModuleData2RawData(capRaw, bitsPerModule)
		trueBits := rawModuleData2RawData(trueRaw, bitsPerModule)
		moduleErr, bitErr := 0, 0
		for i := range capRaw {
			if capRaw[i] != trueRaw[i] {
				moduleErr++
			}
		}
		for i := range capBits {
			if capBits[i] != trueBits[i] {
				bitErr++
			}
		}
		wc, wr := truth.meta.ECL.X, truth.meta.ECL.Y
		t.Logf("%s: %d data modules, module error %.4f (%d), bit error %.4f (%d of %d), ecc wc/wr %d/%d",
			c.rel, len(capRaw),
			float64(moduleErr)/float64(len(capRaw)), moduleErr,
			float64(bitErr)/float64(len(capBits)), bitErr, len(capBits), wc, wr)
	}
}
