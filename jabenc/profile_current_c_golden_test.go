//go:build jabcode_non_iso_encode

package jabenc_test

import (
	"image"
	"image/color"
	"image/png"
	"math/bits"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/testutil"
	"github.com/srlehn/jabcode/jabenc"
)

// TestCurrentCProfileMatchesReferenceWriter holds the current-C profile to
// the unmodified Fraunhofer jabcodeWriter, which is the whole point of the
// profile: readers of that lineage accept its output and nothing else. Every
// case is rendered at module size 1, so one pixel is one module, and compared
// by color rather than by PNG bytes, because the two writers store different
// PNG pixel formats. The reference leaves the gaps between docked symbols
// transparent; they hold no modules and are not compared.
func TestCurrentCProfileMatchesReferenceWriter(t *testing.T) {
	dir := testutil.TestdataPath("current_c_writer")
	manifest, err := os.ReadFile(filepath.Join(dir, "cases.txt"))
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	for line := range strings.Lines(string(manifest)) {
		fields := strings.Fields(line)
		if len(fields) == 0 || strings.HasPrefix(fields[0], "#") {
			continue
		}
		if len(fields) != 6 {
			t.Fatalf("malformed case %q", line)
		}
		t.Run(fields[0], func(t *testing.T) {
			payload, err := os.ReadFile(filepath.Join(dir, fields[1]))
			if err != nil {
				t.Fatalf("read payload: %v", err)
			}
			colors := testutil.MustAtoi(t, fields[2])
			eccLevels := atoiList(t, fields[3])
			opts := []jabenc.Option{
				jabenc.WithProfile(jabenc.ProfileCurrentC),
				jabenc.WithColors(colors),
				jabenc.WithModuleSize(1),
			}
			symbols := 1
			if fields[4] == "-" {
				opts = append(opts, jabenc.WithECCLevel(eccLevels[0]))
			} else {
				positions := atoiList(t, fields[4])
				symbols = len(positions)
				var versions []image.Point
				for _, v := range strings.Split(fields[5], ",") {
					w, h, _ := strings.Cut(v, "x")
					versions = append(versions, image.Pt(testutil.MustAtoi(t, w), testutil.MustAtoi(t, h)))
				}
				opts = append(opts, jabenc.WithSymbols(positions, versions, eccLevels))
			}
			got, err := jabenc.New(opts...).Encode(payload)
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			want := readPNG(t, filepath.Join(dir, fields[0]+".png"))
			exempt := image.Pt(-1, -1)
			defaultMode := colors == 8 && (eccLevels[0] == 0 || eccLevels[0] == spec.DefaultECCLevel)
			if symbols == 1 && !defaultMode {
				exempt = partIIOverflowModule(colors, want.Bounds().Size())
			}
			compareModules(t, got, want, exempt)
		})
	}
}

// partIIOverflowModule returns the primary-symbol module the reference
// writer sets from one bit past its metadata. placeMasterMetadataPartII
// rewrites Part II after choosing a non-default mask and loops while the bit
// index is at most Part I plus Part II length, so it reads metadata->data[44]
// from uninitialized heap memory into the module holding that bit: the high
// bit of the data module after Part II at 4 colors, the low padding bit of
// the last Part II module at 8. The value changes with heap state, so no
// encoder can reproduce it; the reference reader's error correction absorbs it.
func partIIOverflowModule(colors int, side image.Point) image.Point {
	bitsPerModule := bits.Len(uint(colors)) - 1
	paletteModules := (colors - spec.PaletteFinderColors(colors)) * spec.PaletteCopies(colors)
	count := spec.PrimaryMetadataPart1ModuleNumber + paletteModules + spec.PrimaryMetadataPart2Length/bitsPerModule
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	for c := 1; c <= count; c++ {
		spec.NextMetadataModuleInPrimary(side.Y, side.X, c, &x, &y)
	}
	return image.Pt(x, y)
}

func atoiList(t *testing.T, s string) []int {
	t.Helper()
	var values []int
	for _, field := range strings.Split(s, ",") {
		values = append(values, testutil.MustAtoi(t, field))
	}
	return values
}

func readPNG(t *testing.T, path string) image.Image {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	return img
}

func compareModules(t *testing.T, got, want image.Image, exempt image.Point) {
	t.Helper()
	gb, wb := got.Bounds(), want.Bounds()
	if gb.Size() != wb.Size() {
		t.Fatalf("size %v, reference writer %v", gb.Size(), wb.Size())
	}
	mismatches := 0
	for y := range wb.Dy() {
		for x := range wb.Dx() {
			g := color.NRGBAModel.Convert(got.At(gb.Min.X+x, gb.Min.Y+y))
			w := color.NRGBAModel.Convert(want.At(wb.Min.X+x, wb.Min.Y+y)).(color.NRGBA)
			if g == w || w.A == 0 || image.Pt(x, y) == exempt {
				continue
			}
			if mismatches == 0 {
				t.Errorf("first differing module (%d,%d): %v, reference writer %v", x, y, g, w)
			}
			mismatches++
		}
	}
	if mismatches > 0 {
		t.Errorf("%d of %d modules differ", mismatches, wb.Dx()*wb.Dy())
	}
}
