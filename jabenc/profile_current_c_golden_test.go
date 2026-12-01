//go:build jabcode_non_iso_encode

package jabenc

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
			opts := []Option{
				WithProfile(ProfileCurrentC),
				WithColors(colors),
				WithModuleSize(1),
			}
			symbols := 1
			if fields[4] == "-" {
				opts = append(opts, WithECCLevel(eccLevels[0]))
			} else {
				positions := atoiList(t, fields[4])
				symbols = len(positions)
				var versions []image.Point
				for _, v := range strings.Split(fields[5], ",") {
					w, h, _ := strings.Cut(v, "x")
					versions = append(versions, image.Pt(testutil.MustAtoi(t, w), testutil.MustAtoi(t, h)))
				}
				opts = append(opts, WithSymbols(positions, versions, eccLevels))
			}
			r, err := New(opts...).render(payload)
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			got, ok := r.Image.(*image.Paletted)
			if !ok {
				t.Fatalf("encoder image is %T, not paletted", r.Image)
			}
			want := readPNG(t, filepath.Join(dir, fields[0]+".png"))
			// A cascade's primary does not sit at the image origin, and the
			// committed cascades match without an exemption.
			var module image.Point
			var bit int
			if symbols == 1 && r.Mask != spec.DefaultMaskingReference {
				module, bit = partIIOverread(colors, r.SideSize)
			}
			compareModules(t, got, want, module, bit)
		})
	}
}

// partIIOverread returns the primary-symbol module, and the bit of its
// palette index, that the reference writer sets from one bit past its
// metadata. placeMasterMetadataPartII rewrites Part II after choosing a
// non-default mask and loops while the bit index is at most Part I plus Part
// II length, so it reads metadata->data[44] from uninitialized heap memory
// into the next bit position: the high bit of the data module after Part II
// at 4 colors, the low padding bit of the last Part II module at 8. The value
// changes with heap state, so no encoder can reproduce it; the reference
// reader's error correction absorbs it.
func partIIOverread(colors int, side image.Point) (image.Point, int) {
	bitsPerModule := bits.Len(uint(colors)) - 1
	paletteModules := (colors - spec.PaletteFinderColors(colors)) * spec.PaletteCopies(colors)
	count := spec.PrimaryMetadataPart1ModuleNumber + paletteModules + spec.PrimaryMetadataPart2Length/bitsPerModule
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	for c := 1; c <= count; c++ {
		spec.NextMetadataModuleInPrimary(side.Y, side.X, c, &x, &y)
	}
	return image.Pt(x, y), 1 << (bitsPerModule - 1 - spec.PrimaryMetadataPart2Length%bitsPerModule)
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

// compareModules requires every module to match, except that at module the
// palette indices may differ in bit, when bit is not zero.
func compareModules(t *testing.T, got *image.Paletted, want image.Image, module image.Point, bit int) {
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
			if g == w || w.A == 0 {
				continue
			}
			if bit != 0 && image.Pt(x, y) == module && got.Palette.Index(g)^got.Palette.Index(w) == bit {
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
