//go:build !js

package read

import (
	"bytes"
	"image"
	"image/color"
	"strconv"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestMetadataErrorReadsAlikeOnBothRoutes holds the CPU and GPU routes to the
// same status and payload for a symbol with one error at each position of its
// Part I and Part II metadata codewords, on the compiled current-family wires.
// A part that ends with failing checks goes to the palette and fixed-pattern
// admission on both routes, so neither route may read a symbol the other
// refuses. Each position's outcome is pinned as well, so a rule that refused
// on both routes alike would still fail the test.
func TestMetadataErrorReadsAlikeOnBothRoutes(t *testing.T) {
	formats := []wire.Encoding{wire.EncodeISO23634}
	if currentCReadEnabled {
		formats = append(formats, wire.EncodeCurrentC)
	}
	defer detect.SetGPURoutesDisabled(false)
	phaseprobe.Enable()
	t.Cleanup(phaseprobe.Disable)
	for _, format := range formats {
		t.Run(format.Variant().String(), func(t *testing.T) {
			testMetadataErrorReadsAlikeOnBothRoutes(t, format)
		})
	}
}

// metadataParityFailures lists, per wire, the positions whose one error
// neither route reads on the test symbol: the metadata code leaves the error
// uncorrected or corrects it to another reading, and no admission saves the
// payload.
var metadataParityFailures = map[wire.Variant]map[string]bool{
	wire.ISO23634: {
		"part1/bit3": true, "part1/bit4": true, "part1/bit5": true,
		"part2/bit11": true, "part2/bit12": true, "part2/bit14": true,
		"part2/bit30": true, "part2/bit32": true, "part2/bit35": true,
	},
	wire.CurrentC: {
		"part1/bit4": true, "part1/bit5": true,
		"part2/bit1": true, "part2/bit14": true, "part2/bit22": true,
	},
}

func testMetadataErrorReadsAlikeOnBothRoutes(t *testing.T, format wire.Encoding) {
	const colors = 8
	payload := bytes.Repeat([]byte("route parity "), 3)
	rendered, err := encode.Render(encode.Config{
		Colors: colors, ModuleSize: 1, ECCLevel: 10, SymbolNumber: 1, Format: format,
	}, payload)
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	want := payload
	if format.Variant() == wire.ISO23634 {
		want = append([]byte("]j1"), payload...)
	}
	clean := metadataParityImage(rendered, rendered.Matrix)
	bounds := clean.Bounds()
	if err := detect.AutomaticGPURouteAvailable(bounds.Dx(), bounds.Dy()); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}

	type flipCase struct {
		name   string
		matrix []byte
	}
	cases := []flipCase{{"clean", rendered.Matrix}}
	for bit := range spec.PrimaryMetadataPart1Length {
		cases = append(cases, flipCase{
			"part1/bit" + strconv.Itoa(bit), withPartIBitFlipped(t, rendered, colors, format.Variant(), bit),
		})
	}
	for bit := range spec.PrimaryMetadataPart2Length {
		cases = append(cases, flipCase{
			"part2/bit" + strconv.Itoa(bit), withPartIIBitFlipped(rendered, colors, bit),
		})
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			img := metadataParityImage(rendered, c.matrix)
			detect.SetGPURoutesDisabled(true)
			cpu, cpuRoute, cpuErr := DecodeWithRouteCapabilities(img, compiledCapabilities())
			detect.SetGPURoutesDisabled(false)
			before := phaseprobe.SnapshotCounts()
			gpu, gpuRoute, gpuErr := DecodeWithRouteCapabilities(img, compiledCapabilities())
			after := phaseprobe.SnapshotCounts()
			if after["upload.frame_base"].Ops == before["upload.frame_base"].Ops {
				t.Fatal("the GPU decode did not take the device route")
			}
			// A read the GPU decodes crosses one upload and one download. A
			// device that refused the reading would send the level to the
			// staged locate, whose per-step transfers show here.
			if gpuErr == nil {
				for label, count := range after {
					ops := count.Ops - before[label].Ops
					want := int64(0)
					if label == "upload.frame_base" || label == "download.primary_result_batch" {
						want = 1
					}
					if (strings.HasPrefix(label, "upload.") || strings.HasPrefix(label, "download.")) &&
						ops != want {
						t.Fatalf("the GPU read crossed %s %d times, want %d", label, ops, want)
					}
				}
			}
			if (cpuErr == nil) != (gpuErr == nil) || !bytes.Equal(cpu, gpu) {
				t.Fatalf("CPU read %q (err %v), GPU read %q (err %v)", cpu, cpuErr, gpu, gpuErr)
			}
			if wantFail := metadataParityFailures[format.Variant()][c.name]; (cpuErr != nil) != wantFail {
				t.Fatalf("both routes decoded=%v, want %v", cpuErr == nil, !wantFail)
			}
			if cpuErr == nil && !bytes.Equal(cpu, want) {
				t.Fatalf("both routes read %q, want %q", cpu, want)
			}
			// A read both routes decode is answered on the same rung: a device
			// that refused the reading would leave it to a later host search,
			// which a real capture need not find. The pyramid level may differ,
			// because the two routes walk the levels in different orders.
			if cpuErr == nil && cpuRoute.Kind != gpuRoute.Kind {
				t.Fatalf("CPU answered on %s level %d, GPU on %s level %d",
					cpuRoute.Kind, cpuRoute.Level, gpuRoute.Kind, gpuRoute.Level)
			}
		})
	}
}

// withPartIBitFlipped flips one Part I codeword bit. A module pair stores
// three codeword bits as the NcColorEncode entry of their value.
func withPartIBitFlipped(t *testing.T, rendered encode.Rendered, colors int, variant wire.Variant, bit int) []byte {
	t.Helper()
	const pairBits = 3
	side := rendered.SideSize
	nc := spec.Log2Int(colors) - 1
	var at [spec.PrimaryMetadataPart1ModuleNumber]int
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	for count := range at {
		at[count] = y*side.X + x
		spec.NextMetadataModuleInPrimary(side.Y, side.X, count+1, &x, &y)
	}
	pair := func(value int) [2]byte {
		return [2]byte{
			byte(tables.NcMetadataColorIndexVariant(tables.NcColorEncode[value][0], nc, variant)),
			byte(tables.NcMetadataColorIndexVariant(tables.NcColorEncode[value][1], nc, variant)),
		}
	}
	matrix := append([]byte(nil), rendered.Matrix...)
	first, second := at[bit/pairBits*2], at[bit/pairBits*2+1]
	for value := range tables.NcColorEncode {
		if pair(value) == [2]byte{matrix[first], matrix[second]} {
			flipped := pair(value ^ 1<<(pairBits-1-bit%pairBits))
			matrix[first], matrix[second] = flipped[0], flipped[1]
			return matrix
		}
	}
	t.Fatal("the Part I pair is not an NcColorEncode entry")
	return nil
}

// withPartIIBitFlipped flips one Part II codeword bit. Part II follows Part I
// and the embedded palettes, and each module stores its palette index's bits
// high bit first, as the encoder places them.
func withPartIIBitFlipped(rendered encode.Rendered, colors, bit int) []byte {
	side := rendered.SideSize
	bits := spec.Log2Int(colors)
	paletteModules := min(colors, spec.PalettePlacementSlots) - spec.PaletteFinderColors(colors)
	module := spec.PrimaryMetadataPart1ModuleNumber + paletteModules*spec.PaletteCopies(colors) + bit/bits
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	for count := 1; count <= module; count++ {
		spec.NextMetadataModuleInPrimary(side.Y, side.X, count, &x, &y)
	}
	matrix := append([]byte(nil), rendered.Matrix...)
	matrix[y*side.X+x] ^= 1 << (bits - 1 - bit%bits)
	return matrix
}

// metadataParityImage draws a module matrix large enough for the automatic
// GPU route, with a white quiet zone.
func metadataParityImage(rendered encode.Rendered, matrix []byte) image.Image {
	const quiet, minSide = 4, 1100
	side := rendered.SideSize
	module := (minSide + side.X - 1) / side.X
	width, height := (side.X+2*quiet)*module, (side.Y+2*quiet)*module
	img := image.NewNRGBA(image.Rect(0, 0, width, height))
	for at := 0; at < len(img.Pix); at += 4 {
		img.Pix[at], img.Pix[at+1], img.Pix[at+2], img.Pix[at+3] = 255, 255, 255, 255
	}
	for my := range side.Y {
		for mx := range side.X {
			rgb := rendered.Palette[int(matrix[my*side.X+mx])*3:]
			c := color.NRGBA{rgb[0], rgb[1], rgb[2], 255}
			for py := range module {
				for px := range module {
					img.SetNRGBA((quiet+mx)*module+px, (quiet+my)*module+py, c)
				}
			}
		}
	}
	return img
}
