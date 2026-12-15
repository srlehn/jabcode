//go:build !js

package detect

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"regexp"
	"slices"
	"strconv"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestGPUMetadataPayloadParams(t *testing.T) {
	for _, side := range []image.Point{
		image.Pt(spec.MinSideSize, spec.MinSideSize),
		image.Pt(spec.MaxSideSize, spec.MaxSideSize),
	} {
		for _, variant := range []wire.Variant{wire.ISO23634, wire.CurrentC} {
			params := gpuMetadataParams(side, variant)
			word := func(index int) int {
				return int(binary.LittleEndian.Uint32(params[index*4:]))
			}
			defaultECL := spec.ECCWeights[spec.DefaultECCLevel]
			if word(gpuMetadataParamDefaultWC) != defaultECL[0] ||
				word(gpuMetadataParamDefaultWR) != defaultECL[1] ||
				word(gpuMetadataParamDefaultMask) != spec.DefaultMaskingReference {
				t.Fatalf("side %v variant %d: default payload control is incomplete", side, variant)
			}
			wantGenerator := 0
			if !variant.UsesISO23634Base() {
				wantGenerator = gpuPayloadGeneratorLCG
			}
			if word(gpuMetadataParamGenerator) != wantGenerator {
				t.Fatalf("side %v variant %d: generator %d, want %d",
					side, variant, word(gpuMetadataParamGenerator), wantGenerator)
			}
			vx, vy := spec.SizeToVersion(side.X)-1, spec.SizeToVersion(side.Y)-1
			if word(gpuMetadataParamPayloadAPNumX) != tables.APNum[vx] ||
				word(gpuMetadataParamPayloadAPNumY) != tables.APNum[vy] {
				t.Fatalf("side %v variant %d: alignment counts disagree", side, variant)
			}
			for i, position := range tables.APPos[vx] {
				if word(gpuMetadataParamPayloadAPPosX+i) != position {
					t.Fatalf("side %v variant %d: x position %d = %d, want %d",
						side, variant, i, word(gpuMetadataParamPayloadAPPosX+i), position)
				}
			}
		}
	}
}

func TestGPUMetadataStaticTablesRebuildHostParams(t *testing.T) {
	static := gpuMetadataStaticData()
	variants := []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC}
	for _, variant := range variants {
		profile := int(gpuMetadataProfile(variant))
		for _, side := range []image.Point{
			image.Pt(spec.MinSideSize, spec.MinSideSize),
			image.Pt(81, 85),
			image.Pt(spec.MaxSideSize, spec.MaxSideSize),
		} {
			got := make([]byte, gpuMetadataParamWords*4)
			copy(got, static[profile*len(got):(profile+1)*len(got)])
			put := func(word int, value uint32) {
				binary.LittleEndian.PutUint32(got[word*4:], value)
			}
			vx, vy := spec.SizeToVersion(side.X)-1, spec.SizeToVersion(side.Y)-1
			put(gpuMetadataParamSideX, uint32(side.X))
			put(gpuMetadataParamSideY, uint32(side.Y))
			put(gpuMetadataParamPayloadAPNumX,
				binary.LittleEndian.Uint32(static[(gpuMetadataStaticAPNumBase+vx)*4:]))
			put(gpuMetadataParamPayloadAPNumY,
				binary.LittleEndian.Uint32(static[(gpuMetadataStaticAPNumBase+vy)*4:]))
			for at := range len(tables.APPos[0]) {
				put(gpuMetadataParamPayloadAPPosX+at, binary.LittleEndian.Uint32(
					static[(gpuMetadataStaticAPPosBase+vx*len(tables.APPos[0])+at)*4:]))
				put(gpuMetadataParamPayloadAPPosY+at, binary.LittleEndian.Uint32(
					static[(gpuMetadataStaticAPPosBase+vy*len(tables.APPos[0])+at)*4:]))
			}
			want := gpuMetadataParams(side, variant)
			if !bytes.Equal(got, want[:]) {
				t.Fatalf("variant %d side %v: retained metadata tables disagree", variant, side)
			}
		}
	}
}

func TestGPUMetadataLDPCRowBound(t *testing.T) {
	for _, variant := range []wire.Variant{wire.ISO23634, wire.CurrentC} {
		for _, build := range []func(wire.Variant) (gpuLDPCPlan, error){
			gpuMetadataPartIPlan,
			gpuMetadataPartIIPlan,
		} {
			plan, err := build(variant)
			if err != nil {
				t.Fatalf("variant %d: metadata plan: %v", variant, err)
			}
			if len(plan.rows) > gpuMetadataLDPCRowWords || len(plan.tailRows) != 0 {
				t.Fatalf("variant %d: metadata rows %d+%d exceed %d words",
					variant, len(plan.rows), len(plan.tailRows), gpuMetadataLDPCRowWords)
			}
		}
	}
	// The row constructor writes each historical graph as its rows times half
	// its length, so a graph past the stride overwrites the next one and the
	// metadata of every longer code then fails correction on the device.
	for _, length := range gpuHistoricalMetadataLengths {
		layout, ok := ecc.ParityRows(2, 0, length, wire.BSI)
		if !ok {
			t.Fatalf("host metadata rows for length %d are unavailable", length)
		}
		if words := layout.Height * (length / 2); words > gpuMetadataLDPCRowWords {
			t.Errorf("historical metadata length %d takes %d row words, stride is %d",
				length, words, gpuMetadataLDPCRowWords)
		}
	}
	for name, source := range map[string]string{
		"metadata_rows":         metadataRowsWGSL,
		"metadata_ldpc_control": metadataLDPCControlWGSL,
	} {
		if got := wgslUintConstant(t, source, "ROW_SET_WORDS"); got != gpuMetadataLDPCRowWords {
			t.Errorf("%s row stride = %d, want %d", name, got, gpuMetadataLDPCRowWords)
		}
	}
}

// gpuHistoricalMetadataLengths lists every Part II and Part III code length
// the historical families can produce, in the shader's retained-set order.
var gpuHistoricalMetadataLengths = [...]int{10, 12, 14, 16, 18, 20, 24, 28, 32, 34, 36, 40, 42, 44, 48, 52, 60}

// TestGPUMetadataRowSetsMatchHost reads back every parity graph the device
// retains and holds it to the host decoder's matrix for each code the
// correction control sends there. The source masks can all be right while a
// graph outgrows its set or lands in the wrong one, and that corrupts another
// code's metadata correction on the device and nowhere else.
func TestGPUMetadataRowSetsMatchHost(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, 64, 64)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU metadata test device: %v", err)
		}
	})
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	if err := resident.recordMetadataRows(recorder); err != nil {
		_ = recorder.Close()
		t.Fatal(err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatal(err)
	}
	raw := make([]byte, resident.metadataRows.Size())
	if err := resident.metadataRows.Download(raw); err != nil {
		t.Fatal(err)
	}

	type code struct {
		set     int
		length  int
		variant wire.Variant
	}
	// Historical Part I shares the current six-bit graph in set 2.
	codes := []code{
		{0, 6, wire.ISO23634}, {1, 38, wire.ISO23634},
		{2, 6, wire.CurrentC}, {3, 38, wire.CurrentC},
		{2, 6, wire.BSI}, {2, 6, wire.PreV2C},
	}
	for i, length := range gpuHistoricalMetadataLengths {
		codes = append(codes, code{4 + i, length, wire.BSI}, code{4 + i, length, wire.PreV2C})
	}
	for _, c := range codes {
		layout, ok := ecc.ParityRows(2, 0, c.length, c.variant)
		if !ok {
			t.Fatalf("variant %d length %d: host metadata rows are unavailable", c.variant, c.length)
		}
		// The shape the correction control publishes for this length.
		height, degree := c.length/2, c.length/2
		if c.length == 6 {
			degree = 4
		}
		if layout.Height != height || layout.Degree > degree {
			t.Fatalf("variant %d length %d: host graph %dx%d does not fit the device's %dx%d",
				c.variant, c.length, layout.Height, layout.Degree, height, degree)
		}
		for row := range height {
			want := make([]uint32, 0, degree)
			for _, column := range layout.Rows[row*layout.Degree : (row+1)*layout.Degree] {
				if column != ecc.ParityRowPad {
					want = append(want, column)
				}
			}
			for len(want) < degree {
				want = append(want, ecc.ParityRowPad)
			}
			for slot, column := range want {
				at := (c.set*gpuMetadataLDPCRowWords + row*degree + slot) * 4
				if got := binary.LittleEndian.Uint32(raw[at:]); got != column {
					t.Fatalf("variant %d length %d set %d row %d slot %d = %#x, want %#x",
						c.variant, c.length, c.set, row, slot, got, column)
				}
			}
		}
	}
}

func TestGPUMetadataResidentRowMasks(t *testing.T) {
	tests := []struct {
		name    string
		variant wire.Variant
		length  int
	}{
		{name: "ISO_PART1", variant: wire.ISO23634, length: 6},
		{name: "ISO_PART2", variant: wire.ISO23634, length: 38},
		{name: "CURRENT_PART1", variant: wire.CurrentC, length: 6},
		{name: "CURRENT_PART2", variant: wire.CurrentC, length: 38},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			layout, ok := ecc.ParityRows(2, 0, test.length, test.variant)
			if !ok {
				t.Fatal("host metadata rows are unavailable")
			}
			block := regexp.MustCompile(
				`(?s)const ` + test.name + ` = array<u32, [0-9]+>\((.*?)\);`,
			).FindStringSubmatch(metadataRowsWGSL)
			if len(block) != 2 {
				t.Fatal("shader metadata masks are unavailable")
			}
			words := regexp.MustCompile(`0x([0-9a-f]+)u`).FindAllStringSubmatch(block[1], -1)
			if len(words) != layout.Height*2 {
				t.Fatalf("mask words = %d, want %d", len(words), layout.Height*2)
			}
			for row := range layout.Height {
				var want uint64
				for _, column := range layout.Rows[row*layout.Degree : (row+1)*layout.Degree] {
					want |= uint64(1) << column
				}
				for half := range 2 {
					got, err := strconv.ParseUint(words[row*2+half][1], 16, 32)
					if err != nil {
						t.Fatalf("parse row %d half %d: %v", row, half, err)
					}
					if uint32(got) != uint32(want>>uint(half*32)) {
						t.Fatalf("row %d half %d = %#x, want %#x",
							row, half, got, uint32(want>>uint(half*32)))
					}
				}
			}
		})
	}
}

func TestGPUHistoricalMetadataResidentRowMasks(t *testing.T) {
	block := regexp.MustCompile(
		`(?s)const HIST_ROWS = array<vec2<u32>, [0-9]+>\((.*?)\);`,
	).FindStringSubmatch(metadataRowsHistoricalWGSL)
	if len(block) != 2 {
		t.Fatal("historical shader metadata masks are unavailable")
	}
	words := regexp.MustCompile(`0x([0-9a-f]+)u`).FindAllStringSubmatch(block[1], -1)
	offset := 0
	for _, length := range gpuHistoricalMetadataLengths {
		layout, ok := ecc.ParityRows(2, 0, length, wire.BSI)
		if !ok {
			t.Fatalf("host metadata rows for length %d are unavailable", length)
		}
		for row := range layout.Height {
			var want uint64
			for _, column := range layout.Rows[row*layout.Degree : (row+1)*layout.Degree] {
				if column != ecc.ParityRowPad {
					want |= uint64(1) << column
				}
			}
			for half := range 2 {
				at := (offset+row)*2 + half
				if at >= len(words) {
					t.Fatalf("historical metadata masks stop at length %d row %d", length, row)
				}
				got, err := strconv.ParseUint(words[at][1], 16, 32)
				if err != nil {
					t.Fatalf("parse length %d row %d half %d: %v", length, row, half, err)
				}
				if uint32(got) != uint32(want>>uint(half*32)) {
					t.Fatalf("length %d row %d half %d = %#x, want %#x",
						length, row, half, got, uint32(want>>uint(half*32)))
				}
			}
		}
		offset += layout.Height
	}
	if offset*2 != len(words) {
		t.Fatalf("historical metadata mask words = %d, want %d", len(words), offset*2)
	}
}

// hostMetadataWalk runs the host's metadata strip over a sampled grid and
// reports what the device stages report, so the two can be compared without the
// test reimplementing either side.
func hostMetadataWalk(t *testing.T, matrix *core.Bitmap, variant wire.Variant) gpuMetadataWalk {
	t.Helper()
	symbol := &core.DecodedSymbol{
		SideSize:    image.Pt(matrix.Width, matrix.Height),
		WireVariant: variant,
	}
	dataMap := make([]byte, matrix.Width*matrix.Height)
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	count := 0
	ret, syndromeOK := decode.DecodePrimaryMetadataPartI(matrix, symbol, dataMap, &count, &x, &y)
	defaulted := ret == decode.MetadataFailed
	if defaulted {
		// The host's own ladder: default metadata, the walk restarted at the
		// strip's beginning, and no Part II. The device does the same, so the
		// comparison has to follow it rather than stop here.
		x, y = spec.PrimaryMetadataX, spec.PrimaryMetadataY
		count = 0
		clear(dataMap)
		decode.LoadDefaultPrimaryMetadata(matrix, symbol)
	} else if ret != core.Success {
		t.Fatalf("host Part I failed on the sampled grid: %d", ret)
	}
	if got := decode.ReadColorPaletteInPrimary(matrix, symbol, dataMap, &count, &x, &y); got < 0 {
		t.Fatalf("host palette read failed on the sampled grid: %d", got)
	}
	colors := 1 << (symbol.Meta.NC + 1)
	copies := spec.PaletteCopies(colors)
	walk := gpuMetadataWalk{
		NC: symbol.Meta.NC, Colors: colors, PartISyndromeOK: syndromeOK,
		Defaulted:  defaulted,
		Palette:    symbol.Palette,
		Normalized: make([]float64, colors*4*copies),
		Thresholds: make([]float64, 3*spec.ColorPaletteNumber),
	}
	decode.NormalizeColorPalette(symbol, walk.Normalized, colors)
	for copy := range copies {
		threshold := decode.PaletteThreshold(symbol.Palette[colors*3*copy:], colors)
		walk.Thresholds[copy*3+0] = threshold[0]
		walk.Thresholds[copy*3+1] = threshold[1]
		walk.Thresholds[copy*3+2] = threshold[2]
	}
	if defaulted {
		// A default-mode symbol has no Part II, and the device reports no shape
		// for one either: the caller takes the format's constants.
		walk.ModuleCount = count
		walk.PartISyndromeOK = false
		return walk
	}
	ret, partII := decode.DecodePrimaryMetadataPartII(
		matrix, symbol, dataMap, walk.Normalized, walk.Thresholds, &count, &x, &y)
	walk.ModuleCount = count
	walk.PartIISyndromeOK = partII
	walk.Rejected = ret != core.Success
	walk.SideVersion = symbol.Meta.SideVersion
	walk.ECL = symbol.Meta.ECL
	walk.MaskType = symbol.Meta.MaskType
	return walk
}

// comparePaletteWalk holds the device's palette and everything derived from it
// to the host's. The palette bytes and the thresholds are integer arithmetic on
// both sides and must be exact; only the normalized entries are a float
// division, and the device does it in f32 where the host has f64.
func comparePaletteWalk(t *testing.T, got, want gpuMetadataWalk) {
	t.Helper()
	if got.Colors != want.Colors {
		t.Fatalf("device read a %d-colour palette, host %d", got.Colors, want.Colors)
	}
	if got.ModuleCount != want.ModuleCount {
		t.Errorf("device consumed %d metadata modules, host %d", got.ModuleCount, want.ModuleCount)
	}
	if !bytes.Equal(got.Palette, want.Palette) {
		for i := range min(len(want.Palette), len(got.Palette)) {
			if got.Palette[i] != want.Palette[i] {
				t.Fatalf("palette copy %d entry %d channel %d is %d, host %d",
					i/(want.Colors*3), (i%(want.Colors*3))/3, i%3,
					got.Palette[i], want.Palette[i])
			}
		}
		t.Fatalf("device palette is %d bytes, host %d", len(got.Palette), len(want.Palette))
	}
	for i := range want.Thresholds {
		if got.Thresholds[i] != want.Thresholds[i] {
			t.Errorf("threshold copy %d channel %d is %g, host %g",
				i/3, i%3, got.Thresholds[i], want.Thresholds[i])
		}
	}
	// Above eight colours the device derives no normalized palette, because the
	// classifier for those modes ranks absolute distance against the palette
	// bytes and would never read one. Asserting that it is absent is the check;
	// deriving it anyway to compare would be testing code the decode never runs.
	if want.Colors > 8 {
		if len(got.Normalized) != 0 {
			t.Errorf("device derived %d normalized entries for a %d-colour mode that classifies by absolute distance",
				len(got.Normalized), want.Colors)
		}
		return
	}
	const normalizedTolerance = 1e-6
	worst := 0.0
	for i := range want.Normalized {
		if delta := math.Abs(got.Normalized[i] - want.Normalized[i]); delta > worst {
			worst = delta
		}
	}
	if worst > normalizedTolerance {
		t.Errorf("normalized palette differs from the host by up to %g", worst)
	}
	t.Logf("%d-colour palette exact, normalized within %g", want.Colors, worst)
}

// compareMetadataWalk holds the whole device interpretation to the host's. The
// symbol shape is compared field by field rather than through a single verdict:
// a wrong side version or mask reference produces a different codeword, and hard
// LDPC has nothing underneath it to notice.
func compareMetadataWalk(t *testing.T, got, want gpuMetadataWalk) {
	t.Helper()
	if got.PartISyndromeOK != want.PartISyndromeOK {
		t.Errorf("device Part I syndrome ok=%t, host ok=%t",
			got.PartISyndromeOK, want.PartISyndromeOK)
	}
	comparePaletteWalk(t, got, want)
	if got.Rejected != want.Rejected {
		t.Fatalf("device rejected=%t, host rejected=%t", got.Rejected, want.Rejected)
	}
	if got.SideVersion != want.SideVersion {
		t.Errorf("device side version %v, host %v", got.SideVersion, want.SideVersion)
	}
	if got.ECL != want.ECL {
		t.Errorf("device ECC weights %v, host %v", got.ECL, want.ECL)
	}
	if got.MaskType != want.MaskType {
		t.Errorf("device mask %d, host %d", got.MaskType, want.MaskType)
	}
	if got.PartIISyndromeOK != want.PartIISyndromeOK {
		t.Errorf("device Part II syndrome ok=%t, host ok=%t",
			got.PartIISyndromeOK, want.PartIISyndromeOK)
	}
	t.Logf("version %v ECC %v mask %d, %d metadata modules",
		got.SideVersion, got.ECL, got.MaskType, got.ModuleCount)
}

// TestGPUMetadataWalkMatchesHost holds the device metadata walk to the host's
// over grids the device itself sampled.
//
// Part I decides the colour mode, and everything after it - how many palette
// modules there are, which entry each carries, the classifier the payload is
// read with - is built on that answer, so a divergence anywhere here is not a
// degraded read but a different symbol. The comparison is therefore the whole
// walk at once: colour mode, default fallback, parity verdict, the palette
// bytes, the normalized entries and the thresholds.
func TestGPUMetadataWalkMatchesHost(t *testing.T) {
	payload := bytes.Repeat([]byte("metadata part one "), 4)
	// The higher modes are here because they are a different walk, not a longer
	// one: two embedded palette copies instead of four, no colour taken from the
	// finder, no black threshold, and a classifier ranking absolute distance.
	// Each of those is a place the two arms can diverge silently, and hard LDPC
	// has no payload integrity check to catch it downstream.
	fixtures := map[string]gpuPayloadFixture{
		"8 colour":   gpuPayloadRender(t, 8, 10, payload),
		"4 colour":   gpuPayloadRender(t, 4, 6, payload),
		"16 colour":  gpuPayloadRender(t, 16, 6, payload),
		"32 colour":  gpuPayloadRender(t, 32, 6, payload),
		"64 colour":  gpuPayloadRender(t, 64, 6, payload),
		"128 colour": gpuPayloadRender(t, 128, 6, payload),
		"256 colour": gpuPayloadRender(t, 256, 6, payload),
		// Eight colours at the default ECC level carries no explicit metadata at
		// all, which is the ladder the device used to decline outright.
		"default mode": gpuPayloadRender(t, 8, spec.DefaultECCLevel, payload),
	}
	maxWidth, maxHeight := 0, 0
	for _, fixture := range fixtures {
		maxWidth = max(maxWidth, fixture.frame.Width)
		maxHeight = max(maxHeight, fixture.frame.Height)
	}

	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	frameBytes := uint64(maxWidth) * uint64(maxHeight) * 4
	input, err := device.NewBuffer(frameBytes)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate GPU metadata test input: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, maxWidth, maxHeight)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := input.Close(); err != nil {
			t.Errorf("close GPU metadata test input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU metadata test device: %v", err)
		}
	})

	for name, fixture := range fixtures {
		t.Run(name, func(t *testing.T) {
			width, height := fixture.frame.Width, fixture.frame.Height
			frame := make([]byte, frameBytes)
			copy(frame, fixture.frame.Pix)
			if err := input.Upload(frame); err != nil {
				t.Fatalf("upload GPU metadata test input: %v", err)
			}
			if _, _, _, err := resident.Binarize(input, width, height, nil, false, 0); err != nil {
				t.Fatalf("resident GPU Binarize: %v", err)
			}
			pt := core.PerspectiveTransform(
				fixture.quad[0], fixture.quad[1], fixture.quad[2], fixture.quad[3], fixture.side)
			matrix, err := resident.SampleSymbol(width, height, pt, fixture.side, [3]core.PointF{})
			if err != nil {
				t.Fatalf("GPU SampleSymbol: %v", err)
			}
			if matrix == nil {
				t.Fatal("GPU sampler rejected the fixture geometry")
			}

			variant := gpuPayloadVariant(fixture.colors)
			got, err := resident.WalkMetadata(fixture.side, variant)
			if err != nil {
				t.Fatalf("device metadata walk: %v", err)
			}
			want := hostMetadataWalk(t, matrix, variant)
			if got.Defaulted != want.Defaulted {
				t.Fatalf("device defaulted=%t, host defaulted=%t", got.Defaulted, want.Defaulted)
			}
			// Without this a fixture that quietly stopped defaulting would make
			// both arms agree on the explicit ladder and prove nothing about the
			// default one.
			if got.Defaulted != fixture.defaulted {
				t.Fatalf("fixture expects defaulted=%t, both arms read %t",
					fixture.defaulted, got.Defaulted)
			}
			if got.Unsupported {
				t.Fatalf("device declined a %d-colour symbol the host read", want.Colors)
			}
			if got.NC != want.NC {
				t.Fatalf("device NC=%d, host NC=%d", got.NC, want.NC)
			}
			compareMetadataWalk(t, got, want)
		})
	}
}

// metadataPartIIStart is where the host walk of a clean module grid leaves off
// after Part I and the palette, which is the first module Part II reads, and
// the module count the walk continues from.
func metadataPartIIStart(t *testing.T, modules *core.Bitmap, variant wire.Variant) (image.Point, int) {
	t.Helper()
	symbol := &core.DecodedSymbol{
		SideSize:    image.Pt(modules.Width, modules.Height),
		WireVariant: variant,
	}
	dataMap := make([]byte, modules.Width*modules.Height)
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	count := 0
	if ret, _ := decode.DecodePrimaryMetadataPartI(modules, symbol, dataMap, &count, &x, &y); ret != core.Success {
		t.Fatalf("host Part I failed on the clean grid: %d", ret)
	}
	if got := decode.ReadColorPaletteInPrimary(modules, symbol, dataMap, &count, &x, &y); got < 0 {
		t.Fatalf("host palette read failed on the clean grid: %d", got)
	}
	return image.Pt(x, y), count
}

// TestGPUMetadataRowWeightBound holds the host and device metadata readers to
// the per-wire row-weight bound. A Part II stating a row weight above the
// standard range is rejected on ISO, whose decoder clause fails it, and still
// read on current C, whose reader accepts what the field can state.
func TestGPUMetadataRowWeightBound(t *testing.T) {
	const colors, eccLevel, wr = 8, 10, spec.StandardMaxRowWeight + 1
	for _, c := range []struct {
		format   wire.Encoding
		rejected bool
	}{
		{wire.EncodeISO23634, true},
		{wire.EncodeCurrentC, false},
	} {
		variant := c.format.Variant()
		// One subtest per wire, so a device skip in one leaves the other's host
		// check running.
		t.Run(variant.String(), func(t *testing.T) {
			rendered, err := encode.Render(encode.Config{
				Colors: colors, ModuleSize: 1, ECCLevel: eccLevel, SymbolNumber: 1, Format: c.format,
			}, bytes.Repeat([]byte("row weight "), 4))
			if err != nil {
				t.Fatalf("render %v symbol: %v", variant, err)
			}
			clean := gpuPayloadFixtureOf(t, rendered, colors, eccLevel)
			if clean.defaulted {
				t.Fatal("the fixture carries no explicit metadata, so Part II is never read")
			}
			restated := gpuPayloadFixtureOf(t, withPartIIRowWeight(t, rendered, clean, variant, wr), colors, eccLevel)
			// The host walk of the rendered grid needs no device, so the host bound
			// is held before the device harness can skip.
			if host := hostMetadataWalk(t, restated.modules, variant); host.Rejected != c.rejected || host.ECL.Y != wr {
				t.Fatalf("host walk of the rendered %v grid: rejected=%t ECL %v, want rejected=%t row weight %d",
					variant, host.Rejected, host.ECL, c.rejected, wr)
			}
			testGPUMetadataCorrectionCounts(t, variant, []gpuMetadataCountCase{
				{"device", restated, 0, 0, c.rejected},
			}, func(t *testing.T, matrix *core.Bitmap, got gpuMetadataWalk) {
				want := hostMetadataWalk(t, matrix, variant)
				if want.Rejected != c.rejected {
					t.Fatalf("host rejected=%t, want %t", want.Rejected, c.rejected)
				}
				if want.ECL.Y != wr || got.ECL != want.ECL {
					t.Fatalf("device ECL %v, host %v, want row weight %d", got.ECL, want.ECL, wr)
				}
			})
		})
	}
}

// withPartIIRowWeight rewrites a rendered symbol's Part II to state row weight
// wr, keeping its side versions, column weight and mask. The payload keeps the
// code it was written with, so only the metadata readers are under test.
func withPartIIRowWeight(
	t *testing.T,
	rendered encode.Rendered,
	clean gpuPayloadFixture,
	variant wire.Variant,
	wr int,
) encode.Rendered {
	t.Helper()
	walk := hostMetadataWalk(t, clean.modules, variant)
	const versionBits, half = 5, spec.ErrorCorrectionBits / 2
	message := make([]byte, spec.PrimaryMetadataPart2Length/2)
	at := 0
	put := func(value, width int) {
		for i := range width {
			message[at+i] = byte(value >> (width - 1 - i) & 1)
		}
		at += width
	}
	put(walk.SideVersion.X-1, versionBits)
	put(walk.SideVersion.Y-1, versionBits)
	put(walk.ECL.X-spec.MinColWeight, half)
	put(wr-spec.MinRowWeight, half)
	put(walk.MaskType, 3)
	codeword := ecc.EncodeLDPCVariant(message, 2, -1, variant)

	// Part II stores each module's palette index as plain binary, high bit
	// first, as the encoder places it.
	out := rendered
	out.Matrix = slices.Clone(rendered.Matrix)
	side := rendered.SideSize
	bits := spec.Log2Int(clean.colors)
	start, count := metadataPartIIStart(t, clean.modules, variant)
	x, y := start.X, start.Y
	for first := 0; first < len(codeword); first += bits {
		index := int(out.Matrix[y*side.X+x])
		for j := range min(bits, len(codeword)-first) {
			shift := bits - 1 - j
			index = index&^(1<<shift) | int(codeword[first+j])<<shift
		}
		out.Matrix[y*side.X+x] = byte(index)
		count++
		spec.NextMetadataModuleInPrimary(side.Y, side.X, count, &x, &y)
	}
	return out
}

// TestGPUMetadataCorrectionCounts holds the device's metadata correction counts
// to symbols whose errors are known. The counts only rank candidates, so a
// wrong evidence offset moves no payload and the walk comparison cannot see it.
// A clean symbol must report no correction, and a symbol with one Part II bit
// flipped exactly one, while the host still reads the same metadata from it.
func TestGPUMetadataCorrectionCounts(t *testing.T) {
	const colors, eccLevel = 8, 10
	variant := gpuPayloadVariant(colors)
	clean, err := encode.Render(encode.Config{
		Colors: colors, ModuleSize: 1, ECCLevel: eccLevel, SymbolNumber: 1,
		Format: gpuPayloadFormat(colors),
	}, bytes.Repeat([]byte("corrections "), 4))
	if err != nil {
		t.Fatalf("render %d-colour symbol: %v", colors, err)
	}
	cleanFixture := gpuPayloadFixtureOf(t, clean, colors, eccLevel)
	if cleanFixture.defaulted {
		t.Fatal("the fixture carries no explicit metadata, so Part II is never read")
	}
	// Part II reads each module's palette index as plain binary, so the low
	// bit of one index is one bit of the codeword.
	start, _ := metadataPartIIStart(t, cleanFixture.modules, variant)
	flipped := clean
	flipped.Matrix = slices.Clone(clean.Matrix)
	flipped.Matrix[start.Y*clean.SideSize.X+start.X] ^= 1
	testGPUMetadataCorrectionCounts(t, variant, []gpuMetadataCountCase{
		{"clean", cleanFixture, 0, 0, false},
		// The ISO Part I code has minimum distance two, so no decoder repairs
		// every single error. Its corrector repairs only the first codeword bit;
		// an error elsewhere leaves failing checks or decodes another mode.
		{"one Part I bit flipped", gpuPayloadFixtureOf(t, withPartIBitFlipped(t, clean, colors, variant, 0),
			colors, eccLevel), 1, 0, false},
		{"one Part II bit flipped", gpuPayloadFixtureOf(t, flipped, colors, eccLevel), 0, 1, false},
	}, func(t *testing.T, matrix *core.Bitmap, got gpuMetadataWalk) {
		if !got.PartIISyndromeOK {
			t.Fatal("device walk left a Part II syndrome")
		}
		compareMetadataWalk(t, got, hostMetadataWalk(t, matrix, variant))
	})
}

// TestGPUMetadataClosestHeader damages Part II beyond what its code repairs, on
// every wire and colour count that carries it, and holds the device's decision
// to the host's. Up to a third of the modules leaning to a wrong colour leaves
// the header certain and equal to the clean one; modules of random colour leave
// whatever message is closest, which both must name alike.
func TestGPUMetadataClosestHeader(t *testing.T) {
	type damage struct {
		clean   gpuMetadataWalk
		certain bool
	}
	var cases []gpuMetadataWalkCase
	var damages []damage
	rng := rand.New(rand.NewPCG(38, 19))
	for _, format := range []wire.Encoding{wire.EncodeISO23634, wire.EncodeCurrentC, wire.EncodeISOHighColor} {
		for _, colors := range format.Variant().ColorModes() {
			if format == wire.EncodeISOHighColor && colors <= 8 {
				continue
			}
			const eccLevel = 6
			variant := format.Variant()
			rendered, err := encode.Render(encode.Config{
				Colors: colors, ModuleSize: 1, ECCLevel: eccLevel, SymbolNumber: 1, Format: format,
			}, bytes.Repeat([]byte("closest header "), 4))
			if err != nil {
				t.Fatalf("render %d-colour %v symbol: %v", colors, variant, err)
			}
			fixture := gpuPayloadFixtureOf(t, rendered, colors, eccLevel)
			clean := hostMetadataWalk(t, fixture.modules, variant)
			modules := metadataPartIIModules(t, fixture.modules, variant, colors)
			add := func(name string, certain bool, recolour func(at int, module image.Point) ([3]byte, bool)) {
				damaged := fixture
				damaged.frame = &core.Bitmap{
					Width: fixture.frame.Width, Height: fixture.frame.Height, Channels: fixture.frame.Channels,
					Pix: slices.Clone(fixture.frame.Pix),
				}
				for at, module := range modules {
					if rgb, ok := recolour(at, module); ok {
						paintGPUPayloadModule(damaged.frame, module, rgb)
					}
				}
				cases = append(cases, gpuMetadataWalkCase{
					fmt.Sprintf("%v %d colours, %s", variant, colors, name), damaged, variant,
				})
				damages = append(damages, damage{clean, certain})
			}
			// A module six tenths of the way to another colour reads as it.
			// Flipping a module's top bit moves its colour the furthest.
			add("leaning", true, func(at int, module image.Point) ([3]byte, bool) {
				if at >= min(len(modules)/3, 4) {
					return [3]byte{}, false
				}
				index := int(rendered.Matrix[module.Y*rendered.SideSize.X+module.X])
				var rgb [3]byte
				for k := range rgb {
					own := float64(rendered.Palette[index*3+k])
					other := float64(rendered.Palette[(index^colors/2)*3+k])
					rgb[k] = byte(own + 0.6*(other-own))
				}
				return rgb, true
			})
			for range 3 {
				add("random", false, func(int, image.Point) ([3]byte, bool) {
					return [3]byte{byte(rng.IntN(256)), byte(rng.IntN(256)), byte(rng.IntN(256))}, true
				})
			}
		}
	}
	testGPUMetadataWalks(t, cases, func(
		t *testing.T, at int, _ *gpuResidentBinarizer, matrix *core.Bitmap, got gpuMetadataWalk,
	) {
		compareMetadataWalk(t, got, hostMetadataWalk(t, matrix, cases[at].variant))
		if clean := damages[at].clean; damages[at].certain && (!got.PartIISyndromeOK || got.SideVersion != clean.SideVersion ||
			got.ECL != clean.ECL || got.MaskType != clean.MaskType) {
			t.Errorf("certain=%t version %v ECC %v mask %d, the symbol states version %v ECC %v mask %d",
				got.PartIISyndromeOK, got.SideVersion, got.ECL, got.MaskType,
				clean.SideVersion, clean.ECL, clean.MaskType)
		}
	})
}

// metadataPartIIModules lists the modules Part II of a clean grid occupies.
func metadataPartIIModules(t *testing.T, modules *core.Bitmap, variant wire.Variant, colors int) []image.Point {
	t.Helper()
	at, count := metadataPartIIStart(t, modules, variant)
	var out []image.Point
	for bit := 0; bit < spec.PrimaryMetadataPart2Length; bit += spec.Log2Int(colors) {
		out = append(out, at)
		count++
		spec.NextMetadataModuleInPrimary(modules.Height, modules.Width, count, &at.X, &at.Y)
	}
	return out
}

// paintGPUPayloadModule recolours one module of a rendered fixture's frame.
func paintGPUPayloadModule(frame *core.Bitmap, module image.Point, rgb [3]byte) {
	const margin = 2 * gpuPayloadTestModule
	for py := range gpuPayloadTestModule {
		for px := range gpuPayloadTestModule {
			at := frame.Offset(margin+module.X*gpuPayloadTestModule+px, margin+module.Y*gpuPayloadTestModule+py)
			copy(frame.Pix[at:], rgb[:])
		}
	}
}

// withPartIBitFlipped flips one bit of the Part I codeword. A module pair
// stores three codeword bits as the NcColorEncode entry of their value, so
// writing the entry of the value with that bit flipped is one codeword bit.
func withPartIBitFlipped(
	t *testing.T,
	rendered encode.Rendered,
	colors int,
	variant wire.Variant,
	bit int,
) encode.Rendered {
	t.Helper()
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
	const pairBits = 3
	first, second := at[bit/pairBits*2], at[bit/pairBits*2+1]
	out := rendered
	out.Matrix = slices.Clone(rendered.Matrix)
	for value := range tables.NcColorEncode {
		if pair(value) == [2]byte{out.Matrix[first], out.Matrix[second]} {
			flipped := pair(value ^ 1<<(pairBits-1-bit%pairBits))
			out.Matrix[first], out.Matrix[second] = flipped[0], flipped[1]
			return out
		}
	}
	t.Fatal("the Part I pair is not an NcColorEncode entry")
	return out
}

// gpuMetadataCountCase is one symbol of a correction-count test, with the
// Part I and Part II corrections its device walk must report and whether the
// walk must reject the shape Part II declares.
type gpuMetadataCountCase struct {
	name         string
	fixture      gpuPayloadFixture
	part1, part2 uint32
	rejected     bool
}

// testGPUMetadataCorrectionCounts walks each case on the device and holds the
// correction counts in the metadata record to the case. A part's initial
// syndrome must be nonzero exactly when it expects a correction, because a
// corrected bit leaves a check unsatisfied and a clean codeword leaves none.
// host then holds the walk to a host reading of the same sampled grid.
func testGPUMetadataCorrectionCounts(
	t *testing.T,
	variant wire.Variant,
	cases []gpuMetadataCountCase,
	host func(t *testing.T, matrix *core.Bitmap, got gpuMetadataWalk),
) {
	t.Helper()
	var walks []gpuMetadataWalkCase
	for _, c := range cases {
		walks = append(walks, gpuMetadataWalkCase{c.name, c.fixture, variant})
	}
	testGPUMetadataWalks(t, walks, func(
		t *testing.T, at int, resident *gpuResidentBinarizer, matrix *core.Bitmap, got gpuMetadataWalk,
	) {
		c := cases[at]
		if got.Defaulted || got.Rejected != c.rejected {
			t.Fatalf("device walk defaulted=%t rejected=%t, want rejected=%t",
				got.Defaulted, got.Rejected, c.rejected)
		}
		record := make([]byte, gpuMetadataRecordWords*4)
		if err := resident.metadataRecord.Download(record); err != nil {
			t.Fatalf("download GPU metadata record: %v", err)
		}
		word := func(index int) uint32 {
			return binary.LittleEndian.Uint32(record[index*4:])
		}
		for _, part := range []struct {
			name                 string
			initial, corrections int
			want                 uint32
		}{
			{"Part I", gpuMetadataRecordPart1Initial, gpuMetadataRecordPart1Corrections, c.part1},
			{"Part II", gpuMetadataRecordPart2Initial, gpuMetadataRecordPart2Corrections, c.part2},
		} {
			if corrections := word(part.corrections); corrections != part.want {
				t.Errorf("device %s corrections = %d, want %d", part.name, corrections, part.want)
			}
			if initial := word(part.initial); (initial != 0) != (part.want != 0) {
				t.Errorf("device %s initial syndrome weight = %d, want %d corrections",
					part.name, initial, part.want)
			}
		}
		host(t, matrix, got)
	})
}

// gpuMetadataWalkCase is one symbol for the device's metadata walk and the wire
// it is read as.
type gpuMetadataWalkCase struct {
	name    string
	fixture gpuPayloadFixture
	variant wire.Variant
}

// testGPUMetadataWalks samples each case on the device, walks its metadata
// there and hands the walk and the sampled grid to check.
func testGPUMetadataWalks(
	t *testing.T,
	cases []gpuMetadataWalkCase,
	check func(t *testing.T, at int, resident *gpuResidentBinarizer, matrix *core.Bitmap, got gpuMetadataWalk),
) {
	t.Helper()
	width, height := 0, 0
	for _, c := range cases {
		width = max(width, c.fixture.frame.Width)
		height = max(height, c.fixture.frame.Height)
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	frameBytes := uint64(width) * uint64(height) * 4
	input, err := device.NewBuffer(frameBytes)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate GPU metadata test input: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := input.Close(); err != nil {
			t.Errorf("close GPU metadata test input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU metadata test device: %v", err)
		}
	})
	for at, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			w, h := c.fixture.frame.Width, c.fixture.frame.Height
			frame := make([]byte, frameBytes)
			copy(frame, c.fixture.frame.Pix)
			if err := input.Upload(frame); err != nil {
				t.Fatalf("upload GPU metadata test input: %v", err)
			}
			if _, _, _, err := resident.Binarize(input, w, h, nil, false, 0); err != nil {
				t.Fatalf("resident GPU Binarize: %v", err)
			}
			pt := core.PerspectiveTransform(
				c.fixture.quad[0], c.fixture.quad[1], c.fixture.quad[2], c.fixture.quad[3], c.fixture.side)
			matrix, err := resident.SampleSymbol(w, h, pt, c.fixture.side, [3]core.PointF{})
			if err != nil {
				t.Fatalf("GPU SampleSymbol: %v", err)
			}
			if matrix == nil {
				t.Fatal("GPU sampler rejected the fixture geometry")
			}
			got, err := resident.WalkMetadata(c.fixture.side, c.variant)
			if err != nil {
				t.Fatalf("device metadata walk: %v", err)
			}
			check(t, at, resident, matrix, got)
		})
	}
}

// plainPartIResolves reports whether Part I's ordinary classification already
// yields a legal colour pair. The reference-anchored retry runs only when it
// does not, and the host does not say which arm it took, so a test that means to
// exercise the retry has to establish that the plain arm failed first.
func plainPartIResolves(matrix *core.Bitmap) bool {
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	var colors [spec.PrimaryMetadataPart1ModuleNumber]byte
	for count := range colors {
		offset := (y*matrix.Width + x) * matrix.Channels
		colors[count] = decode.DecodeModuleNC(matrix.Pix[offset : offset+3])
		spec.NextMetadataModuleInPrimary(matrix.Height, matrix.Width, count+1, &x, &y)
	}
	index := func(color byte) int {
		switch color {
		case 0:
			return 0
		case 3:
			return 1
		case 6:
			return 2
		}
		return 3
	}
	pair := func(first, second byte) bool {
		a, b := index(first), index(second)
		return a <= 2 && b <= 2 && a*3+b <= 7
	}
	return pair(colors[0], colors[1]) && pair(colors[2], colors[3])
}

// castPartIBlackModules rewrites every black Part I module of a rendered fixture
// to a dark red, which is what makes the reference-anchored retry the arm that
// answers.
//
// The obvious cast - lifting a channel across the frame - does not reach Part I
// at all, because the resident binarizer balances the frame before the sampler
// sees it and a uniform lift is exactly what balancing removes. A per-module
// substitution survives it: dark red fails the absolute black test, classifies
// as a value the Part I encoding has no colour for, and still sits nearest the
// black reference, so the retry recovers the module the plain arm lost.
func castPartIBlackModules(t *testing.T, fixture gpuPayloadFixture) *core.Bitmap {
	t.Helper()
	const margin = 2 * gpuPayloadTestModule
	frame := &core.Bitmap{
		Width: fixture.frame.Width, Height: fixture.frame.Height, Channels: 4,
		Pix: append([]byte(nil), fixture.frame.Pix...),
	}
	x, y := spec.PrimaryMetadataX, spec.PrimaryMetadataY
	cast := 0
	for count := range spec.PrimaryMetadataPart1ModuleNumber {
		at := frame.Offset(margin+x*gpuPayloadTestModule, margin+y*gpuPayloadTestModule)
		if decode.DecodeModuleNC(frame.Pix[at:at+3]) == 0 {
			paintGPUPayloadModule(frame, image.Pt(x, y), [3]byte{100, 0, 0})
			cast++
		}
		spec.NextMetadataModuleInPrimary(fixture.side.Y, fixture.side.X, count+1, &x, &y)
	}
	if cast == 0 {
		t.Fatal("no Part I module of the fixture is black, so nothing drives the retry")
	}
	return frame
}

// TestGPUMetadataPartIReferenceRetry drives the arm a clean fixture never
// reaches. Part I decides from absolute channel values, which a capture's
// colour cast defeats, and the host then re-classifies the same four modules
// against references derived from the symbol's own finder cores. The device has
// to take that arm on the same modules and recover the same colour mode, or a
// cast capture silently decodes as a different symbol.
func TestGPUMetadataPartIReferenceRetry(t *testing.T) {
	payload := bytes.Repeat([]byte("cast "), 8)
	fixture := gpuPayloadRender(t, 8, 10, payload)

	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	width, height := fixture.frame.Width, fixture.frame.Height
	frameBytes := uint64(width) * uint64(height) * 4
	input, err := device.NewBuffer(frameBytes)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate GPU metadata cast input: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		_ = resident.Close()
		_ = input.Close()
		_ = device.Close()
	})
	pt := core.PerspectiveTransform(
		fixture.quad[0], fixture.quad[1], fixture.quad[2], fixture.quad[3], fixture.side)

	sample := func(pixels []byte, what string) *core.Bitmap {
		t.Helper()
		if err := input.Upload(pixels); err != nil {
			t.Fatalf("upload the %s frame: %v", what, err)
		}
		if _, _, _, err := resident.Binarize(input, width, height, nil, false, 0); err != nil {
			t.Fatalf("resident GPU Binarize of the %s frame: %v", what, err)
		}
		matrix, err := resident.SampleSymbol(width, height, pt, fixture.side, [3]core.PointF{})
		if err != nil {
			t.Fatalf("GPU SampleSymbol of the %s frame: %v", what, err)
		}
		if matrix == nil {
			t.Fatalf("GPU sampler rejected the %s frame", what)
		}
		return matrix
	}

	clean := hostMetadataWalk(t, sample(fixture.frame.Pix, "clean"), wire.ISO23634)
	if clean.Defaulted {
		t.Fatal("the clean fixture already defaults, so there is no colour mode to recover")
	}

	matrix := sample(castPartIBlackModules(t, fixture).Pix, "cast")
	if plainPartIResolves(matrix) {
		t.Fatal("the cast left Part I's plain classification working, so the retry arm never ran")
	}
	want := hostMetadataWalk(t, matrix, wire.ISO23634)
	if want.Defaulted {
		t.Fatal("the cast drove the host to default metadata, so the retry arm never ran")
	}

	got, err := resident.WalkMetadata(fixture.side, wire.ISO23634)
	if err != nil {
		t.Fatalf("device metadata Part I: %v", err)
	}
	if got.Defaulted {
		t.Fatal("device fell back to default metadata where the host's retry resolved")
	}
	if got.NC != want.NC || got.PartISyndromeOK != want.PartISyndromeOK {
		t.Errorf("device NC=%d syndrome=%t, host NC=%d syndrome=%t",
			got.NC, got.PartISyndromeOK, want.NC, want.PartISyndromeOK)
	}
	// Agreeing on a wrong answer would satisfy the comparison above, so the
	// recovered mode is held to the one the clean fixture reads.
	if got.NC != clean.NC {
		t.Errorf("the retry recovered NC=%d, but the clean fixture reads NC=%d", got.NC, clean.NC)
	}
}
