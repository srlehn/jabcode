package decode

import (
	"bytes"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/palette"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestClosestPartIIMatchesExhaustiveSearch holds the pruned search to a plain
// one over every legal message, on modules that print a header through noise, on
// modules of random colour and on the header of the wire sharing the layout.
func TestClosestPartIIMatchesExhaustiveSearch(t *testing.T) {
	rng := rand.New(rand.NewPCG(38, 19))
	for nc := 1; nc <= 7; nc++ {
		colors := 1 << (nc + 1)
		bitsPerModule := spec.Log2Int(colors)
		for _, kind := range []string{"noise 20", "noise 45", "noise 70", "random", "other wire"} {
			t.Run(fmt.Sprintf("%d colours/%s", colors, kind), func(t *testing.T) {
				symbol := &core.DecodedSymbol{WireVariant: wire.ISOHighColor}
				symbol.Meta.NC = nc
				for range spec.PaletteCopies(colors) {
					symbol.Palette = append(symbol.Palette, palette.SetDefault(colors)...)
				}
				printed := partIIWordsOf(symbol.WireVariant)
				if kind == "other wire" {
					printed = partIIWordsOf(wire.CurrentC)
				}
				word := printed.version[rng.IntN(len(printed.version))] ^ printed.fields[rng.IntN(len(printed.fields))].word
				noise := 0.0
				_, _ = fmt.Sscanf(kind, "noise %g", &noise)
				matrix := core.NewBitmap(97, 97, 4)
				var modules []image.Point
				for bit := 0; bit < spec.PrimaryMetadataPart2Length; bit += bitsPerModule {
					at := image.Pt(len(modules), 50)
					modules = append(modules, at)
					entry := int(word << bit >> (64 - bitsPerModule))
					for k := range 3 {
						value := float64(symbol.Palette[entry*3+k]) + noise*rng.NormFloat64()
						if kind == "random" {
							value = 255 * rng.Float64()
						}
						matrix.Pix[matrix.Offset(at.X, at.Y)+k] = byte(min(max(value, 0), 255))
					}
				}
				message, clear, found := closestPartII(matrix, symbol, modules)
				wantMessage, wantClear, wantFound := exhaustivePartII(matrix, symbol, modules)
				if found != wantFound || found && (message != wantMessage || clear != wantClear) {
					t.Fatalf("message %05x clear %t found %t, the exhaustive search has %05x %t %t",
						message, clear, found, wantMessage, wantClear, wantFound)
				}
			})
		}
	}
}

// exhaustivePartII is closestPartII without tables, bounds or order.
func exhaustivePartII(matrix *core.Bitmap, symbol *core.DecodedSymbol, modules []image.Point) (message uint32, clear, found bool) {
	colors := 1 << (symbol.Meta.NC + 1)
	bitsPerModule := spec.Log2Int(colors)
	obs := &PrimaryObservation{Matrix: matrix, Symbol: symbol}
	costs := make([][]uint32, len(modules))
	total := uint32(0)
	for m, at := range modules {
		printed := obs.ModuleCosts(at.X, at.Y, nil)
		padding := max((m+1)*bitsPerModule-spec.PrimaryMetadataPart2Length, 0)
		for entry := range printed {
			least := math.Inf(1)
			for low := range 1 << padding {
				if entry&(1<<padding-1) == 0 {
					least = min(least, printed[entry+low])
				}
			}
			if math.IsInf(least, 1) {
				least = printed[entry]
			}
			costs[m] = append(costs[m], uint32(least))
			total += uint32(least)
		}
	}
	limit := total / uint32(core.PartIIRandomShare*colors)
	best, second := limit, limit
	words := partIIWordsOf(symbol.WireVariant)
	for v, version := range words.version {
		for _, fields := range words.fields {
			word := version ^ fields.word
			cost := uint32(0)
			for m := range costs {
				cost += costs[m][word<<(m*bitsPerModule)>>(64-bitsPerModule)]
			}
			if cost < best {
				best, second = cost, best
				message = uint32(v)<<partIIFieldBits | fields.message
			} else {
				second = min(second, cost)
			}
		}
	}
	return message, second >= 2*best && second > best, best < limit
}

// TestObservePrimaryReadsLeaningHeader moves four of a sixteen-colour header's
// ten modules just past the middle to the neighbouring red level, as a camera's
// uneven red does. Their bits alone are beyond the header's code.
func TestObservePrimaryReadsLeaningHeader(t *testing.T) {
	r, err := encode.Render(encode.Config{Colors: 16, ModuleSize: 1, ECCLevel: 6, SymbolNumber: 1, Format: wire.EncodeISOHighColor},
		bytes.Repeat([]byte("leaning header "), 8))
	if err != nil {
		t.Fatalf("render: %v", err)
	}
	w, h := r.SideSize.X, r.SideSize.Y
	bm := core.NewBitmap(w, h, 4)
	for i, idx := range r.Matrix {
		copy(bm.Pix[i*4:], r.Palette[int(idx)*3:int(idx)*3+3])
		bm.Pix[i*4+3] = 255
	}
	var trace PrimaryTrace
	clean := &core.DecodedSymbol{WireVariant: wire.ISOHighColor}
	if obs, _ := ObservePrimaryTraced(bm, clean, &trace); obs == nil || !obs.PartIISyndromeOK {
		t.Fatal("clean header not read")
	}
	leaning := 0
	for i := range trace.PartIIDataMap {
		if trace.PartIIDataMap[i] != 0 && trace.PaletteDataMap[i] == 0 && leaning < 4 {
			blendModule(bm, r.Palette, i%w, i/w, int(r.Matrix[i])^4, 0.55)
			leaning++
		}
	}
	symbol := &core.DecodedSymbol{WireVariant: wire.ISOHighColor}
	obs, _ := ObservePrimary(bm, symbol)
	if obs == nil || !obs.PartIISyndromeOK {
		t.Fatalf("header with %d leaning modules not read, got %+v", leaning, symbol.Meta)
	}
	if symbol.Meta != clean.Meta {
		t.Fatalf("read %+v, the symbol states %+v", symbol.Meta, clean.Meta)
	}
}
