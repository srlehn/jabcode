package decode

import (
	"image"
	"slices"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestDecodeSecondaryMetadataRowWeightBound holds a docked secondary's own E
// field to its wire's row-weight bound: the ISO base fails a row weight above
// the standard range, and current C reads what the field can state.
func TestDecodeSecondaryMetadataRowWeightBound(t *testing.T) {
	const wc, half = 4, spec.ErrorCorrectionBits / 2
	for _, c := range []struct {
		variant wire.Variant
		wr      int
		ok      bool
	}{
		{wire.ISO23634, spec.StandardMaxRowWeight, true},
		{wire.ISO23634, spec.StandardMaxRowWeight + 1, false},
		{wire.ISOHighColor, spec.StandardMaxRowWeight + 1, false},
		{wire.CurrentC, spec.StandardMaxRowWeight + 1, true},
		{wire.CurrentC, spec.MaxRowWeight, true},
	} {
		// The walk reads the host stream backwards from offset: SS, SE, then
		// the E field's two halves, high bit first.
		data := make([]byte, 2+spec.ErrorCorrectionBits)
		at := len(data) - 1
		put := func(value, width int) {
			for i := range width {
				data[at] = byte(value >> (width - 1 - i) & 1)
				at--
			}
		}
		put(0, 1)
		put(1, 1)
		put(wc-spec.MinColWeight, half)
		put(c.wr-spec.MinRowWeight, half)
		symbol := &core.DecodedSymbol{WireVariant: c.variant}
		got := decodeSecondaryMetadata(symbol, 1, data, len(data)-1)
		if (got != MetadataFailed) != c.ok {
			t.Errorf("%v wr %d: read returned %d, want accepted=%t", c.variant, c.wr, got, c.ok)
			continue
		}
		if c.ok && symbol.SecondaryMeta[1].ECL != image.Pt(wc, c.wr) {
			t.Errorf("%v wr %d: decoded ECL %v", c.variant, c.wr, symbol.SecondaryMeta[1].ECL)
		}
	}
}

// TestDecodeSymbolStreamGarbage feeds decodeSymbolStream the garbage shapes a
// best-effort LDPC decode can emit: they must fail cleanly (never panic, never
// report a fatal status that would forfeit the alignment-pattern resample).
func TestDecodeSymbolStreamGarbage(t *testing.T) {
	cases := []struct {
		name string
		dec  []byte
	}{
		{"empty", nil},
		{"all-zero (no start flag)", make([]byte, 64)},
		{"flag only, no docked-position field", []byte{1}},
		{"all-ones (phantom docked secondaries, nothing to parse)", []byte{1, 1, 1, 1, 1}},
	}
	for _, c := range cases {
		var sym core.DecodedSymbol
		if got := decodeSymbolStream(c.dec, &sym, 0); got != core.Failure {
			t.Errorf("%s: got status %d, want core.Failure", c.name, got)
		}
	}
}

func TestMaskedExpansionMatchesInPlaceDemask(t *testing.T) {
	size := image.Pt(9, 7)
	dataMap := make([]byte, size.X*size.Y)
	moduleCount := 0
	for x := range size.X {
		for y := range size.Y {
			if (x+2*y)%5 == 0 {
				dataMap[y*size.X+x] = 1
				continue
			}
			moduleCount++
		}
	}
	for _, colorNumber := range []int{4, 8, 16} {
		bitsPerModule := 0
		for colors := colorNumber; colors > 1; colors >>= 1 {
			bitsPerModule++
		}
		raw := make([]byte, moduleCount)
		for i := range raw {
			raw[i] = byte((i*7 + 3) % colorNumber)
		}
		for maskType := range 8 {
			inPlace := append([]byte(nil), raw...)
			demaskSymbol(inPlace, dataMap, size, maskType, colorNumber)
			want := rawModuleData2RawData(inPlace, bitsPerModule)
			got := rawModuleData2MaskedRawData(raw, dataMap, size, maskType, colorNumber, bitsPerModule)
			if !slices.Equal(got, want) {
				t.Fatalf("colors=%d mask=%d: combined masked expansion differs", colorNumber, maskType)
			}
			if !slices.Equal(raw, makeRawModules(moduleCount, colorNumber)) {
				t.Fatalf("colors=%d mask=%d: neutral classifications mutated", colorNumber, maskType)
			}
		}
	}
}

func makeRawModules(moduleCount, colorNumber int) []byte {
	raw := make([]byte, moduleCount)
	for i := range raw {
		raw[i] = byte((i*7 + 3) % colorNumber)
	}
	return raw
}

// TestDecodeSymbolStreamValid parses a minimal well-formed stream: payload,
// an all-zero docked-position field, and the start flag.
func TestDecodeSymbolStreamValid(t *testing.T) {
	dec := []byte{1, 0, 1, 1, 0, 0, 0, 0, 1}
	var sym core.DecodedSymbol
	if got := decodeSymbolStream(dec, &sym, 0); got != core.Success {
		t.Fatalf("got status %d, want core.Success", got)
	}
	if sym.Meta.DockedPosition != 0 {
		t.Errorf("dockedPosition = %04b, want 0", sym.Meta.DockedPosition)
	}
	if want := []byte{1, 0, 1, 1}; !slices.Equal(sym.Data, want) {
		t.Errorf("data = %v, want %v", sym.Data, want)
	}
}
