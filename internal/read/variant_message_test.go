package read

import (
	"bytes"
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

func appendMessageBits(bits []byte, value, width int) []byte {
	for shift := width - 1; shift >= 0; shift-- {
		bits = append(bits, byte(value>>shift&1))
	}
	return bits
}

func TestHistoricalResidentAttemptNeverFallsBackAfterSelection(t *testing.T) {
	for _, variant := range []wire.Variant{wire.BSI, wire.PreV2C} {
		attempt := detect.PrimaryBatchAttempt{
			Variant: variant,
			Side:    image.Pt(21, 21),
			Result: core.PrimaryDeviceResult{
				Metadata: core.PrimaryMetadata{
					NC: 1, Colors: 4, SideVersion: image.Pt(1, 1), ECL: image.Pt(3, 4),
					DockedPosition: 8, Palette: make([]byte, 4*4*3),
				},
				Payload:   []byte{1},
				PayloadOK: true,
				Evidence: core.PrimaryEvidence{
					Available: true, MetadataExplicit: true,
				},
			},
		}
		if candidate, ok := decodeGPUPrimaryMessageAttempt(nil, attempt, variant.Mask()); ok || candidate.message != nil {
			t.Fatalf("variant %d incomplete resident attempt = (%v, %v), want no candidate",
				variant, candidate.message, ok)
		}
	}
}

func TestDecodeSymbolsUsesWireVariantForMessageInterpretation(t *testing.T) {
	var bits []byte
	bits = appendMessageBits(bits, 28, 5) // latch lowercase
	bits = appendMessageBits(bits, 1, 5)
	bits = appendMessageBits(bits, 31, 5)
	bits = appendMessageBits(bits, 3, 2) // ISO numeric shift; C FNC1 sentinel
	bits = appendMessageBits(bits, 2, 4)
	bits = appendMessageBits(bits, 2, 5)

	symbols := []core.DecodedSymbol{{WireVariant: wire.ISO23634, Data: bits}}
	got, ok := decodeSymbolsTraced(nil, [3]*core.Bitmap{}, symbols, 1, nil)
	if !ok || !bytes.Equal(messageTransmission(got), []byte("]j1a1b")) {
		t.Fatalf("ISO decode = (%q, %v), want (%q, true)", messageTransmission(got), ok, "]j1a1b")
	}

	symbols[0].WireVariant = wire.CurrentC
	got, ok = decodeSymbolsTraced(nil, [3]*core.Bitmap{}, symbols, 1, nil)
	if !ok || !bytes.Equal(messageTransmission(got), []byte("a")) {
		t.Fatalf("C-reference decode = (%q, %v), want (%q, true)", messageTransmission(got), ok, "a")
	}
}

func TestDecodeSymbolsRejectsInvalidISOMessageControl(t *testing.T) {
	var bits []byte
	bits = appendMessageBits(bits, 31, 5)
	bits = appendMessageBits(bits, 3, 2)
	bits = appendMessageBits(bits, 6, 3) // reserved additional switch

	symbols := []core.DecodedSymbol{{WireVariant: wire.ISO23634, Data: bits}}
	got, ok := decodeSymbolsTraced(nil, [3]*core.Bitmap{}, symbols, 1, nil)
	if ok || got != nil {
		t.Fatalf("ISO decode = (%q, %v), want (nil, false)", messageTransmission(got), ok)
	}
}

func TestDecodeSymbolsUsesISO15434TransmissionProtocol(t *testing.T) {
	var bits []byte
	bits = appendMessageBits(bits, 31, 5)
	bits = appendMessageBits(bits, 3, 2)
	bits = appendMessageBits(bits, 0, 3) // ISO/IEC 15434 message header
	bits = appendMessageBits(bits, 31, 5)
	bits = appendMessageBits(bits, 0, 2) // shift to byte mode
	bits = appendMessageBits(bits, 5, 4)
	for _, value := range []byte("02EDI") {
		bits = appendMessageBits(bits, int(value), 8)
	}
	bits = appendMessageBits(bits, 31, 5)
	bits = appendMessageBits(bits, 3, 2)
	bits = appendMessageBits(bits, 5, 3) // JAB EOT control

	symbols := []core.DecodedSymbol{{WireVariant: wire.ISO23634, Data: bits}}
	got, ok := decodeSymbolsTraced(nil, [3]*core.Bitmap{}, symbols, 1, nil)
	want := []byte{']', 'j', '1', '[', ')', '>', 30, '0', '2', 'E', 'D', 'I'}
	if !ok || !bytes.Equal(messageTransmission(got), want) {
		t.Fatalf("ISO decode = (%q, %v), want (%q, true)", messageTransmission(got), ok, want)
	}
}

func TestDecodeResidentSymbolsRequiresCompleteBreadthFirstTree(t *testing.T) {
	var bits []byte
	bits = appendMessageBits(bits, 28, 5)
	bits = appendMessageBits(bits, 1, 5)
	bits = appendMessageBits(bits, 2, 5)
	primary := core.DecodedSymbol{
		WireVariant: wire.ISO23634,
		SideSize:    image.Pt(21, 21),
		Meta:        core.Metadata{DockedPosition: 0x08},
		Data:        append([]byte(nil), bits[:5]...),
	}
	secondaries := []core.DecodedSymbol{
		{
			WireVariant:  wire.ISO23634,
			Index:        1,
			HostIndex:    0,
			HostPosition: 1, // docked on top, so its bottom faces the host
			SideSize:     image.Pt(21, 21),
			Meta:         core.Metadata{DockedPosition: 0x01},
			Data:         append([]byte(nil), bits[5:10]...),
		},
		{
			WireVariant:  wire.ISO23634,
			Index:        2,
			HostIndex:    1,
			HostPosition: 2, // docked right, so its left faces the host
			SideSize:     image.Pt(21, 21),
			Data:         append([]byte(nil), bits[10:]...),
		},
	}
	got, ok := decodeResidentSymbols(primary, secondaries)
	if !ok || !bytes.Equal(messageTransmission(got), []byte("]j1ab")) {
		t.Fatalf("resident recursive decode = (%q, %v), want (%q, true)",
			messageTransmission(got), ok, "]j1ab")
	}

	broken := append([]core.DecodedSymbol(nil), secondaries...)
	broken[1].HostIndex = 0
	if got, ok := decodeResidentSymbols(primary, broken); ok || got != nil {
		t.Fatalf("malformed resident tree = (%q, %v), want (nil, false)",
			messageTransmission(got), ok)
	}
}
