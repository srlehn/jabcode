//go:build jabcode_bsi && jabcode_non_iso_encode

package read

import (
	"image"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestResidentBatchWeighsBothFamiliesIndependently holds the two family slots
// of one resident batch apart. The batch weighs both families in a single
// command graph over one shared workspace, so the failure it has to exclude is
// the two accumulations reaching each other: a BSI symbol must fill the second
// slot without producing a current-family interpretation, and a current-family
// symbol must fill the attempt slots without the second slot claiming a quad.
//
// The family mask is the other half of the same contract. Once the batch has
// weighed both, the level's own locate must be handed neither, because a family
// left to it would sweep and read back per direction, which is what publishing
// the second family into this batch exists to replace.
func TestResidentBatchWeighsBothFamiliesIndependently(t *testing.T) {
	single := encode.Config{
		SymbolNumber:   1,
		SymbolVersions: []image.Point{{X: 8, Y: 8}},
	}
	// The docked case is the one that runs the secondary queue past its root.
	docked := encode.Config{
		SymbolNumber:    2,
		SymbolPositions: []int{0, 4},
		SymbolVersions:  []image.Point{image.Pt(3, 2), image.Pt(5, 2)},
		SymbolECCLevels: []int{0, 0},
	}
	cases := []struct {
		name        string
		format      wire.Encoding
		symbols     encode.Config
		wantSecond  bool
		wantAttempt bool
	}{
		{
			name:        "a BSI symbol reaches the second slot alone",
			format:      wire.EncodeBSI,
			symbols:     single,
			wantSecond:  true,
			wantAttempt: false,
		},
		{
			name:        "a docked BSI symbol reaches the second slot with its secondary",
			format:      wire.EncodeBSI,
			symbols:     docked,
			wantSecond:  true,
			wantAttempt: false,
		},
		{
			name:        "a current-family symbol reaches the attempts alone",
			format:      wire.EncodeISO23634,
			symbols:     single,
			wantSecond:  false,
			wantAttempt: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			config := tc.symbols
			config.Colors = 8
			config.ModuleSize = 12
			config.Format = tc.format
			img, err := encode.Run(config, []byte("resident second family"))
			if err != nil {
				t.Fatalf("encode the batch symbol: %v", err)
			}
			device, err := vulki.Open()
			if err != nil {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			session, err := detect.NewGPUDecodeSessionWithDevice(
				device, core.BitmapFromImage(img), 1,
			)
			if err != nil {
				_ = device.Close()
				t.Fatalf("new GPU second-family session: %v", err)
			}
			t.Cleanup(func() {
				if err := session.Close(); err != nil {
					t.Errorf("close GPU second-family session: %v", err)
				}
				if err := device.Close(); err != nil {
					t.Errorf("close GPU second-family device: %v", err)
				}
			})
			if err := session.WaitReplayKernels(); err != nil {
				t.Fatalf("compile GPU second-family kernels: %v", err)
			}
			variants := []wire.Variant{wire.ISO23634}
			d, batch, release, err := session.DecodeLevelCurrentBatch(
				0, variants, []wire.Variant{wire.BSI},
				finderFamiliesForCapabilities(wire.ISO23634.Mask()|wire.BSI.Mask()),
				detect.IntensiveDetect, nil,
			)
			if err != nil {
				t.Fatalf("run the resident batch: %v", err)
			}
			defer release()

			if got := batch.Second.Have; got != tc.wantSecond {
				t.Errorf("second family have = %v, want %v (declined %#x, missing %d)",
					got, tc.wantSecond, batch.Second.Declined, batch.Second.Missing)
			}
			if got := len(batch.Attempts) > 0; got != tc.wantAttempt {
				t.Errorf("current family attempts = %d, want any = %v",
					len(batch.Attempts), tc.wantAttempt)
			}
			if batch.Second.Have {
				for typ, pattern := range batch.Second.Patterns {
					if pattern.Typ != typ || pattern.FoundCount == 0 ||
						pattern.ModuleSize <= 0 {
						t.Fatalf("second family finder %d is unusable: %+v", typ, pattern)
					}
				}
				if !d.AdoptSecondFamilyBatch(batch.Second) {
					t.Error("the detector refused a quad the batch published")
				}
				if tc.format == wire.EncodeBSI {
					message, stage, _, _ := decodeGPUPrimaryBatch(
						d,
						batch.Second.Attempts,
						nil,
						wire.BSI.Mask(),
						detect.FinderFamilyBSI,
					)
					if stage != readDecoded || string(messageTransmission(message)) != "resident second family" {
						t.Fatalf("resident BSI attempts = %q stage=%d, want decoded payload",
							messageTransmission(message), stage)
					}
				}
			}
			// The batch answers for two ladders, so one family locating does not
			// stop the passes the other's own ladder would have prepared, and
			// both carry a verdict. Where a family is nonetheless left
			// unweighed, its fallback has to survive: a located quad is not a
			// decoded symbol, and if this one's metadata or payload fails the
			// read still needs the family that was never searched.
			both := wire.ISO23634.Mask() | wire.BSI.Mask()
			families, remaining, host := levelLocateAfterBatch(
				finderFamiliesForCapabilities(both), both, batch,
			)
			searched := batch.Second.Weighed
			switch {
			case !batch.Weighed:
				if !host {
					t.Error("a current family the ladder stopped short of lost its fallback")
				}
			case !searched:
				if host || !families.Has(detect.FinderFamilyBSI) {
					t.Errorf("a second family the ladder stopped short of lost its"+
						" fallback: families %#x host %v", families, host)
				}
				if remaining == 0 {
					t.Error("the fallback was handed no capability to read with")
				}
			default:
				if host || families != 0 {
					t.Errorf("both families weighed left families %#x host %v",
						families, host)
				}
			}
		})
	}
}

// TestResidentBatchWeighsTheHistoricalFamilyAlone holds the batch the read
// falls back to once the current pyramid has failed. It weighs the BSI-era
// family with no current variants, so the symbol must decode from that
// family's own attempts, and the current family, which did no work, must stay
// unjudged rather than read as searched and empty.
func TestResidentBatchWeighsTheHistoricalFamilyAlone(t *testing.T) {
	const payload = "historical family alone"
	for _, tc := range []struct {
		name    string
		symbols encode.Config
	}{
		{"a BSI symbol", encode.Config{
			SymbolNumber:   1,
			SymbolVersions: []image.Point{{X: 8, Y: 8}},
		}},
		// The docked case is the one that runs the secondary queue past its root.
		{"a docked BSI symbol", encode.Config{
			SymbolNumber:    2,
			SymbolPositions: []int{0, 4},
			SymbolVersions:  []image.Point{image.Pt(3, 2), image.Pt(5, 2)},
			SymbolECCLevels: []int{0, 0},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := tc.symbols
			config.Colors = 8
			config.ModuleSize = 12
			config.Format = wire.EncodeBSI
			img, err := encode.Run(config, []byte(payload))
			if err != nil {
				t.Fatalf("encode the historical symbol: %v", err)
			}
			device, err := vulki.Open()
			if err != nil {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			session, err := detect.NewGPUDecodeSessionWithDevice(
				device, core.BitmapFromImage(img), 1,
			)
			if err != nil {
				_ = device.Close()
				t.Fatalf("new GPU historical session: %v", err)
			}
			t.Cleanup(func() {
				if err := session.Close(); err != nil {
					t.Errorf("close GPU historical session: %v", err)
				}
				if err := device.Close(); err != nil {
					t.Errorf("close GPU historical device: %v", err)
				}
			})
			if err := session.WaitReplayKernels(); err != nil {
				t.Fatalf("compile GPU historical kernels: %v", err)
			}
			d, batch, release, err := session.DecodeLevelCurrentBatch(
				0, nil, []wire.Variant{wire.BSI},
				finderFamiliesForCapabilities(wire.BSI.Mask()),
				detect.IntensiveDetect, nil,
			)
			if err != nil {
				t.Fatalf("run the historical batch: %v", err)
			}
			defer release()
			if batch.Weighed || len(batch.Attempts) != 0 {
				t.Errorf("the current family did no work but reads as judged:"+
					" weighed %v, %d attempts", batch.Weighed, len(batch.Attempts))
			}
			if !batch.Second.Have || !batch.Second.Weighed {
				t.Fatalf("historical family have %v weighed %v (declined %#x, missing %d)",
					batch.Second.Have, batch.Second.Weighed,
					batch.Second.Declined, batch.Second.Missing)
			}
			if !d.AdoptSecondFamilyBatch(batch.Second) {
				t.Fatal("the detector refused a quad the batch published")
			}
			message, stage, _, _ := decodeGPUPrimaryBatch(
				d, batch.Second.Attempts, nil, wire.BSI.Mask(), detect.FinderFamilyBSI,
			)
			if stage != readDecoded || string(messageTransmission(message)) != payload {
				t.Fatalf("historical attempts = %q stage=%d, want %q",
					messageTransmission(message), stage, payload)
			}
		})
	}
}

// TestResidentBatchHonoursTheCallersFamilySet holds the batch to what it was
// asked for in both directions. An excluded second family must stay untouched,
// while restricting the graph to the current family must still do useful work.
func TestResidentBatchHonoursTheCallersFamilySet(t *testing.T) {
	for _, tc := range []struct {
		name         string
		format       wire.Encoding
		wantAttempts bool
	}{
		{"an excluded BSI family stays untouched", wire.EncodeBSI, false},
		{"the current family still locates", wire.EncodeISO23634, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			img, err := encode.Run(encode.Config{
				Colors:         8,
				ModuleSize:     12,
				Format:         tc.format,
				SymbolNumber:   1,
				SymbolVersions: []image.Point{{X: 8, Y: 8}},
			}, []byte("resident current-only family"))
			if err != nil {
				t.Fatalf("encode the batch symbol: %v", err)
			}
			device, err := vulki.Open()
			if err != nil {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			session, err := detect.NewGPUDecodeSessionWithDevice(
				device, core.BitmapFromImage(img), 1,
			)
			if err != nil {
				_ = device.Close()
				t.Fatalf("new GPU family-set session: %v", err)
			}
			t.Cleanup(func() {
				if err := session.Close(); err != nil {
					t.Errorf("close GPU family-set session: %v", err)
				}
				if err := device.Close(); err != nil {
					t.Errorf("close GPU family-set device: %v", err)
				}
			})
			if err := session.WaitReplayKernels(); err != nil {
				t.Fatalf("compile GPU family-set kernels: %v", err)
			}
			current := wire.ISO23634.Mask()
			_, batch, release, err := session.DecodeLevelCurrentBatch(
				0, []wire.Variant{wire.ISO23634}, nil, finderFamiliesForCapabilities(current),
				detect.IntensiveDetect, nil,
			)
			if err != nil {
				t.Fatalf("run the resident batch: %v", err)
			}
			defer release()
			if batch.Second.Have || batch.Second.Weighed {
				t.Errorf("a family the caller excluded was weighed anyway:"+
					" have %v weighed %v", batch.Second.Have, batch.Second.Weighed)
			}
			if got := len(batch.Attempts) > 0; got != tc.wantAttempts {
				t.Errorf("current family attempts = %d, want any = %v",
					len(batch.Attempts), tc.wantAttempts)
			}
		})
	}
}
