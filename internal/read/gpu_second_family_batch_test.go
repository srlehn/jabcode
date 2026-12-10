//go:build jabcode_bsi && jabcode_non_iso_encode

package read

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"strings"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/phaseprobe"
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
						batch.Second.Weighed,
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
				d, batch.Second.Attempts, batch.Second.Weighed, nil, wire.BSI.Mask(), detect.FinderFamilyBSI,
			)
			if stage != readDecoded || string(messageTransmission(message)) != payload {
				t.Fatalf("historical attempts = %q stage=%d, want %q",
					messageTransmission(message), stage, payload)
			}
		})
	}
}

// TestGPUDecodePyramidHistoricalTransferBudget holds the whole pyramid read of
// a historical symbol. The current pyramid corrects nothing on it, so the
// historical pass runs over every level and has to answer with its own one
// result download: no level may fall back to its own staged locate, which
// crosses per direction, and the payload must be exact.
func TestGPUDecodePyramidHistoricalTransferBudget(t *testing.T) {
	const payload = "a historical pyramid read answers in two downloads"
	v20, v32 := image.Pt(20, 20), image.Pt(32, 32)
	for _, tc := range []struct {
		name    string
		symbols encode.Config
		colors  int
		module  int
		// overflow is how many levels fill their packed section and read their
		// historical batch instead.
		overflow int64
	}{
		{"a BSI symbol", encode.Config{SymbolNumber: 1}, 8, 32, 0},
		{"a docked BSI symbol", encode.Config{
			SymbolNumber:    2,
			SymbolPositions: []int{0, 4},
			SymbolVersions:  []image.Point{image.Pt(3, 2), image.Pt(5, 2)},
			SymbolECCLevels: []int{0, 0},
		}, 8, 32, 0},
		// A host of version 17 or more that docks secondaries carries the
		// longest square Part III, 48 bits, which only fits a full-size
		// retained metadata graph.
		{"a BSI host of version 20 docking four", encode.Config{
			SymbolNumber:    5,
			SymbolPositions: []int{0, 1, 2, 3, 4},
			SymbolVersions:  []image.Point{v20, v20, v20, v20, v20},
			SymbolECCLevels: []int{0, 0, 0, 0, 0},
		}, 8, 8, 0},
		// Four 256-colour symbols of version 32 yield more records than the
		// packed section holds.
		{"a 256-colour BSI host of version 32 docking three", encode.Config{
			SymbolNumber:    4,
			SymbolPositions: []int{0, 1, 2, 3},
			SymbolVersions:  []image.Point{v32, v32, v32, v32},
			SymbolECCLevels: []int{1, 1, 1, 1},
		}, 256, 4, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := tc.symbols
			config.Colors = tc.colors
			config.ModuleSize = tc.module
			config.Format = wire.EncodeBSI
			img, err := encode.Run(config, []byte(payload))
			if err != nil {
				t.Fatalf("encode the historical symbol: %v", err)
			}
			p := newPyramid(img)
			if p == nil || p.count() < 2 {
				t.Fatal("the historical symbol does not hold at least two pyramid levels")
			}
			device, err := vulki.Open()
			if err != nil {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			base := core.BitmapFromImage(img)
			session, err := detect.NewGPUDecodeSessionWithDevice(device, base, p.count())
			if err != nil {
				_ = device.Close()
				t.Fatalf("new GPU historical pyramid session: %v", err)
			}
			t.Cleanup(func() {
				phaseprobe.Disable()
				if err := session.Close(); err != nil {
					t.Errorf("close GPU historical pyramid session: %v", err)
				}
				if err := device.Close(); err != nil {
					t.Errorf("close GPU historical pyramid device: %v", err)
				}
			})
			if err := session.WaitReplayKernels(); err != nil {
				t.Fatalf("compile GPU historical pyramid kernels: %v", err)
			}

			phaseprobe.Enable()
			data, _, ok := decodePyramidCapabilitiesWithGPU(
				p, nil, compiledCapabilities(),
				func(got *core.Bitmap, levels int) (*detect.GPUDecodeSession, error) {
					if levels != p.count() || got.Width != base.Width || got.Height != base.Height {
						return nil, fmt.Errorf("unexpected GPU historical pyramid session request")
					}
					if err := session.ReplaceBase(got); err != nil {
						return nil, err
					}
					return session, nil
				},
			)
			counts := phaseprobe.SnapshotCounts()
			phaseprobe.Disable()
			if !ok || string(messageTransmission(data)) != payload {
				t.Fatalf("historical pyramid decode = %q, ok=%v", messageTransmission(data), ok)
			}
			want := map[string]int64{
				"upload.frame_base":                1,
				"download.primary_result_batch":    1,
				"download.historical_result_batch": 1,
			}
			if tc.overflow != 0 {
				want["download.historical_result_overflow"] = tc.overflow
			}
			for label, count := range counts {
				if !strings.HasPrefix(label, "upload.") && !strings.HasPrefix(label, "download.") {
					continue
				}
				if count.Ops != want[label] {
					t.Errorf("historical pyramid crossed %s %d times, want %d",
						label, count.Ops, want[label])
				}
			}
			for label, ops := range want {
				if counts[label].Ops != ops {
					t.Errorf("historical pyramid crossed %s %d times, want %d",
						label, counts[label].Ops, ops)
				}
			}
			// The historical result crosses as one packed section a level, not
			// as the fixed result batch.
			historical := counts["download.historical_result_batch"].Bytes
			t.Logf("historical result %d bytes over %d levels", historical, p.count())
			if historical > 1<<20 {
				t.Errorf("historical result crossed %d bytes, want a packed section", historical)
			}
		})
	}
}

// TestGPUHistoricalRouteReadsBesideACurrentHypothesis holds the historical
// route the pyramid starts when the current family located something it could
// not correct. The level routes leave the historical answers to that route and
// go on to their CPU searches, so the route itself has to read a historical
// symbol out of the pass, from the one historical download. Where the pass
// judged nothing, here because it failed, the route reads the levels it covers
// on the CPU route from the host's images, and nothing more crosses the device
// boundary.
func TestGPUHistoricalRouteReadsBesideACurrentHypothesis(t *testing.T) {
	for _, tc := range []struct {
		name   string
		cancel bool
	}{
		{"from the pass", false},
		{"on the CPU route after the pass failed", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			readHistoricalBesideACurrentHypothesis(t, tc.cancel)
		})
	}
}

func readHistoricalBesideACurrentHypothesis(t *testing.T, cancel bool) {
	const payload = "the historical route reads beside a current hypothesis"
	current, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 24, SymbolNumber: 1, Format: wire.EncodeISO23634,
	}, []byte("a current symbol whose payload cannot correct"))
	if err != nil {
		t.Fatalf("encode the current symbol: %v", err)
	}
	historical, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 24, SymbolNumber: 1, Format: wire.EncodeBSI,
	}, []byte(payload))
	if err != nil {
		t.Fatalf("encode the historical symbol: %v", err)
	}
	cb, hb := current.Bounds(), historical.Bounds()
	gap := cb.Dx() / 4
	frame := image.NewNRGBA(image.Rect(0, 0, cb.Dx()+gap+hb.Dx(), max(cb.Dy(), hb.Dy())))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(frame, cb.Sub(cb.Min), current, cb.Min, draw.Src)
	draw.Draw(frame, hb.Sub(hb.Min).Add(image.Pt(cb.Dx()+gap, 0)), historical, hb.Min, draw.Src)
	// Blacking out the middle of the current symbol keeps its finders and
	// metadata, so the current family locates a quad whose payload cannot
	// correct.
	damage := image.Rect(cb.Dx()*3/10, cb.Dy()*3/10, cb.Dx()*7/10, cb.Dy()*7/10)
	draw.Draw(frame, damage, image.NewUniform(color.Black), image.Point{}, draw.Src)

	p := newPyramid(frame)
	if p == nil || p.count() < 2 {
		t.Fatal("the composite frame does not hold at least two pyramid levels")
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	base := core.BitmapFromImage(frame)
	session, err := detect.NewGPUDecodeSessionWithDevice(device, base, p.count())
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU composite session: %v", err)
	}
	t.Cleanup(func() {
		phaseprobe.Disable()
		if err := session.Close(); err != nil {
			t.Errorf("close GPU composite session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU composite device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU composite kernels: %v", err)
	}

	phaseprobe.Enable()
	capabilities := compiledCapabilities()
	variants, count := currentObservationVariants(capabilities)
	historicalVariants, historicalCount := historicalObservationVariants(capabilities)
	if err := session.PrepareCurrentPyramidBatch(
		variants[:count], historicalVariants[:historicalCount], detect.IntensiveDetect,
		func() bool { return cancel },
	); err != nil {
		t.Fatalf("prepare the composite pyramid: %v", err)
	}
	if session.CurrentPyramidCorrected() || !session.CurrentPyramidBatchHasWork() {
		t.Fatalf("current pyramid corrected %v, has work %v; want an uncorrected hypothesis",
			session.CurrentPyramidCorrected(), session.CurrentPyramidBatchHasWork())
	}
	data, _, ok := decodeHistoricalPass(p, session, func() bool { return false }, nil, capabilities)
	counts := phaseprobe.SnapshotCounts()
	phaseprobe.Disable()
	if !ok || string(messageTransmission(data)) != payload {
		t.Fatalf("historical route = %q, ok=%v, want %q", messageTransmission(data), ok, payload)
	}
	for label, count := range counts {
		if !strings.HasPrefix(label, "upload.") && !strings.HasPrefix(label, "download.") ||
			count.Ops == 0 {
			continue
		}
		if label != "download.primary_result_batch" &&
			(cancel || label != "download.historical_result_batch") || count.Ops != 1 {
			t.Errorf("composite pyramid crossed %s %d times", label, count.Ops)
		}
	}
}

// TestGPUPyramidReadsHistoricalBesideAFailedCorrection holds the pyramid to
// what LDPC success does not establish. A docked current-family pair whose
// secondary is destroyed corrects its primary on the coarse level, which stops
// the historical pass from being recorded, yet its docked tree fails. The only
// valid message is a historical symbol too fine for that level, so the read
// has to come from a level that corrected nothing.
func TestGPUPyramidReadsHistoricalBesideAFailedCorrection(t *testing.T) {
	const payload = "the historical symbol a failed correction must not hide"
	current, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 16, Format: wire.EncodeISO23634,
		SymbolNumber:    2,
		SymbolPositions: []int{0, 3},
		SymbolVersions:  []image.Point{image.Pt(3, 3), image.Pt(3, 3)},
		SymbolECCLevels: []int{0, 0},
	}, []byte("a corrected primary whose docked secondary is gone"))
	if err != nil {
		t.Fatalf("encode the current pair: %v", err)
	}
	historical, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 3, SymbolNumber: 1, Format: wire.EncodeBSI,
	}, []byte(payload))
	if err != nil {
		t.Fatalf("encode the historical symbol: %v", err)
	}
	cb, hb := current.Bounds(), historical.Bounds()
	frame := image.NewNRGBA(image.Rect(0, 0, cb.Dx()+64+hb.Dx(), 2*cb.Dy()))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(frame, cb.Sub(cb.Min), current, cb.Min, draw.Src)
	draw.Draw(frame, hb.Sub(hb.Min).Add(image.Pt(cb.Dx()+64, cb.Dy()/2)), historical, hb.Min, draw.Src)
	// The secondary docks on the primary's left.
	draw.Draw(frame, image.Rect(0, 0, cb.Dx()/2, cb.Dy()), image.NewUniform(color.White), image.Point{}, draw.Src)

	p := newPyramid(frame)
	if p == nil || p.count() < 2 {
		t.Fatal("the composite frame does not hold at least two pyramid levels")
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	base := core.BitmapFromImage(frame)
	session, err := detect.NewGPUDecodeSessionWithDevice(device, base, p.count())
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU composite session: %v", err)
	}
	t.Cleanup(func() {
		phaseprobe.Disable()
		if err := session.Close(); err != nil {
			t.Errorf("close GPU composite session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU composite device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU composite kernels: %v", err)
	}
	phaseprobe.Enable()
	data, _, ok := decodePyramidCapabilitiesWithGPU(
		p, nil, compiledCapabilities(),
		func(got *core.Bitmap, levels int) (*detect.GPUDecodeSession, error) {
			if err := session.ReplaceBase(got); err != nil {
				return nil, err
			}
			return session, nil
		},
	)
	var phases strings.Builder
	phaseprobe.Dump(&phases)
	phaseprobe.Disable()
	if !strings.Contains(phases.String(), "pyramid.primary_batch.payload") {
		t.Fatal("no level corrected the current primary, so the read does not exercise a failed correction")
	}
	if !ok || string(messageTransmission(data)) != payload {
		t.Fatalf("pyramid decode = %q, ok=%v, want %q", messageTransmission(data), ok, payload)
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
