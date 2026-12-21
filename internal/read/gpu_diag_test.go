//go:build !js

package read

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/overlay"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

// openDiagnosticSession opens a device session over img's pyramid, skipping
// where there is no Vulkan device.
func openDiagnosticSession(t *testing.T, img image.Image, levels int) *detect.GPUDecodeSession {
	t.Helper()
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	session, err := detect.NewGPUDecodeSessionWithDevice(device, core.BitmapFromImage(img), levels)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU diagnostic session: %v", err)
	}
	t.Cleanup(func() {
		phaseprobe.Disable()
		if err := session.Close(); err != nil {
			t.Errorf("close GPU diagnostic session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU diagnostic device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU diagnostic kernels: %v", err)
	}
	return session
}

func TestGPUDiagnosticCountsDirectionalFinderRejections(t *testing.T) {
	frame := image.NewNRGBA(image.Rect(0, 0, 192, 192))
	for y := range frame.Bounds().Dy() {
		for x := range frame.Bounds().Dx() {
			gray := uint8((x/7 + y/7) % 2 * 255)
			frame.SetNRGBA(x, y, color.NRGBA{R: gray, G: gray, B: gray, A: 255})
		}
	}
	session := openDiagnosticSession(t, frame, 1)
	var f finding
	var detail DiagnosticAttempt
	_, _, _, handled, _ := decodeGPUDiagnosedLevel(
		nil, &f, &detail, wire.ISO23634.Mask(), session, 0,
	)
	if !handled || !detail.Batched {
		t.Fatal("the textured frame did not finish its diagnosed device search")
	}
	counts := detail.DetectorTrace.RejectCounts
	if counts[detect.StageBranchPattern]+counts[detect.StageBranchColor] == 0 {
		t.Fatalf("no branch rejections reported on the textured frame: %v", counts)
	}
	samples := detail.DetectorTrace.Rejections
	if len(samples) == 0 {
		t.Fatal("none of the direction rejections were sampled")
	}
	var reportWalk bool
	for _, sample := range samples {
		if sample.Stage >= detect.FinderStageCount || counts[sample.Stage] == 0 ||
			sample.Pass < 0 || sample.Pass >= len(detail.Detector.Passes) {
			t.Fatalf("sample has no recorded pass or rejection stage: %+v", sample)
		}
		reportWalk = reportWalk || (sample.Reason != detect.WalkNotWalked && sample.Runs != [5]int{})
	}
	if !reportWalk {
		t.Fatal("no sample retained the failed walk's run window")
	}
	var again DiagnosticAttempt
	var next finding
	_, _, _, handled, _ = decodeGPUDiagnosedLevel(
		nil, &next, &again, wire.ISO23634.Mask(), session, 0,
	)
	if !handled || again.DetectorTrace.RejectCounts != counts ||
		!slices.Equal(again.DetectorTrace.Rejections, samples) {
		t.Fatal("repeated GPU diagnosis changed the rejection counts, samples or report order")
	}
}

func TestGPUDiagnosticReportsTheCurrentDockedSecondary(t *testing.T) {
	payload := []byte("docked secondary on the diagnosed batch")
	version := image.Pt(4, 4)
	frame, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 12, SymbolNumber: 2,
		SymbolPositions: []int{0, 2}, SymbolVersions: []image.Point{version, version}, SymbolECCLevels: []int{0, 0},
	}, payload)
	if err != nil {
		t.Fatal(err)
	}
	session := openDiagnosticSession(t, frame, 1)
	var f finding
	detail := DiagnosticAttempt{
		wantImage: func(stage string) bool { return stage == "finders" || stage == "grid" },
	}
	data, _, _, handled, _ := decodeGPUDiagnosedLevel(
		nil, &f, &detail, wire.ISO23634.Mask(), session, 0,
	)
	if !handled || !detail.Batched || !bytes.Equal(messageTransmission(data), isoPayload(payload)) {
		t.Fatalf("diagnosed docked read handled=%v batched=%v payload=%q", handled, detail.Batched, messageTransmission(data))
	}
	if len(detail.Secondaries) != 1 {
		t.Fatalf("diagnosed read reported %d secondary symbols, want one", len(detail.Secondaries))
	}
	secondary := detail.Secondaries[0]
	if secondary.HostIndex != 0 || secondary.Result != core.Success || !secondary.Matrix.HasPixels() ||
		!secondary.HasTransform || len(secondary.Classification.Colors) == 0 {
		t.Fatalf("diagnosed secondary is missing its decode evidence: %+v", secondary)
	}
	for _, stage := range []string{"finders", "grid"} {
		if detail.Overlays[SecondaryOverlayName(0, stage)] == nil {
			t.Errorf("no device-drawn secondary %s image", stage)
		}
	}
}

// TestGPUDiagnosticOverlayMatchesHostDrawing holds the device's overlay
// painter to the host's: the same segments over the same frame give the same
// pixels, later segments covering earlier ones and the rest of the frame
// opaque. The segments run along the axes and between whole pixels, where the
// device's single precision and the host's double precision step through the
// same pixels.
func TestGPUDiagnosticOverlayMatchesHostDrawing(t *testing.T) {
	img, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, []byte("overlay"))
	if err != nil {
		t.Fatalf("encode overlay symbol: %v", err)
	}
	session := openDiagnosticSession(t, img, 1)
	d, _, diagnostics, release, err := session.DecodeLevelBatchDiagnosed(
		0, []wire.Variant{wire.ISO23634}, nil, detect.FinderFamilyCurrent.Mask(),
		detect.IntensiveDetect, nil, detect.BatchImages{Inputs: true},
	)
	if err != nil {
		t.Fatalf("diagnosed batch: %v", err)
	}
	defer release()
	if len(diagnostics.Passes) == 0 || diagnostics.Passes[0].Input == nil {
		t.Fatal("the diagnosed batch returned no pass image to draw over")
	}
	red := color.NRGBA{255, 0, 0, 255}
	green := color.NRGBA{0, 255, 0, 255}
	segments := &overlay.Segments{Frame: image.Rect(0, 0, d.BM.Width, d.BM.Height)}
	segments.Line(core.Pt(10, 20), core.Pt(90, 20), 5, red)
	segments.Line(core.Pt(40, 5), core.Pt(40, 60), 3, green)
	segments.Line(core.Pt(70, 70), core.Pt(70, 70), 7, red)
	// Off the frame on two sides, so clipping is exercised too.
	segments.Line(core.Pt(-5, 2), core.Pt(float64(d.BM.Width+5), 2), 4, green)
	got, err := d.DrawOverlay(segments.List)
	if err != nil {
		t.Fatalf("device overlay: %v", err)
	}
	frame := diagnostics.Passes[0].Input
	want := image.NewNRGBA(frame.Rect)
	copy(want.Pix, frame.Pix)
	host := overlay.Image{NRGBA: want}
	for _, segment := range segments.List {
		host.Line(segment.A, segment.B, segment.Thickness, segment.Color)
	}
	if !bytes.Equal(got.Pix, want.Pix) {
		differ := 0
		for i := range got.Pix {
			if got.Pix[i] != want.Pix[i] {
				differ++
			}
		}
		t.Fatalf("device overlay differs from the host drawing in %d of %d bytes", differ, len(got.Pix))
	}
}

// TestGPUDiagnosedLevelDrawsOnlyWrittenOverlays counts the overlays one
// diagnosed level brings back. A whole read's count also depends on which
// levels its partial trace keeps; one level's does not. An overlay the run
// does not write is recorded without an image, so the report numbers it.
func TestGPUDiagnosedLevelDrawsOnlyWrittenOverlays(t *testing.T) {
	img, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, []byte("one level"))
	if err != nil {
		t.Fatalf("encode level symbol: %v", err)
	}
	for _, tc := range []struct {
		name  string
		stage string
		drawn int64
	}{
		{name: "text only"},
		{name: "grid only", stage: "grid", drawn: 1},
		{name: "finders only", stage: "finders", drawn: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := openDiagnosticSession(t, img, 1)
			detail := &DiagnosticAttempt{wantImage: func(stage string) bool { return stage == tc.stage }}
			phaseprobe.Enable()
			data, _, _, handled, _ := decodeGPUDiagnosedLevel(
				nil, &finding{}, detail, wire.ISO23634.Mask(), session, 0,
			)
			counts := phaseprobe.SnapshotCounts()
			phaseprobe.Disable()
			if data == nil || !handled {
				t.Fatalf("diagnosed level decoded %v, handled %t", data, handled)
			}
			if got := counts["download.diag_overlay"].Ops; got != tc.drawn {
				t.Fatalf("%d overlays came down, want %d", got, tc.drawn)
			}
			for _, name := range []string{"finders", "grid"} {
				img, recorded := detail.Overlays[name]
				if !recorded || (img != nil) != (name == tc.stage) {
					t.Errorf("overlay %s recorded %t with image %t", name, recorded, img != nil)
				}
			}
		})
	}
}

// bentSymbol is a symbol whose middle rows are pushed sideways by up to
// bend modules while its corners stay put, so a grid through the four finder
// centres misses the middle and only a resample through the alignment
// patterns, which move with their rows, reads it.
func bentSymbol(t *testing.T, payload []byte, version image.Point, bend float64) image.Image {
	t.Helper()
	const module = 8
	symbol, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: module, SymbolNumber: 1,
		SymbolPositions: []int{0}, SymbolVersions: []image.Point{version},
		SymbolECCLevels: []int{3},
	}, payload)
	if err != nil {
		t.Fatalf("encode bent symbol: %v", err)
	}
	b := symbol.Bounds()
	const margin = 4 * module
	frame := image.NewNRGBA(image.Rect(0, 0, b.Dx()+2*margin, b.Dy()+2*margin))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	// The finder centres sit 3.5 modules in from each edge; the shift is zero
	// there and peaks halfway between them.
	span := float64(b.Dy())/module - 7
	for y := range b.Dy() {
		along := min(1, max(0, (float64(y)/module-3.5)/span))
		shift := int(math.Round(bend * module * (1 - math.Abs(2*along-1))))
		row := image.Rect(margin+shift, margin+y, margin+shift+b.Dx(), margin+y+1)
		draw.Draw(frame, row, symbol, image.Pt(b.Min.X, b.Min.Y+y), draw.Src)
	}
	return frame
}

// TestGPUDiagnosticReportsTheDeviceAlignmentSearch holds a diagnosed read
// whose direct sample fails and whose alignment retry decodes to the whole
// report of that fallback: the direct sample as the attempt's sample, then the
// alignment search the device ran, with its pattern grid, the patterns it
// found, the rectangles its blocks came from and its resample, drawn on the
// device, and the walk of the resample admitted.
func TestGPUDiagnosticReportsTheDeviceAlignmentSearch(t *testing.T) {
	payload := bytes.Repeat([]byte("bent rows need the alignment patterns "), 10)
	img := bentSymbol(t, payload, image.Pt(17, 17), 0.65)
	session := openDiagnosticSession(t, img, 1)
	var f finding
	detail := &DiagnosticAttempt{}
	phaseprobe.Enable()
	data, _, _, handled, _ := decodeGPUDiagnosedLevel(nil, &f, detail, wire.ISO23634.Mask(), session, 0)
	counts := phaseprobe.SnapshotCounts()
	phaseprobe.Disable()
	if !handled || data == nil || !bytes.Equal(data.Data, payload) {
		t.Fatalf("diagnosed level handled %t, decoded %v", handled, data != nil)
	}
	if !f.attempt.AlignmentRetry {
		t.Fatal("the direct sample decoded; the fixture no longer needs its alignment patterns")
	}
	if detail.Sampled == nil || len(detail.Alignments) != 1 {
		t.Fatalf("sampled %t, alignment searches %d", detail.Sampled != nil, len(detail.Alignments))
	}
	search := detail.Alignments[0]
	found := 0
	for _, p := range search.Patterns {
		found += p.FoundCount
	}
	if !search.Attempted || search.Reason != "" || search.Grid.X < 3 || search.Grid.Y < 3 ||
		len(search.Patterns) != search.Grid.X*search.Grid.Y || found <= 4 || len(search.Rectangles) == 0 {
		t.Fatalf("alignment search %+v found %d patterns", search, found)
	}
	if search.Matrix == nil || bytes.Equal(search.Matrix.Pix, detail.Sampled.Pix) {
		t.Fatal("the alignment search carries no resample of its own")
	}
	if len(detail.Primary) < 2 {
		t.Fatalf("primary walks %d, want the direct one and the resample's", len(detail.Primary))
	}
	direct, resample := detail.Primary[0], detail.Primary[len(detail.Primary)-1]
	if direct.CorrectionAttempted && direct.CorrectionResult == core.Success ||
		!resample.Admitted || resample.CorrectionResult != core.Success {
		t.Fatalf("primary walks %d; the direct one must fail and the resample's be admitted", len(detail.Primary))
	}
	if detail.Overlays[AlignmentImageName(0)] == nil {
		t.Fatal("the device drew no alignment overlay")
	}
	if counts["download.diag_alignment"].Ops == 0 {
		t.Fatal("the alignment search did not come from the device")
	}
}

// TestGPUBatchSkipsTheAlignmentRetryOfADecodedDirectRead holds the batch to
// the host's order: a symbol with alignment patterns whose direct sample
// decodes gets no alignment resample beside it.
func TestGPUBatchSkipsTheAlignmentRetryOfADecodedDirectRead(t *testing.T) {
	payload := bytes.Repeat([]byte("a straight symbol needs no alignment retry "), 10)
	session := openDiagnosticSession(t, bentSymbol(t, payload, image.Pt(17, 17), 0), 1)
	_, batch, release, err := session.DecodeLevelCurrentBatch(
		0, []wire.Variant{wire.ISO23634}, nil, detect.FinderFamilyCurrent.Mask(),
		detect.IntensiveDetect, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	decoded := false
	for _, attempt := range batch.Attempts {
		if attempt.AlignmentRetry {
			t.Fatalf("slot %d has an alignment retry beside its direct read", attempt.Slot)
		}
		decoded = decoded || attempt.Result.PayloadOK
	}
	if !decoded {
		t.Fatal("the direct sample did not decode; the fixture no longer tests the skip")
	}
}

// TestGPUBatchDecodesThroughTheAlignmentRetry holds an ordinary read of a
// symbol whose direct sample fails to the device's alignment retry: the
// resample decodes, and the search, its cells and its rectangles stay on the
// device, so only the result batch crosses.
func TestGPUBatchDecodesThroughTheAlignmentRetry(t *testing.T) {
	payload := bytes.Repeat([]byte("bent rows need the alignment patterns "), 10)
	session := openDiagnosticSession(t, bentSymbol(t, payload, image.Pt(17, 17), 0.65), 1)
	phaseprobe.Enable()
	d, batch, release, err := session.DecodeLevelCurrentBatch(
		0, []wire.Variant{wire.ISO23634}, nil, detect.FinderFamilyCurrent.Mask(),
		detect.IntensiveDetect, nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	var f finding
	data, stage, _, _ := decodeGPUPrimaryBatch(
		d, batch.Attempts, batch.Weighed, &f, wire.ISO23634.Mask(), detect.FinderFamilyCurrent,
	)
	counts := phaseprobe.SnapshotCounts()
	phaseprobe.Disable()
	if data == nil || stage != readDecoded || !bytes.Equal(data.Data, payload) {
		t.Fatalf("batch read stage %v, decoded %t", stage, data != nil)
	}
	if !f.attempt.AlignmentRetry {
		t.Fatal("the direct sample decoded; the fixture no longer needs its alignment patterns")
	}
	for label, count := range counts {
		if (strings.HasPrefix(label, "upload.") || strings.HasPrefix(label, "download.")) &&
			label != "download.primary_result_batch" {
			t.Fatalf("the alignment retry crossed %s: %+v", label, count)
		}
	}
	if got := counts["download.primary_result_batch"].Ops; got != 1 {
		t.Fatalf("alignment retry result downloads = %d, want 1", got)
	}
}

// TestGPUDiagnosticReadTakesTheBatchedRoute holds a `--diag` read of a device
// level to the batched route: it decodes, its attempt carries every pass the
// batch weighed and the device's sample of the decoding quad, and nothing
// crosses but the one result batch, that sample with the alignment search and
// sampler control beside it, and the pictures the run writes. A text-only run brings back no picture, and a run writing one stage
// brings back that stage's alone.
func TestGPUDiagnosticReadTakesTheBatchedRoute(t *testing.T) {
	payload := []byte("a diagnosed read stays on the batched route")
	img, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 32, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("encode diagnostic symbol: %v", err)
	}
	p := newPyramid(img)
	if p == nil || p.count() < 2 {
		t.Fatal("the diagnostic image does not hold at least two pyramid levels")
	}
	pictures := map[string]string{
		"download.diag_pass_input":      "input",
		"upload.diag_threshold_params":  "threshold_masks",
		"download.diag_pass_thresholds": "threshold_masks",
		"upload.diag_overlay_segments":  "overlay",
		"download.diag_overlay":         "overlay",
	}
	for _, tc := range []struct {
		name      string
		wantImage func(string) bool
		crossed   map[string]bool // the pictures that may cross, by kind
		overlays  []string
	}{
		{
			name:     "every image",
			crossed:  map[string]bool{"input": true, "threshold_masks": true, "overlay": true},
			overlays: []string{"finders", "grid"},
		},
		{
			name:      "text only",
			wantImage: func(string) bool { return false },
		},
		{
			name:      "grid only",
			wantImage: func(stage string) bool { return stage == "grid" },
			crossed:   map[string]bool{"overlay": true},
			overlays:  []string{"grid"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := openDiagnosticSession(t, img, p.count())
			phaseprobe.Enable()
			tr := &routeTrace{level: -1, detailed: true, wantImage: tc.wantImage, pictures: new(detect.DiagPictures)}
			data, _, _, ok := decodePyramidCapabilitiesWithGPU(
				p, tr, compiledCapabilities(),
				func(got *core.Bitmap, _ int) (*detect.GPUDecodeSession, error) {
					if err := session.ReplaceBase(got); err != nil {
						return nil, err
					}
					return session, nil
				},
			)
			counts := phaseprobe.SnapshotCounts()
			phaseprobe.Disable()
			if !ok || !bytes.Equal(messageTransmission(data), isoPayload(payload)) {
				t.Fatalf("diagnosed read = %q, ok=%v", messageTransmission(data), ok)
			}
			var decoded *DiagnosticAttempt
			for i := range tr.details {
				if tr.details[i].Stage == readDecoded.String() && tr.details[i].Route.Kind == "frame" {
					decoded = &tr.details[i]
				}
			}
			if decoded == nil {
				t.Fatal("no frame attempt decoded")
			}
			if !decoded.Batched {
				t.Fatal("the decoding frame attempt did not run on the batched route")
			}
			passes := len(decoded.Detector.Passes)
			if passes == 0 || len(decoded.PassInputs) != passes ||
				len(decoded.PassThresholds) != passes {
				t.Fatalf("passes %d, inputs %d, thresholds %d", passes,
					len(decoded.PassInputs), len(decoded.PassThresholds))
			}
			var rawHits, branches, survivors int
			for _, pass := range decoded.Detector.Passes {
				rawHits += pass.RawHits
				branches += pass.BranchBlue + pass.BranchRed
				for _, count := range pass.CrossSurvivors {
					survivors += count
				}
			}
			if rawHits == 0 || branches == 0 || survivors == 0 {
				t.Fatalf("diagnosed finder passes reported %d hits, %d branches and %d survivors",
					rawHits, branches, survivors)
			}
			var reportsCurrentScan bool
			for i, pass := range decoded.Detector.Passes {
				reported := decoded.DetectorTrace.FinderPasses[i]
				if len(pass.Candidates) >= 4 && len(pass.Scans) != 0 && len(reported.Scans) != 0 {
					reportsCurrentScan = true
				}
			}
			if !reportsCurrentScan {
				t.Fatal("the current finder report omitted its candidates or scan quads")
			}
			if degrees := decoded.Detector.PublishedScanDegrees(detect.FinderFamilyCurrent); degrees != 0 {
				t.Fatalf("published scan angle = %g, want the row scan", degrees)
			}
			// A retry the device's schedule skipped reports neither images nor
			// counters, since everything it holds is an earlier pass's.
			var skipped []int
			for i := range passes {
				input, thresholds := decoded.PassInputs[i], decoded.PassThresholds[i]
				if decoded.DetectorTrace.FinderPasses[i].Skipped {
					skipped = append(skipped, i)
					if pass := decoded.Detector.Passes[i]; input != nil || thresholds != nil ||
						pass.RawHits != 0 || len(pass.Scans) != 0 {
						t.Fatalf("skipped pass %d reports input %t, thresholds %t, %d hits and %d scans", i,
							input != nil, thresholds != nil, pass.RawHits, len(pass.Scans))
					}
					continue
				}
				if (input != nil) != tc.crossed["input"] || (thresholds != nil) != tc.crossed["threshold_masks"] {
					t.Fatalf("pass %d input %t thresholds %t, want %t and %t", i,
						input != nil, thresholds != nil, tc.crossed["input"], tc.crossed["threshold_masks"])
				}
			}
			// Which passes the read weighs depends on the compiled families. Where
			// it weighs the scheduled retries, the device prepares the average
			// retry on this symbol and skips the retries after it: the case where
			// a skipped pass would otherwise report the masks a populated one left.
			if len(skipped) != 0 && skipped[0] < 2 || passes > 2 && len(skipped) == 0 {
				t.Fatalf("skipped passes %v of %d, want the scheduled retries only", skipped, passes)
			}
			for _, name := range tc.overlays {
				if decoded.Overlays[name] == nil {
					t.Errorf("the device drew no %s overlay", name)
				}
			}
			// An overlay is held only where its stage is written, on every level.
			stages := map[string]string{
				"finders": "finders", "bsi_finders": "finders", "grid": "grid",
				"channel_offsets": "channel_offsets", AlignmentImageName(0): "alignment",
			}
			for _, detail := range tr.details {
				for name, img := range detail.Overlays {
					if img != nil && tc.wantImage != nil && !tc.wantImage(stages[name]) {
						t.Errorf("level %d attempt holds a %s overlay", detail.Route.Level, name)
					}
				}
			}
			// The device's own sample of the decoding quad, walked down to an
			// admitted primary: the text of the report, which every selection
			// keeps.
			if decoded.Sampled == nil || !decoded.Sampled.HasPixels() || decoded.Sampled.Width != decoded.Side.X {
				t.Fatalf("sampled grid %v for side %v", decoded.Sampled, decoded.Side)
			}
			if len(decoded.Primary) == 0 || !decoded.Primary[len(decoded.Primary)-1].Admitted {
				t.Fatalf("primary traces %d, none admitted", len(decoded.Primary))
			}
			allowed := map[string]bool{
				"upload.frame_base":               true,
				"download.primary_result_batch":   true,
				"download.diag_sampled_grid":      true,
				"download.diag_alignment":         true,
				"download.diag_sample_params":     true,
				"download.diag_finder_summaries":  true,
				"download.diag_finder_candidates": true,
				"download.diag_finder_rejections": true,
				"download.diag_pass_prepared":     true,
				"download.diag_secondary_records": true,
				"download.diag_secondary_grid":    true,
			}
			for label, count := range counts {
				if !strings.HasPrefix(label, "upload.") && !strings.HasPrefix(label, "download.") ||
					count.Ops == 0 || allowed[label] {
					continue
				}
				// Every picture the device prepares sends its digest first.
				if label == "download.diag_picture_digest" && len(tc.crossed) > 0 {
					continue
				}
				if kind, picture := pictures[label]; !picture || !tc.crossed[kind] {
					t.Errorf("the diagnosed read crossed %s %d times", label, count.Ops)
				}
			}
		})
	}
}
