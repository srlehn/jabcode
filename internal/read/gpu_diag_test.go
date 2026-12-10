//go:build !js

package read

import (
	"bytes"
	"image"
	"image/color"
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
	want := diagBitmapNRGBA(diagnostics.Passes[0].Input)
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

// diagBitmapNRGBA is the frame a host overlay draws on: the device's pixels,
// opaque.
func diagBitmapNRGBA(bm *core.Bitmap) *image.NRGBA {
	dst := image.NewNRGBA(image.Rect(0, 0, bm.Width, bm.Height))
	copy(dst.Pix, bm.Pix)
	for i := 3; i < len(dst.Pix); i += 4 {
		dst.Pix[i] = 255
	}
	return dst
}

// TestGPUDiagnosticReadTakesTheBatchedRoute holds a `--diag` read of a device
// level to the batched route: it decodes, its attempt carries every pass the
// batch weighed and the device's sample of the decoding quad, and nothing
// crosses but the one result batch, that sample and the pictures the run
// writes. A text-only run brings back no picture, and a run writing one stage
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
			tr := &routeTrace{level: -1, detailed: true, wantImage: tc.wantImage}
			data, _, ok := decodePyramidCapabilitiesWithGPU(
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
			if passes == 0 || len(decoded.DetectorTrace.PassInputs) != passes ||
				len(decoded.PassThresholds) != passes {
				t.Fatalf("passes %d, inputs %d, thresholds %d", passes,
					len(decoded.DetectorTrace.PassInputs), len(decoded.PassThresholds))
			}
			for i := range passes {
				input, thresholds := decoded.DetectorTrace.PassInputs[i], decoded.PassThresholds[i]
				if input.HasPixels() != tc.crossed["input"] || (thresholds != nil) != tc.crossed["threshold_masks"] {
					t.Fatalf("pass %d input %t thresholds %t, want %t and %t", i,
						input.HasPixels(), thresholds != nil, tc.crossed["input"], tc.crossed["threshold_masks"])
				}
			}
			for _, name := range tc.overlays {
				if decoded.Overlays[name] == nil {
					t.Errorf("the device drew no %s overlay", name)
				}
			}
			// An overlay is held only where its stage is written, on every level.
			stages := map[string]string{"finders": "finders", "bsi_finders": "finders", "grid": "grid"}
			for _, detail := range tr.details {
				for name, img := range detail.Overlays {
					if img != nil && tc.wantImage != nil && !tc.wantImage(stages[name]) {
						t.Errorf("level %d attempt holds a %s overlay", detail.Route.Level, name)
					}
				}
			}
			// The device's own sample of the decoding quad, walked as the staged
			// route walked it, down to an admitted primary: the text of the report,
			// which every selection keeps.
			if decoded.Sampled == nil || !decoded.Sampled.HasPixels() || decoded.Sampled.Width != decoded.Side.X {
				t.Fatalf("sampled grid %v for side %v", decoded.Sampled, decoded.Side)
			}
			if len(decoded.Primary) == 0 || !decoded.Primary[len(decoded.Primary)-1].Admitted {
				t.Fatalf("primary traces %d, none admitted", len(decoded.Primary))
			}
			allowed := map[string]bool{
				"upload.frame_base":             true,
				"download.primary_result_batch": true,
				"download.diag_sampled_grid":    true,
			}
			for label, count := range counts {
				if !strings.HasPrefix(label, "upload.") && !strings.HasPrefix(label, "download.") ||
					count.Ops == 0 || allowed[label] {
					continue
				}
				if kind, picture := pictures[label]; !picture || !tc.crossed[kind] {
					t.Errorf("the diagnosed read crossed %s %d times", label, count.Ops)
				}
			}
		})
	}
}
