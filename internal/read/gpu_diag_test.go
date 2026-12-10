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
		detect.IntensiveDetect, nil,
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
// level to the batched route: it decodes, its attempt carries the image and
// masks of every pass the batch weighed and the overlays the device drew, and
// nothing crosses but the one result batch and those images.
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
	session := openDiagnosticSession(t, img, p.count())
	phaseprobe.Enable()
	tr := &routeTrace{level: -1, detailed: true}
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
		len(decoded.DetectorTrace.PassChannels) != passes {
		t.Fatalf("passes %d, inputs %d, masks %d", passes,
			len(decoded.DetectorTrace.PassInputs), len(decoded.DetectorTrace.PassChannels))
	}
	for i, channels := range decoded.DetectorTrace.PassChannels {
		if !decoded.DetectorTrace.PassInputs[i].HasPixels() || !channels[0].HasPixels() {
			t.Fatalf("pass %d image or masks have no pixels", i)
		}
	}
	for _, name := range []string{"finders", "grid"} {
		if decoded.Overlays[name] == nil {
			t.Errorf("the device drew no %s overlay", name)
		}
	}
	// The device's own sample of the decoding quad, walked as the staged route
	// walked it, down to an admitted primary.
	if decoded.Sampled == nil || !decoded.Sampled.HasPixels() || decoded.Sampled.Width != decoded.Side.X {
		t.Fatalf("sampled grid %v for side %v", decoded.Sampled, decoded.Side)
	}
	if len(decoded.Primary) == 0 || !decoded.Primary[len(decoded.Primary)-1].Admitted {
		t.Fatalf("primary traces %d, none admitted", len(decoded.Primary))
	}
	allowed := map[string]bool{
		"upload.frame_base":             true,
		"download.primary_result_batch": true,
		"download.diag_pass_input":      true,
		"download.diag_pass_masks":      true,
		"download.diag_sampled_grid":    true,
		"upload.diag_overlay_segments":  true,
		"download.diag_overlay":         true,
	}
	for label, count := range counts {
		if (strings.HasPrefix(label, "upload.") || strings.HasPrefix(label, "download.")) &&
			count.Ops != 0 && !allowed[label] {
			t.Errorf("the diagnosed read crossed %s %d times", label, count.Ops)
		}
	}
}
