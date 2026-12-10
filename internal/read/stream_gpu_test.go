//go:build !js

package read

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/phaseprobe"
)

// streamDeviceFrame places img on a plain frame large enough for the automatic
// device route, so a Stream reads it there.
func streamDeviceFrame(t *testing.T, img image.Image) image.Image {
	t.Helper()
	b := img.Bounds()
	side := max(b.Dx(), b.Dy(), 1100)
	frame := image.NewNRGBA(image.Rect(0, 0, side+64, side+64))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255}),
		image.Point{}, draw.Src)
	draw.Draw(frame, b.Sub(b.Min).Add(image.Pt(32, 32)), img, b.Min, draw.Src)
	if err := detect.AutomaticGPURouteAvailable(frame.Rect.Dx(), frame.Rect.Dy()); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	return frame
}

// warmStreamDevice waits for the device route's kernels, which a read never
// does, so the frames below take the batched route rather than the warm-up's
// host fallback.
func warmStreamDevice(t *testing.T, frame image.Image) {
	t.Helper()
	b := frame.Bounds()
	WarmGPUForFrame(b.Dx(), b.Dy())
	detect.WaitAutomaticGPUDecodeWarm()
}

func streamTransfers(counts map[string]phaseprobe.Counter) map[string]int {
	crossed := map[string]int{}
	for label, count := range counts {
		if (strings.HasPrefix(label, "upload.") || strings.HasPrefix(label, "download.")) && count.Ops != 0 {
			crossed[label] = int(count.Ops)
		}
	}
	return crossed
}

func TestStreamReadsOnTheBatchedDeviceRoute(t *testing.T) {
	payload := []byte("a stream frame reads in one device batch")
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("encode stream symbol: %v", err)
	}
	frame := streamDeviceFrame(t, symbol)
	warmStreamDevice(t, frame)
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	phaseprobe.Enable()
	t.Cleanup(phaseprobe.Disable)
	got, err := s.Decode(frame)
	counts := streamTransfers(phaseprobe.SnapshotCounts())
	if err != nil || !bytes.Equal(got, isoPayload(payload)) {
		t.Fatalf("stream decode = %q, %v", got, err)
	}
	if s.gpuSession == nil {
		t.Fatal("the stream holds no device session")
	}
	want := map[string]int{"upload.frame_base": 1, "download.primary_result_batch": 1}
	for label, ops := range counts {
		if want[label] != ops {
			t.Errorf("the frame crossed %s %d times, want %d", label, ops, want[label])
		}
	}
	for label, ops := range want {
		if counts[label] != ops {
			t.Errorf("the frame crossed %s %d times, want %d", label, counts[label], ops)
		}
	}
	if s.work.correctionChains != 1 || len(s.ring) != 1 || !s.ring[0].f.located {
		t.Fatalf("work %+v, ring %+v", s.work, s.ring)
	}
}

// TestStreamReplaysTheLevelBatchOnTheNextFrame holds a replayed recording to
// the frame ReplaceBase uploaded after it was recorded: a second symbol
// elsewhere in the same geometry, which the first frame's quad cannot seed.
func TestStreamReplaysTheLevelBatchOnTheNextFrame(t *testing.T) {
	payloads := [][]byte{
		[]byte("the first frame records the level batch"),
		[]byte("the second frame replays it over new pixels"),
	}
	frames := make([]image.Image, len(payloads))
	for i, payload := range payloads {
		symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, payload)
		if err != nil {
			t.Fatalf("encode stream symbol %d: %v", i, err)
		}
		b := symbol.Bounds()
		frame := image.NewNRGBA(image.Rect(0, 0, 1280, 1024))
		draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255}),
			image.Point{}, draw.Src)
		at := image.Pt(32, 32)
		if i == 1 {
			at = image.Pt(1280-32-b.Dx(), 1024-32-b.Dy())
		}
		draw.Draw(frame, b.Sub(b.Min).Add(at), symbol, b.Min, draw.Src)
		frames[i] = frame
	}
	if err := detect.AutomaticGPURouteAvailable(1280, 1024); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	warmStreamDevice(t, frames[0])
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	phaseprobe.Enable()
	t.Cleanup(phaseprobe.Disable)
	for i, frame := range frames {
		got, err := s.Decode(frame)
		if err != nil || !bytes.Equal(got, isoPayload(payloads[i])) {
			t.Fatalf("frame %d = %q, %v", i, got, err)
		}
	}
	counts := streamTransfers(phaseprobe.SnapshotCounts())
	if counts["upload.frame_base"] != len(frames) || len(counts) != 2 ||
		counts["download.primary_result_batch"] < len(frames) {
		t.Fatalf("the frames crossed %v", counts)
	}
}

// TestStreamFusesComplementaryDamageOnTheDeviceRoute holds the device route to
// the cross-frame evidence the host route banks: neither frame reads alone,
// and the device's failed reads still reach the aggregate correction.
func TestStreamFusesComplementaryDamageOnTheDeviceRoute(t *testing.T) {
	payload := bytes.Repeat([]byte("complementary stream evidence "), 3)
	frames := complementaryDamageFrames(t, payload)
	for i := range frames {
		frames[i] = streamDeviceFrame(t, frames[i])
	}
	warmStreamDevice(t, frames[0])
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	phaseprobe.Enable()
	t.Cleanup(phaseprobe.Disable)
	if got, err := s.Decode(frames[0]); err == nil {
		t.Fatalf("first frame decoded alone as %q", got)
	}
	if s.gpuSession == nil {
		t.Fatal("the stream holds no device session")
	}
	// One batch read the frame, and the device's failure, not a host locate,
	// is what the group banked.
	counts := streamTransfers(phaseprobe.SnapshotCounts())
	if counts["download.primary_result_batch"] != 1 || len(counts) != 2 || len(s.group.snaps) != 1 {
		t.Fatalf("first frame crossed %v and banked %d observations", counts, len(s.group.snaps))
	}
	got, err := s.Decode(frames[1])
	if err != nil || !bytes.Equal(got, isoPayload(payload)) {
		t.Fatalf("complementary aggregate = %q, %v", got, err)
	}
	if s.work.correctionChains > 1 {
		t.Fatalf("aggregate exceeded correction quota: %+v", s.work)
	}
}
