//go:build !js

package read

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"strings"
	"testing"
	"time"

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

// TestStreamReadsOnTheBatchedDeviceRoute also reads with GPU stage times on,
// which must change neither what the frame reads nor what it transfers.
func TestStreamReadsOnTheBatchedDeviceRoute(t *testing.T) {
	payload := []byte("a stream frame reads in one device batch")
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("encode stream symbol: %v", err)
	}
	frame := streamDeviceFrame(t, symbol)
	warmStreamDevice(t, frame)
	for _, stages := range []bool{false, true} {
		t.Run(fmt.Sprintf("stages=%t", stages), func(t *testing.T) {
			checkStreamBatchedRead(t, frame, payload, stages)
		})
	}
}

func checkStreamBatchedRead(t *testing.T, frame image.Image, payload []byte, stages bool) {
	t.Helper()
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	phaseprobe.Enable()
	t.Cleanup(phaseprobe.Disable)
	if stages {
		phaseprobe.EnableStages()
		t.Cleanup(phaseprobe.DisableStages)
	}
	got, err := s.Decode(frame)
	counts := streamTransfers(phaseprobe.SnapshotCounts())
	if batches := phaseprobe.TakeBatches(); (len(batches) != 0) != stages {
		t.Errorf("the frame reported %d batches of stage times", len(batches))
	}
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
	if !s.LastReadOnGPU() {
		t.Fatal("a frame the device read does not say so")
	}
	if _, err := s.Decode(frame); err != nil || s.LastReadOnGPU() {
		t.Fatalf("a frame read at the remembered position: %v, read on the GPU %t", err, s.LastReadOnGPU())
	}
	detect.SetGPURoutesDisabled(true)
	defer detect.SetGPURoutesDisabled(false)
	var cpu Stream
	if got, err := cpu.Decode(frame); err != nil || !bytes.Equal(got, isoPayload(payload)) || cpu.LastReadOnGPU() {
		t.Fatalf("a frame read on the CPU: %q, %v, read on the GPU %t", got, err, cpu.LastReadOnGPU())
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

// leaseFrame places one symbol on a plain frame of the given size.
func leaseFrame(t *testing.T, payload []byte, width, height int) image.Image {
	t.Helper()
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("encode %q: %v", payload, err)
	}
	b := symbol.Bounds()
	frame := image.NewNRGBA(image.Rect(0, 0, width, height))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255}),
		image.Point{}, draw.Src)
	draw.Draw(frame, b.Sub(b.Min).Add(image.Pt(32, 32)), symbol, b.Min, draw.Src)
	if err := detect.AutomaticGPURouteAvailable(width, height); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	return frame
}

// decodeWithin fails the test unless the read returns inside a bound, since a
// read waiting on a lease nothing will release never returns at all.
func decodeWithin(t *testing.T, name string, read func() ([]byte, error), want []byte) {
	t.Helper()
	type result struct {
		got []byte
		err error
	}
	done := make(chan result, 1)
	go func() {
		got, err := read()
		done <- result{got, err}
	}()
	select {
	case r := <-done:
		if r.err != nil || !bytes.Equal(r.got, isoPayload(want)) {
			t.Fatalf("%s = %q, %v", name, r.got, r.err)
		}
	case <-time.After(60 * time.Second):
		t.Fatalf("%s did not return", name)
	}
}

// TestStreamResizesWithoutWaitingOnItself feeds one stream two frame sizes in
// turn: the session the first size leased must not hold up the second.
func TestStreamResizesWithoutWaitingOnItself(t *testing.T) {
	sizes := []image.Point{{1280, 1024}, {1024, 1280}, {1280, 1024}}
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	for i, size := range sizes {
		payload := []byte(fmt.Sprintf("stream frame %d at %dx%d", i, size.X, size.Y))
		frame := leaseFrame(t, payload, size.X, size.Y)
		warmStreamDevice(t, frame)
		decodeWithin(t, fmt.Sprintf("frame %d", i), func() ([]byte, error) { return s.Decode(frame) }, payload)
		if s.gpuSession == nil {
			t.Fatalf("frame %d took no device session", i)
		}
	}
}

// TestStreamsAndOneShotReadsInterleave reads two live streams and one-shot
// reads on one goroutine. Each read takes the workspace from the stream parked
// before it, and a stream whose session was taken opens another on its next
// frame; one that kept its session replays its recorded batch.
func TestStreamsAndOneShotReadsInterleave(t *testing.T) {
	frames := [2]image.Image{
		leaseFrame(t, []byte("the first live stream"), 1280, 1024),
		leaseFrame(t, []byte("the second live stream"), 1280, 1024),
	}
	payloads := [2][]byte{[]byte("the first live stream"), []byte("the second live stream")}
	oneShotPayload := []byte("a one-shot read between the streams")
	oneShot := leaseFrame(t, oneShotPayload, 1280, 1024)
	warmStreamDevice(t, frames[0])
	var streams [2]Stream
	t.Cleanup(func() {
		for i := range streams {
			_ = streams[i].Close()
		}
	})
	for round := range 2 {
		for i := range streams {
			decodeWithin(t, fmt.Sprintf("round %d stream %d", round, i),
				func() ([]byte, error) { return streams[i].Decode(frames[i]) }, payloads[i])
		}
		decodeWithin(t, fmt.Sprintf("round %d one-shot", round),
			func() ([]byte, error) { return Decode(oneShot) }, oneShotPayload)
	}
	// Uncontended, a stream keeps its session, and with it the batch it
	// recorded, from one frame to the next.
	decodeWithin(t, "uncontended frame", func() ([]byte, error) { return streams[0].Decode(frames[0]) }, payloads[0])
	kept := streams[0].gpuSession
	decodeWithin(t, "replayed frame", func() ([]byte, error) { return streams[0].Decode(frames[0]) }, payloads[0])
	if kept == nil || streams[0].gpuSession != kept {
		t.Fatal("an uncontended stream did not keep its device session")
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
