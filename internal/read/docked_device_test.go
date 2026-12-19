//go:build !js

package read

import (
	"bytes"
	"errors"
	"image"
	"slices"
	"testing"

	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// warmDockedDevice readies the device route for frames of a size, or skips the
// test where there is none.
func warmDockedDevice(t *testing.T, size image.Point) {
	t.Helper()
	if err := detect.AutomaticGPURouteAvailable(size.X, size.Y); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	warmStreamDevice(t, image.NewNRGBA(image.Rectangle{Max: size}))
}

// TestDevicePartialReadTriesEachSymbolOnce covers the last symbol of a code too
// fine for the halved scale, so the device reads the primary on the finest one.
// The host must not read again what the batch's walk already tried there.
func TestDevicePartialReadTriesEachSymbolOnce(t *testing.T) {
	code, payload, _, right := dockedRow(t, 4)
	size := image.Pt(1920, 1080)
	warmDockedDevice(t, size)
	var s Stream
	defer func() { _ = s.Close() }()
	_, err := s.DecodeMessage(framed(code, size, right))
	var partial *PartialError
	if !errors.As(err, &partial) {
		t.Fatalf("error %v, want a partial read", err)
	}
	if s.work.deviceDocked != 1 {
		t.Fatalf("the device did not correct the primary: %+v", s.work)
	}
	if s.work.secondaryReads != 2 {
		t.Errorf("%d secondary reads, want one for each of two symbols", s.work.secondaryReads)
	}
	var got []byte
	var at []int
	for _, part := range partial.Parts {
		data, ok := part.Bytes()
		if !ok {
			t.Fatalf("position %d holds no byte runs", part.Position)
		}
		got, at = append(got, data...), append(at, part.Position)
	}
	if !slices.Equal(at, []int{0, 3}) || !bytes.HasPrefix(payload, got) || len(got) != len(payload)-dockedCapacity(t, 2) {
		t.Errorf("positions %v with %d of %d bytes", at, len(got), len(payload))
	}
}

// TestSecondaryReadsCountEveryAttempt reads a whole code on the device, then
// gives the batch of a partly covered one a second attempt at the same symbol.
// Both attempts read their secondaries, though only one code comes of them.
func TestSecondaryReadsCountEveryAttempt(t *testing.T) {
	code, payload, _, right := dockedRow(t, 4)
	size := image.Pt(1920, 1080)
	warmDockedDevice(t, size)
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	message, err := s.DecodeMessage(framed(code, size))
	if err != nil || !bytes.Equal(message.Data, payload) {
		t.Fatalf("whole code: %v", err)
	}
	if !s.LastReadOnGPU() || s.work.secondaryReads != 2 {
		t.Errorf("a complete device read counted %+v, want its two secondary reads", s.work)
	}

	f := &streamFrame{s: &s}
	capabilities := wire.ISO23634.Mask()
	d, batch := replayBatch(t, f, framed(code, size, right), capabilities)
	again := batch.Attempts[0]
	again.Slot++
	batch.Attempts = append(batch.Attempts, again)
	read := streamDeviceRead{unjudged: detect.FinderFamilyCurrent.Mask()}
	read.readCurrentBatch(d, batch, capabilities, &f.work)
	if read.docked == nil || len(read.docked.nodes) != 2 {
		t.Fatalf("the two attempts did not merge to the two symbols in view: %+v", read.docked)
	}
	if f.work.secondaryReads != 4 {
		t.Errorf("%d secondary reads, want two for each of two attempts", f.work.secondaryReads)
	}
}

// replayBatch replays the batch a frame's finest level gets, which must hold one
// attempt. The frame holds the device until the test ends.
func replayBatch(t *testing.T, f *streamFrame, img image.Image, capabilities wire.Capabilities) (*detect.PrimaryDetector, detect.PrimaryBatch) {
	t.Helper()
	p := newPyramid(img)
	f.begin()
	session := f.takeGPU(img, p)
	if session == nil {
		t.Fatal("the device did not take the frame")
	}
	t.Cleanup(func() { f.releaseGPU(capabilities, detect.FinderFamilyCurrent.Mask()) })
	variants, n := currentObservationVariants(capabilities)
	d, batch, _, err := session.ReplayLevelBatch(
		streamGPULevel(p, img.Bounds().Dy()), variants[:n], nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect,
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(batch.Attempts) != 1 {
		t.Fatalf("the batch has %d attempts, want one to double", len(batch.Attempts))
	}
	return d, batch
}

// TestAttemptsThatCompleteEachOtherAreADeviceRead gives a batch two attempts that
// each have the corners on one side pulled off the primary, so that each misses
// the symbol docked there. No canvas but the batch's is needed for the message, so
// the level is read on the device just as where one attempt has it all.
func TestAttemptsThatCompleteEachOtherAreADeviceRead(t *testing.T) {
	code, payload, _, _ := dockedRow(t, 4)
	size := image.Pt(1920, 1080)
	warmDockedDevice(t, size)
	var s Stream
	t.Cleanup(func() { _ = s.Close() })
	f := &streamFrame{s: &s}
	capabilities := wire.ISO23634.Mask()
	d, batch := replayBatch(t, f, framed(code, size), capabilities)
	whole := batch.Attempts[0]
	batch.Attempts = nil
	for slot, corners := range [][2]int{{1, 2}, {0, 3}} {
		attempt := whole
		attempt.Slot = slot
		for _, corner := range corners {
			attempt.Patterns[corner].Center.X += 8 * 4
		}
		alone := detect.PrimaryBatch{Weighed: batch.Weighed, Attempts: []detect.PrimaryBatchAttempt{attempt}}
		var read streamDeviceRead
		if read.readCurrentBatch(d, alone, capabilities, &f.work); read.data != nil || read.docked == nil || len(read.docked.nodes) != 2 {
			t.Fatalf("attempt %d does not read two of the three symbols by itself", slot)
		}
		batch.Attempts = append(batch.Attempts, attempt)
	}
	read := streamDeviceRead{unjudged: detect.FinderFamilyCurrent.Mask()}
	stop := read.readCurrentBatch(d, batch, capabilities, &f.work)
	if !stop || read.data == nil || !bytes.Equal(read.data.Data, payload) {
		t.Fatal("the two attempts together are not a read message")
	}
	if read.unjudged != 0 || !read.f.located || read.docked != nil {
		t.Errorf("the batch finished the message, but left %+v", read)
	}
}
