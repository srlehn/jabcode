//go:build !js

package read

import (
	"bytes"
	"image"
	"slices"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// consensusFrame has a large stray FP2 outvote the real one beside an upright
// symbol, so the selected quad is inconsistent on every pass and direction,
// and only the geometric consensus over the candidates puts the real FP2 back.
// The host's sampler runs it, so the CPU route reads the frame.
func consensusFrame(t *testing.T) (frame *image.NRGBA, want []byte) {
	t.Helper()
	const payload = "the device puts the real corner back"
	frame = strayFrame(rowQuadSymbol(t, payload), core.PointF{X: 164, Y: 164}, 0,
		strayCorner{finder: 2, at: core.PointF{X: 480, Y: 560}, module: 16},
	)
	defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
	detect.SetGPURoutesDisabled(true)
	want, err := Decode(frame)
	if err != nil || !bytes.Equal(want, isoPayload([]byte(payload))) {
		t.Fatalf("CPU route: Decode = %q, %v", want, err)
	}
	return frame, want
}

// consensusSession is a device session over frame, held until the test ends.
func consensusSession(t *testing.T, frame image.Image) *detect.GPUDecodeSession {
	t.Helper()
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	session, err := detect.NewGPUDecodeSessionWithDevice(device, core.BitmapFromImage(frame), 1)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU session: %v", err)
	}
	t.Cleanup(func() {
		if err := session.Close(); err != nil {
			t.Errorf("close GPU session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU kernels: %v", err)
	}
	return session
}

// TestDeviceConsensusRepairsAnInconsistentQuad holds the device batch to the
// CPU route's read of a frame only the consensus reads, byte for byte, for the
// two routes to reach the same outcome.
func TestDeviceConsensusRepairsAnInconsistentQuad(t *testing.T) {
	frame, want := consensusFrame(t)
	session := consensusSession(t, frame)
	variants := []wire.Variant{wire.ISO23634}
	if err := session.PrepareCurrentPyramidBatch(variants, nil, detect.IntensiveDetect, nil); err != nil {
		t.Fatalf("prepare GPU batch: %v", err)
	}
	d, batch, release, err := session.DecodeLevelCurrentBatch(
		0, variants, nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect, nil,
	)
	if err != nil {
		t.Fatalf("GPU batch: %v", err)
	}
	defer release()
	var f finding
	data, _, _, _ := decodeGPUPrimaryBatch(
		d, batch.Attempts, batch.Weighed, &f, wire.ISO23634.Mask(), detect.FinderFamilyCurrent,
	)
	if data == nil || !bytes.Equal(data.ReaderTransmission, want) {
		t.Fatalf("the device batch read %v of %d attempts, want %q", data, len(batch.Attempts), want)
	}
}

// TestRowRepairLeavesTheFamilyUnjudged replays the frame as a stream does,
// where the consensus repairs the rows' quad and stops the turned scans. The
// repaired quad reads; had it not, the host would have turned the scans, so the
// batch must not be the family's verdict, and without its read the level is
// left for the host.
func TestRowRepairLeavesTheFamilyUnjudged(t *testing.T) {
	frame, want := consensusFrame(t)
	session := consensusSession(t, frame)
	capabilities := wire.ISO23634.Mask()
	variants, n := currentObservationVariants(capabilities)
	d, batch, release, err := session.ReplayLevelBatch(
		0, variants[:n], nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect,
	)
	if err != nil {
		t.Fatalf("replay: %v", err)
	}
	defer release()
	if batch.Weighed {
		t.Fatal("a batch whose rows' quad the consensus repaired weighed the family")
	}
	var work streamWork
	read := streamDeviceRead{unjudged: detect.FinderFamilyCurrent.Mask()}
	if !read.readCurrentBatch(d, batch, capabilities, &work) || read.data == nil ||
		!bytes.Equal(read.data.ReaderTransmission, want) {
		t.Fatalf("the repaired quad read %v, want %q", read.data, want)
	}
	batch.Attempts = nil
	read = streamDeviceRead{unjudged: detect.FinderFamilyCurrent.Mask()}
	read.readCurrentBatch(d, batch, capabilities, &work)
	if !read.unjudged.Has(detect.FinderFamilyCurrent) {
		t.Fatal("a repaired quad that did not read judged the level for the host")
	}
}

// TestUnweighedDeviceBatchPreservesPartial isolates the stream handoff from
// finder selection by giving a corrected batch the verdict of a row repair.
func TestUnweighedDeviceBatchPreservesPartial(t *testing.T) {
	code, payload, _, right := dockedRow(t, 4)
	size := image.Pt(700, 700)
	frame := framed(code, size, right)
	session := consensusSession(t, frame)
	capabilities := wire.ISO23634.Mask()
	variants, n := currentObservationVariants(capabilities)
	family := detect.FinderFamilyCurrent.Mask()
	d, batch, release, err := session.ReplayLevelBatch(0, variants[:n], nil, family, detect.IntensiveDetect)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	if len(batch.Attempts) != 1 || !batch.Attempts[0].Result.PayloadOK {
		t.Fatalf("want one corrected primary, got %d attempts", len(batch.Attempts))
	}
	batch.Weighed = false

	var f streamFrame
	read := streamDeviceRead{unjudged: family}
	if !read.readCurrentBatch(d, batch, capabilities, &f.work) || read.data != nil ||
		read.docked == nil || !read.f.located || read.unjudged != family || read.sampled {
		t.Fatalf("the repaired row did not retain a partial: %+v", read)
	}
	if _, ok := f.finishDocked(nil, size, read.docked, false); ok {
		t.Fatal("the covered secondary was read")
	}
	var positions []int
	var got []byte
	for _, part := range f.parts {
		data, ok := part.Bytes()
		if !ok {
			t.Fatalf("position %d holds no byte runs", part.Position)
		}
		positions = append(positions, part.Position)
		got = append(got, data...)
	}
	if want := payload[:len(payload)-dockedCapacity(t, 2)]; !slices.Equal(positions, []int{0, 3}) || !bytes.Equal(got, want) {
		t.Errorf("partial read has positions %v and %d bytes, want positions [0 3] and %d matching bytes", positions, len(got), len(want))
	}
	if f.work.secondaryReads != 2 {
		t.Errorf("%d secondary reads, want one per docked symbol", f.work.secondaryReads)
	}

	var deviceWork streamWork
	deviceOnly := streamDeviceRead{unjudged: family, deviceOnly: true}
	if !deviceOnly.readCurrentBatch(d, batch, capabilities, &deviceWork) || deviceOnly.data != nil ||
		deviceOnly.docked == nil || len(deviceOnly.docked.parts()) != 1 || deviceWork.secondaryReads != 0 {
		t.Fatalf("forced GPU did not keep just the device-corrected primary: %+v, %d host reads", deviceOnly, deviceWork.secondaryReads)
	}
}
