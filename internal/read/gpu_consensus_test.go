//go:build !js

package read

import (
	"bytes"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestDeviceConsensusRepairsAnInconsistentQuad has a large stray FP2 outvote
// the real one beside an upright symbol, so the selected quad is inconsistent
// on every pass and direction, and only the geometric consensus over the
// candidates puts the real FP2 back. The host's sampler runs it, so the CPU
// route reads the frame; the device batch must read it too, for the two routes
// to reach the same outcome.
func TestDeviceConsensusRepairsAnInconsistentQuad(t *testing.T) {
	const payload = "the device puts the real corner back"
	r := rowQuadSymbol(t, payload)
	frame := strayFrame(r, core.PointF{X: 164, Y: 164}, 0,
		strayCorner{finder: 2, at: core.PointF{X: 480, Y: 560}, module: 16},
	)
	want := isoPayload([]byte(payload))
	defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
	detect.SetGPURoutesDisabled(true)
	if data, err := Decode(frame); err != nil || !bytes.Equal(data, want) {
		t.Fatalf("CPU route: Decode = %q, %v; want %q", data, err, want)
	}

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
	variants := []wire.Variant{wire.ISO23634}
	if err := session.PrepareCurrentPyramidBatch(variants, nil, detect.IntensiveDetect, nil); err != nil {
		t.Fatalf("prepare GPU batch: %v", err)
	}
	_, batch, release, err := session.DecodeLevelCurrentBatch(
		0, variants, nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect, nil,
	)
	if err != nil {
		t.Fatalf("GPU batch: %v", err)
	}
	defer release()
	for _, attempt := range batch.Attempts {
		if attempt.Result.PayloadOK {
			return
		}
	}
	t.Fatalf("the device batch corrected none of its %d attempts", len(batch.Attempts))
}
