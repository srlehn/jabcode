//go:build jabcode_legacy && !js

package read

import (
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestResidentBatchReadsPreV2CReferenceAlone holds the historical-only batch
// to the unmodified pre-v2.0 C reference fixtures, with no CPU route behind
// it. The multi-symbol fixture's primary announces its docked secondaries in
// its payload stream, so the batch's own result has to carry that docking
// through to the secondaries, or the tree reads as a lone primary.
func TestResidentBatchReadsPreV2CReferenceAlone(t *testing.T) {
	for _, tc := range []struct {
		fixture string
		want    string
	}{
		{"legacy_c_reference_pre_v2_8c.png", "Legacy C-reference JAB Code primary fixture 0123456789"},
		{"legacy_c_reference_pre_v2_multi.png", "Legacy C-reference JAB Code multi-symbol fixture 0123456789"},
	} {
		t.Run(tc.fixture, func(t *testing.T) {
			device, err := vulki.Open()
			if err != nil {
				t.Skipf("Vulkan unavailable: %v", err)
			}
			session, err := detect.NewGPUDecodeSessionWithDevice(
				device, core.BitmapFromImage(loadLegacyCReferenceFixture(t, tc.fixture)), 1,
			)
			if err != nil {
				_ = device.Close()
				t.Fatalf("new GPU pre-v2.0 session: %v", err)
			}
			t.Cleanup(func() {
				if err := session.Close(); err != nil {
					t.Errorf("close GPU pre-v2.0 session: %v", err)
				}
				if err := device.Close(); err != nil {
					t.Errorf("close GPU pre-v2.0 device: %v", err)
				}
			})
			if err := session.WaitReplayKernels(); err != nil {
				t.Fatalf("compile GPU pre-v2.0 kernels: %v", err)
			}
			d, batch, release, err := session.DecodeLevelCurrentBatch(
				0, nil, []wire.Variant{wire.PreV2C},
				finderFamiliesForCapabilities(wire.PreV2C.Mask()),
				detect.IntensiveDetect, nil,
			)
			if err != nil {
				t.Fatalf("run the pre-v2.0 batch: %v", err)
			}
			defer release()
			if !batch.Second.Have || !batch.Second.Weighed {
				t.Fatalf("pre-v2.0 family have %v weighed %v (declined %#x, missing %d)",
					batch.Second.Have, batch.Second.Weighed,
					batch.Second.Declined, batch.Second.Missing)
			}
			if !d.AdoptSecondFamilyBatch(batch.Second) {
				t.Fatal("the detector refused a quad the batch published")
			}
			message, stage, _, _ := decodeGPUPrimaryBatch(
				d, batch.Second.Attempts, batch.Second.Weighed, nil, wire.PreV2C.Mask(), detect.FinderFamilyBSI,
			)
			if stage != readDecoded || string(messageTransmission(message)) != tc.want {
				t.Fatalf("pre-v2.0 batch = %q stage=%d, want %q",
					messageTransmission(message), stage, tc.want)
			}
		})
	}
}
