//go:build !js

package detect

import (
	"errors"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUBatchesReportTheirStages runs every route that submits a batch, with
// the most variants each can carry: the batch that weighs both families holds
// the most stages, and one more than a recording has room for would fail the
// read it is meant to measure.
func TestGPUBatchesReportTheirStages(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	t.Cleanup(phaseprobe.DisableStages)
	current := []wire.Variant{wire.ISO23634, wire.CurrentC}
	families := FinderFamilyCurrent.Mask()
	var historical []wire.Variant
	if bsiFamilyFinderEnabled {
		historical = []wire.Variant{wire.BSI, wire.PreV2C}
		families |= FinderFamilyBSI.Mask()
	}
	// run takes a session of its own: a recording keeps the timestamps it was
	// made with, or without.
	run := func(stages bool) map[string][]phaseprobe.Batch {
		t.Helper()
		phaseprobe.DisableStages()
		if stages {
			phaseprobe.EnableStages()
		}
		frame := &core.Bitmap{Width: 256, Height: 256, Channels: 4, Pix: make([]byte, 256*256*4)}
		session, err := NewGPUDecodeSessionWithDevice(device, frame, 1)
		if err != nil {
			t.Fatalf("new GPU session: %v", err)
		}
		defer func() {
			if err := session.Close(); err != nil {
				t.Errorf("close GPU session: %v", err)
			}
		}()
		if err := session.WaitReplayKernels(); err != nil {
			t.Fatalf("compile GPU kernels: %v", err)
		}
		_, _, release, err := session.DecodeLevelCurrentBatch(
			0, current, historical, families, IntensiveDetect, nil,
		)
		if err != nil {
			t.Fatalf("run level batch: %v", err)
		}
		release()
		if _, _, _, err := session.ReplayLevelBatch(
			0, current, nil, FinderFamilyCurrent.Mask(), IntensiveDetect,
		); err != nil {
			t.Fatalf("replay current batch: %v", err)
		}
		if len(historical) != 0 {
			if _, _, _, err := session.ReplayLevelBatch(
				0, nil, historical, FinderFamilyBSI.Mask(), IntensiveDetect,
			); err != nil {
				t.Fatalf("replay historical batch: %v", err)
			}
		}
		if err := session.PrepareCurrentPyramidBatch(current, nil, IntensiveDetect, nil); err != nil {
			t.Fatalf("run pyramid batch: %v", err)
		}
		byLabel := make(map[string][]phaseprobe.Batch)
		for _, batch := range phaseprobe.TakeBatches() {
			byLabel[batch.Label] = append(byLabel[batch.Label], batch)
		}
		return byLabel
	}

	if got := run(false); len(got) != 0 {
		t.Fatalf("an ordinary read reported stages: %+v", got)
	}
	got := run(true)
	// The blank frame locates nothing, so the current replay's heads are
	// followed by the retry passes.
	want := map[string]string{
		"replay level=0 part=heads families=1":         "binarize",
		"replay level=0 part=geometry-head families=1": "binarize",
		"pyramid level=0 families=1":                   "binarize",
	}
	if len(historical) == 0 {
		want["level families=1"] = "reset"
	} else {
		want["level families=3"] = "reset"
		want["replay level=0 part=whole families=2"] = "binarize"
	}
	for label, first := range want {
		if len(got[label]) != 1 {
			t.Errorf("%s reported %d batches, want 1", label, len(got[label]))
			continue
		}
		batch := got[label][0]
		if errors.Is(batch.Err, vulki.ErrTimestampsUnsupported) {
			t.Skip("adapter reports no usable compute timestamps")
		}
		if batch.Err != nil || len(batch.Stages) == 0 {
			t.Errorf("%s = %+v", label, batch)
			continue
		}
		if last := batch.Stages[len(batch.Stages)-1].Label; batch.Stages[0].Label != first || last != "publish" {
			t.Errorf("%s runs from %s to %s, want %s to publish", label, batch.Stages[0].Label, last, first)
		}
		seen := make(map[string]bool)
		for _, stage := range batch.Stages {
			if seen[stage.Label] {
				t.Errorf("%s reports stage %s twice", label, stage.Label)
			}
			seen[stage.Label] = true
		}
	}
	if len(got) != len(want) {
		t.Errorf("reported batches %v, want %v", got, want)
	}
}
