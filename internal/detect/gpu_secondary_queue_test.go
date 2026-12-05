//go:build jabcode_bsi && !js

package detect

import (
	"encoding/binary"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUSecondaryQueueEvaluatesEveryAdmittedRoot holds the shared secondary
// queue to the host's view of its candidates. One recorded queue serves every
// geometry root of a variant, so a root whose tree fails must not stop the
// roots after it, and every admitted root must reach the host closed: the host
// compares complete candidates, and a root the queue skipped could not take
// part in that comparison.
func TestGPUSecondaryQueueEvaluatesEveryAdmittedRoot(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	frame := &core.Bitmap{Width: 256, Height: 256, Channels: 4, Pix: make([]byte, 256*256*4)}
	session, err := NewGPUDecodeSessionWithDevice(device, frame, 1)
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
	workspace, err := session.enter()
	if err != nil {
		t.Fatal(err)
	}
	defer session.leave()
	retained := workspace.ladder.levels[0]
	ctx, err := workspace.contexts.acquire(retained.width, retained.height, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer workspace.contexts.release(ctx)

	// A batch over the blank frame builds the resident graph the queue records
	// into; its own result is overwritten below.
	families := FinderFamilyCurrent.Mask() | FinderFamilyBSI.Mask()
	if _, err := ctx.bufferPrimaryBatchDetector(
		retained.buffer, retained.width, retained.height,
		IntensiveDetect, nil, families, nil, false, nil,
	); err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.resident.foldLocateBatchResident(
		[]wire.Variant{wire.ISO23634}, []wire.Variant{wire.BSI}, families,
		nil, ctx.preparer, nil, 0, nil,
	); err != nil {
		t.Fatal(err)
	}

	root := func(geometry int) int {
		return gpuPrimaryResultFamilySlots + geometry*gpuSecondaryRootStride
	}
	// run admits the given roots with their docked masks, starts the queue
	// with poolHeld result slots already taken by earlier roots, and checks
	// the state every geometry closes in.
	run := func(name string, poolHeld uint32, docked map[int]uint32, want map[int]uint32) {
		batch := make([]byte, ctx.resident.primaryResult.Size())
		put := func(slot, word int, value uint32) {
			binary.LittleEndian.PutUint32(batch[(slot*gpuPrimaryResultWords+word)*4:], value)
		}
		for geometry, mask := range docked {
			put(root(geometry), 0, gpuPrimaryResultMagic)
			put(root(geometry), 1, gpuPrimaryResultVersion)
			put(root(geometry), gpuPrimaryResultProfile, gpuMetadataProfile(wire.BSI))
			put(root(geometry), gpuPrimaryResultDockedPosition, mask)
		}
		if err := ctx.resident.primaryResult.Upload(batch); err != nil {
			t.Fatal(err)
		}
		if err := ctx.resident.primaryResultControl.UploadAt(
			uint64(gpuSecondaryControlBase*4), binary.LittleEndian.AppendUint32(nil, poolHeld),
		); err != nil {
			t.Fatal(err)
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.resident.recordSecondaryBSIRoot(
			recorder, root(0), gpuFinderDecisionMaxAlts+1, wire.BSI,
		); err != nil {
			_ = recorder.Close()
			t.Fatal(err)
		}
		if err := submitAndWait(recorder); err != nil {
			t.Fatal(err)
		}
		if err := ctx.resident.primaryResult.Download(batch); err != nil {
			t.Fatal(err)
		}
		for geometry := 0; geometry <= gpuFinderDecisionMaxAlts; geometry++ {
			at := (root(geometry)*gpuPrimaryResultWords + gpuPrimaryResultSecondaryState) * 4
			if got := binary.LittleEndian.Uint32(batch[at:]); got != want[geometry] {
				t.Errorf("%s: geometry %d secondary state = %d, want %d",
					name, geometry, got, want[geometry])
			}
		}
	}

	// The first root docks a secondary but carries no finder geometry, so its
	// tree fails on its first edge. Geometry 1 is not admitted at all. The next
	// two dock nothing, so each completes on its own.
	run("a failed tree before two complete ones", 0,
		map[int]uint32{0: 0x1, 2: 0, 3: 0},
		map[int]uint32{
			0: gpuSecondaryStateFailed,
			2: gpuSecondaryStateComplete,
			3: gpuSecondaryStateComplete,
		})
	// With the pool already held, a docking tree cannot take a slot. That is
	// not a verdict on the tree, so it closes as exhausted rather than failed,
	// and the childless root after it still completes.
	run("a tree the held pool cuts off", gpuSecondaryResultSlots,
		map[int]uint32{0: 0x1, 1: 0},
		map[int]uint32{
			0: gpuSecondaryStateExhausted,
			1: gpuSecondaryStateComplete,
		})
}
