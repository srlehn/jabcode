//go:build jabcode_bsi && !js

package detect

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUSecondaryQueueEvaluatesEveryAdmittedRoot holds the shared secondary
// queue to the host's view of its candidates. One recorded queue serves every
// geometry root of every historical variant, so a root whose tree fails must
// not stop the roots after it, and every admitted root must reach the host
// closed: the host compares complete candidates, and a root the queue skipped
// could not take part in that comparison.
// newSecondaryQueueContext leases a route context whose resident graph,
// secondary queue included, has been built by one batch over a blank frame.
// Its results are the test's to overwrite.
func newSecondaryQueueContext(t *testing.T) (*vulki.Device, *gpuRouteContext) {
	t.Helper()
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
	t.Cleanup(session.leave)
	retained := workspace.ladder.levels[0]
	ctx, err := workspace.contexts.acquire(retained.width, retained.height, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { workspace.contexts.release(ctx) })

	families := FinderFamilyCurrent.Mask() | FinderFamilyBSI.Mask()
	if _, err := ctx.bufferPrimaryBatchDetector(
		retained.buffer, retained.width, retained.height,
		IntensiveDetect, nil, families, nil, false, nil,
	); err != nil {
		t.Fatal(err)
	}
	if _, err := ctx.resident.foldLocateBatchResident(
		[]wire.Variant{wire.ISO23634}, []wire.Variant{wire.BSI}, families,
		nil, ctx.preparer, nil, 0, nil, nil, gpuBatchPart{},
	); err != nil {
		t.Fatal(err)
	}
	return device, ctx
}

func TestGPUSecondaryQueueEvaluatesEveryAdmittedRoot(t *testing.T) {
	device, ctx := newSecondaryQueueContext(t)

	// Root slots are keyed by their offset from the first historical slot:
	// geometry*gpuSecondaryRootStride plus the variant, BSI first.
	slots := (gpuFinderDecisionMaxAlts + 1) * gpuSecondaryRootStride
	root := func(offset int) int { return gpuPrimaryResultFamilySlots + offset }
	variants := []wire.Variant{wire.BSI, wire.PreV2C}
	// run admits the given roots with their docked masks, starts the queue
	// with poolHeld result slots already taken by earlier roots, and checks
	// the state every root slot closes in.
	run := func(name string, poolHeld uint32, docked map[int]uint32, want map[int]uint32) {
		batch := make([]byte, ctx.resident.primaryResult.Size())
		put := func(slot, word int, value uint32) {
			binary.LittleEndian.PutUint32(batch[(slot*gpuPrimaryResultWords+word)*4:], value)
		}
		for offset, mask := range docked {
			variant := variants[offset%gpuSecondaryRootStride]
			put(root(offset), 0, gpuPrimaryResultMagic)
			put(root(offset), 1, gpuPrimaryResultVersion)
			put(root(offset), gpuPrimaryResultProfile, gpuMetadataProfile(variant))
			put(root(offset), gpuPrimaryResultDockedPosition, mask)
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
		if err := ctx.resident.recordSecondaryQueue(
			recorder, root(0), root(slots-1), (gpuFinderDecisionMaxAlts+1)*len(variants), true, nil,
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
		for offset := range slots {
			at := (root(offset)*gpuPrimaryResultWords + gpuPrimaryResultSecondaryState) * 4
			if got := binary.LittleEndian.Uint32(batch[at:]); got != want[offset] {
				t.Errorf("%s: root slot %d secondary state = %d, want %d",
					name, offset, got, want[offset])
			}
		}
	}

	// The first root docks a secondary but carries no finder geometry, so its
	// tree fails on its first edge. Geometry 1 is not admitted at all. The next
	// two dock nothing, so each completes on its own.
	run("a failed tree before two complete ones", 0,
		map[int]uint32{0: 0x1, 4: 0, 6: 0},
		map[int]uint32{
			0: gpuSecondaryStateFailed,
			4: gpuSecondaryStateComplete,
			6: gpuSecondaryStateComplete,
		})
	// With the pool already held, a docking tree cannot take a slot. That is
	// not a verdict on the tree, so it closes as exhausted rather than failed,
	// and the childless root after it still completes.
	run("a tree the held pool cuts off", gpuSecondaryResultSlots,
		map[int]uint32{0: 0x1, 2: 0},
		map[int]uint32{
			0: gpuSecondaryStateExhausted,
			2: gpuSecondaryStateComplete,
		})
	// One queue serves both historical variants: a pre-v2 C root between two
	// BSI roots is reached in slot order like any other, after a BSI tree
	// failed, and closes on its own variant's terms.
	run("both variants in one queue", 0,
		map[int]uint32{0: 0x1, 1: 0, 2: 0},
		map[int]uint32{
			0: gpuSecondaryStateFailed,
			1: gpuSecondaryStateComplete,
			2: gpuSecondaryStateComplete,
		})
}

// TestGPUSecondaryCrossGatesMetadataByVariant holds the one queue to each
// variant's pipeline. The metadata walk is recorded for every iteration and
// only the cross kernel's gates keep it from a pre-v2 C secondary, which
// carries no metadata and whose record prepare has already written: the walk
// would overwrite it. Given two found near patterns, the cross kernel must open
// the ordinary stages for both variants and the metadata sampler and walk for
// BSI alone.
func TestGPUSecondaryCrossGatesMetadataByVariant(t *testing.T) {
	_, ctx := newSecondaryQueueContext(t)
	resident := ctx.resident
	words := func(values ...uint32) []byte {
		out := make([]byte, 4*len(values))
		for index, value := range values {
			binary.LittleEndian.PutUint32(out[index*4:], value)
		}
		return out
	}
	f := math.Float32bits
	slot := gpuPrimaryResultFamilySlots
	const (
		indirectActive   = 3
		indirectMetadata = 9
		indirectWalk     = gpuSecondaryIndirectMetadataActive / 4
	)
	for _, tc := range []struct {
		variant      wire.Variant
		metadataOpen bool
	}{
		{wire.BSI, true},
		{wire.PreV2C, false},
	} {
		t.Run(tc.variant.String(), func(t *testing.T) {
			// The root is its own host: four finder centres, a side, a profile.
			host := make([]uint32, gpuPrimaryResultWords)
			host[gpuPrimaryResultProfile] = gpuMetadataProfile(tc.variant)
			host[gpuPrimaryResultSideX] = 21
			host[gpuPrimaryResultSideY] = 21
			for pattern, centre := range [][2]float32{{100, 100}, {200, 100}, {200, 200}, {100, 200}} {
				at := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
				host[at+2] = f(centre[0])
				host[at+3] = f(centre[1])
			}
			if err := resident.primaryResult.UploadAt(
				uint64(slot*gpuPrimaryResultWords*4), words(host...),
			); err != nil {
				t.Fatal(err)
			}
			control := make([]uint32, gpuSecondaryControlWords)
			control[gpuSecondaryControlRoot] = uint32(slot)
			control[9], control[10] = 1, 2 // near patterns
			control[14] = 3                // docked position
			control[15] = 1                // active
			if err := resident.primaryResultControl.UploadAt(
				uint64(gpuSecondaryControlBase*4), words(control...),
			); err != nil {
				t.Fatal(err)
			}
			// Two found near alignment patterns: found, centre, module, direction.
			if err := resident.alignCells.UploadAt(0, words(
				1, f(300), f(100), f(4), 0, 0,
				1, f(300), f(200), f(4), 0, 0,
			)); err != nil {
				t.Fatal(err)
			}
			stale := make([]uint32, gpuSecondaryIndirectWords)
			for index := range stale {
				stale[index] = 0xdeadbeef
			}
			if err := resident.secondaryIndirect.Upload(words(stale...)); err != nil {
				t.Fatal(err)
			}

			recorder, err := resident.device.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			if err := recorder.Dispatch(
				resident.secondaryBSICrossKernel, resident.secondaryBSICrossBindings,
				vulki.Workgroups{X: 1, Y: 1, Z: 1},
			); err != nil {
				_ = recorder.Close()
				t.Fatal(err)
			}
			if err := submitAndWait(recorder); err != nil {
				t.Fatal(err)
			}
			indirect := make([]byte, gpuSecondaryIndirectWords*4)
			if err := resident.secondaryIndirect.Download(indirect); err != nil {
				t.Fatal(err)
			}
			check := func(what string, at int, open bool, groups uint32) {
				// An open gate is checked in all three dimensions, since each
				// was seeded stale; a closed one needs only X, which empties it.
				var got [3]uint32
				for axis := range got {
					got[axis] = binary.LittleEndian.Uint32(indirect[(at+axis)*4:])
				}
				if open && got != [3]uint32{groups, 1, 1} {
					t.Errorf("%s = %v, want [%d 1 1]", what, got, groups)
				}
				if !open && got[0] != 0 {
					t.Errorf("%s = %v, want X 0", what, got)
				}
			}
			check("ordinary stage gate", indirectActive, true, 1)
			check("metadata sampler", indirectMetadata, tc.metadataOpen, 2)
			check("metadata walk gate", indirectWalk, tc.metadataOpen, 1)
		})
	}
}
