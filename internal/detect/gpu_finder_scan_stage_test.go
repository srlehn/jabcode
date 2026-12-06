//go:build !js

package detect

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/vulki"
)

// TestFinderScanStageKeepsLaneSlotsStable is the seam the compaction bug sat in.
//
// The scan control binds slot zero's gate and slot one's gate. If a locate that
// weighs one family handed that family descriptor slot zero, a BSI-only sweep
// would be gated by the current family's decision: a settled current family
// would suppress a BSI scan that was still wanted. Slots are the lane's own, so
// the descriptor a one-lane locate writes activates that lane's slot and leaves
// the other's clear.
func TestFinderScanStageKeepsLaneSlotsStable(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("close scan stage device: %v", err)
		}
	})
	descriptor, err := device.NewBuffer(gpuFinderScanLaneWords * 4)
	if err != nil {
		t.Fatalf("allocate scan lane descriptor: %v", err)
	}
	t.Cleanup(func() { _ = descriptor.Close() })
	stage := &gpuFinderScanStage{lanes: descriptor}

	current := &gpuFinderLane{slot: 0, family: gpuFinderCurrentResidentFamily}
	second := &gpuFinderLane{slot: 1, family: gpuFinderResidentFamily{
		channel: bsiFamilySeekChannel,
	}}
	cases := []struct {
		name       string
		lanes      []*gpuFinderLane
		wantActive uint32
		// region per slot, read where the shader reads it
		wantRegions map[int]uint32
	}{
		{
			name:        "the current family alone keeps slot zero",
			lanes:       []*gpuFinderLane{current},
			wantActive:  1 << 0,
			wantRegions: map[int]uint32{0: 0},
		},
		{
			name:        "the second family alone keeps slot one",
			lanes:       []*gpuFinderLane{second},
			wantActive:  1 << 1,
			wantRegions: map[int]uint32{1: 1},
		},
		{
			name:        "both families take their own slots",
			lanes:       []*gpuFinderLane{current, second},
			wantActive:  1<<0 | 1<<1,
			wantRegions: map[int]uint32{0: 0, 1: 1},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			recorder, err := device.NewRecorder()
			if err != nil {
				t.Fatalf("create recorder: %v", err)
			}
			defer recorder.Close()
			if err := stage.recordLanes(recorder, tc.lanes); err != nil {
				t.Fatalf("record scan lanes: %v", err)
			}
			raw := make([]byte, gpuFinderScanLaneWords*4)
			if err := recorder.Download(descriptor, 0, raw); err != nil {
				t.Fatalf("read back the descriptor: %v", err)
			}
			if err := submitAndWait(recorder); err != nil {
				t.Fatalf("submit: %v", err)
			}
			if got := binary.LittleEndian.Uint32(raw); got != tc.wantActive {
				t.Errorf("active slots = %#b, want %#b", got, tc.wantActive)
			}
			for slot, region := range tc.wantRegions {
				at := (1 + gpuFinderScanMaxLanes + slot) * 4
				if got := binary.LittleEndian.Uint32(raw[at:]); got != region {
					t.Errorf("slot %d region = %d, want %d", slot, got, region)
				}
			}
			for _, lane := range tc.lanes {
				at := (1 + lane.slot) * 4
				want := uint32(lane.family.channel)
				if got := binary.LittleEndian.Uint32(raw[at:]); got != want {
					t.Errorf("slot %d channel = %d, want %d", lane.slot, got, want)
				}
			}
		})
	}
}

// TestFinderScanControlUsesEachLanesOwnGate executes both binding sets with
// distinct lane state. Descriptor tests alone cannot show that the shader reads
// the matching gate or that it writes the expected channel and region map.
func TestFinderScanControlUsesEachLanesOwnGate(t *testing.T) {
	if !bsiFamilyFinderEnabled {
		t.Skip("the second physical finder family is not compiled")
	}
	const width, height = 192, 160
	resident, device, lanes, stage := newFinderScanStageHarness(t, width, height)
	params, _, _ := gpuResidentBinarizerParams(width, height, nil, false, 1)
	if err := resident.binarizer.params.Upload(params[:]); err != nil {
		t.Fatalf("upload binarizer parameters: %v", err)
	}

	for _, gateKind := range []struct {
		name string
		slot int
	}{
		{"row", 0},
		{"retry", 1},
	} {
		for _, tc := range []struct {
			name                string
			current, second     uint32
			wantMask            uint32
			wantDispatchNonzero bool
		}{
			{"current closed and BSI open", 0, 1, 1 << bsiFamilySeekChannel, true},
			{"current open and BSI closed", 1, 0, 1 << currentFamilySeekChannel, true},
			{"both closed", 0, 0, 0, false},
		} {
			t.Run(gateKind.name+"/"+tc.name, func(t *testing.T) {
				setLaneGate := func(lane *gpuFinderLane, value uint32) {
					gate := lane.decisionIndirect
					if gateKind.slot == 0 {
						gate = lane.rowIndirect
					}
					raw := make([]byte, gpuFinderDecisionIndirectWords*4)
					binary.LittleEndian.PutUint32(raw, value)
					if err := gate.Upload(raw); err != nil {
						t.Fatalf("upload lane gate: %v", err)
					}
				}
				setLaneGate(lanes[0], tc.current)
				setLaneGate(lanes[1], tc.second)

				recorder, err := device.NewRecorder()
				if err != nil {
					t.Fatalf("create scan-control recorder: %v", err)
				}
				defer recorder.Close()
				if err := stage.recordLanes(recorder, lanes); err != nil {
					t.Fatalf("record lanes: %v", err)
				}
				if err := recorder.Fill(resident.finderDirectionalCursor, 0, 4, 0); err != nil {
					t.Fatalf("reset direction cursor: %v", err)
				}
				if err := recorder.Barrier(resident.finderDirectionalCursor); err != nil {
					t.Fatalf("synchronize direction cursor: %v", err)
				}
				control, err := resident.kernels.finderScanControl()
				if err != nil {
					t.Fatalf("compile scan control: %v", err)
				}
				if err := recorder.Dispatch(
					control, stage.bindingsFor(gateKind.slot),
					vulki.Workgroups{X: 1, Y: 1, Z: 1},
				); err != nil {
					t.Fatalf("dispatch scan control: %v", err)
				}
				if err := recorder.Barrier(resident.binarizer.dirParams, stage.args); err != nil {
					t.Fatalf("synchronize scan control: %v", err)
				}
				paramBytes := make([]byte, finderScanParamsBytes)
				argBytes := make([]byte, gpuFinderDirectionalArgsBytes)
				if err := recorder.Download(resident.binarizer.dirParams, 0, paramBytes); err != nil {
					t.Fatalf("download scan parameters: %v", err)
				}
				if err := recorder.Download(stage.args, 0, argBytes); err != nil {
					t.Fatalf("download scan arguments: %v", err)
				}
				if err := submitAndWait(recorder); err != nil {
					t.Fatalf("run scan control: %v", err)
				}
				word := func(raw []byte, index int) uint32 {
					return binary.LittleEndian.Uint32(raw[index*4:])
				}
				if got := word(paramBytes, 2); got != tc.wantMask {
					t.Errorf("channel mask = %#x, want %#x", got, tc.wantMask)
				}
				if got := word(argBytes, 0) != 0; got != tc.wantDispatchNonzero {
					t.Errorf("nonzero scan width = %v, want %v", got, tc.wantDispatchNonzero)
				}
				if got, want := word(paramBytes, 14), uint32(gpuFinderDirectionalCapacity(width, height)); got != want {
					t.Errorf("region stride = %d, want %d", got, want)
				}
				if got := word(paramBytes, 15+currentFamilySeekChannel); got != 0 {
					t.Errorf("current channel region = %d, want 0", got)
				}
				if got := word(paramBytes, 15+bsiFamilySeekChannel); got != 1 {
					t.Errorf("BSI channel region = %d, want 1", got)
				}
				// The cursor, not the binding kind, owns direction order. Each test
				// resets it, so both row-gate and retry-gate cases execute slot zero.
				wantDegrees := float32(90)
				if got := word(paramBytes, 18); got != math.Float32bits(wantDegrees) {
					t.Errorf("direction word = %#x, want %#x", got, math.Float32bits(wantDegrees))
				}
			})
		}
	}
}

// TestFinderDirectionalRegionsOverflowIndependently holds the combined scan's
// capacity boundary. One full region must not zero or truncate the other
// family's chain dispatch.
func TestFinderDirectionalRegionsOverflowIndependently(t *testing.T) {
	if !bsiFamilyFinderEnabled {
		t.Skip("the second physical finder family is not compiled")
	}
	const width, height = 192, 160
	resident, device, lanes, stage := newFinderScanStageHarness(t, width, height)
	params, _, _ := gpuResidentBinarizerParams(width, height, nil, false, 1)
	if err := resident.binarizer.params.Upload(params[:]); err != nil {
		t.Fatalf("upload binarizer parameters: %v", err)
	}
	for _, lane := range lanes {
		gate := make([]byte, gpuFinderDecisionIndirectWords*4)
		binary.LittleEndian.PutUint32(gate, 1)
		if err := lane.decisionIndirect.Upload(gate); err != nil {
			t.Fatalf("open lane gate: %v", err)
		}
	}

	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("create overflow recorder: %v", err)
	}
	defer recorder.Close()
	if err := stage.recordLanes(recorder, lanes); err != nil {
		t.Fatalf("record lanes: %v", err)
	}
	for _, lane := range lanes {
		if err := resident.recordFinderFamilySelectOne(recorder, lane); err != nil {
			t.Fatalf("record family select: %v", err)
		}
	}
	if err := recorder.Fill(resident.finderDirectionalCursor, 0, 4, 0); err != nil {
		t.Fatalf("reset direction cursor: %v", err)
	}
	if err := recorder.Barrier(
		resident.finderDirectionalCursor, lanes[0].familySelect, lanes[1].familySelect,
	); err != nil {
		t.Fatalf("synchronize scan setup: %v", err)
	}
	control, err := resident.kernels.finderScanControl()
	if err != nil {
		t.Fatalf("compile scan control: %v", err)
	}
	if err := recorder.Dispatch(
		control, stage.retry, vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		t.Fatalf("dispatch scan control: %v", err)
	}
	if err := recorder.Barrier(resident.binarizer.dirParams); err != nil {
		t.Fatalf("synchronize scan parameters: %v", err)
	}
	overflowed := uint32(gpuFinderDirectionalCapacity(width, height) + 1)
	counters := make([]byte, gpuFinderDirectionalCounterBytes)
	binary.LittleEndian.PutUint32(counters, overflowed)
	binary.LittleEndian.PutUint32(
		counters[gpuFinderScanCounterWords*4:], 7,
	)
	if err := recorder.Update(resident.binarizer.dirCounters, 0, counters); err != nil {
		t.Fatalf("set regional counters: %v", err)
	}
	if err := recorder.Barrier(resident.binarizer.dirCounters); err != nil {
		t.Fatalf("synchronize regional counters: %v", err)
	}
	chainControl, err := resident.kernels.finderChainControl()
	if err != nil {
		t.Fatalf("compile chain control: %v", err)
	}
	for _, lane := range lanes {
		if err := recorder.Dispatch(
			chainControl, lane.bindings.chainControlRetry,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			t.Fatalf("dispatch lane chain control: %v", err)
		}
	}
	if err := recorder.Barrier(
		lanes[0].chainArgs, lanes[0].chainSummary,
		lanes[1].chainArgs, lanes[1].chainSummary,
	); err != nil {
		t.Fatalf("synchronize chain controls: %v", err)
	}
	args := [2][]byte{
		make([]byte, gpuFinderDirectionalArgsBytes),
		make([]byte, gpuFinderDirectionalArgsBytes),
	}
	summaries := [2][]byte{
		make([]byte, gpuFinderDirectionalSummaryBytes),
		make([]byte, gpuFinderDirectionalSummaryBytes),
	}
	for index, lane := range lanes {
		if err := recorder.Download(lane.chainArgs, 0, args[index]); err != nil {
			t.Fatalf("download lane %d chain arguments: %v", index, err)
		}
		if err := recorder.Download(lane.chainSummary, 0, summaries[index]); err != nil {
			t.Fatalf("download lane %d summary: %v", index, err)
		}
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("run independent overflow controls: %v", err)
	}
	word := func(raw []byte, index int) uint32 {
		return binary.LittleEndian.Uint32(raw[index*4:])
	}
	if got := word(summaries[0], gpuFinderDirectionalSummaryRequired); got != overflowed {
		t.Errorf("overflowed lane required = %d, want %d", got, overflowed)
	}
	if got := word(args[0], 0); got != 0 {
		t.Errorf("overflowed lane dispatch width = %d, want 0", got)
	}
	if got := word(summaries[1], gpuFinderDirectionalSummaryRequired); got != 7 {
		t.Errorf("complete lane required = %d, want 7", got)
	}
	if got := word(args[1], 3); got != 7 {
		t.Errorf("complete lane invocation count = %d, want 7", got)
	}
}

func newFinderScanStageHarness(
	t *testing.T, width, height int,
) (*gpuResidentBinarizer, *vulki.Device, []*gpuFinderLane, *gpuFinderScanStage) {
	t.Helper()
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close scan stage device: %v", err)
		}
	})
	resident.mu.Lock()
	t.Cleanup(resident.mu.Unlock)
	if err := resident.primaryLevelSuccess.Upload(make([]byte, 4)); err != nil {
		t.Fatalf("clear level success: %v", err)
	}
	if err := resident.ensureFinderFoldControlLocked(); err != nil {
		t.Fatalf("finder fold control unavailable: %v", err)
	}
	if err := resident.ensureFinderDecisionLocked(); err != nil {
		t.Fatalf("finder decision unavailable: %v", err)
	}
	if err := resident.ensureFinderDirectionalControlLocked(); err != nil {
		t.Fatalf("directional control unavailable: %v", err)
	}
	lanes, err := resident.ensureFinderLanesLocked(true)
	if err != nil {
		t.Fatalf("build finder lanes: %v", err)
	}
	stage, err := resident.ensureFinderScanStageLocked(lanes)
	if err != nil {
		t.Fatalf("build finder scan stage: %v", err)
	}
	return resident, device, lanes, stage
}

// TestFinderScanStageRebuildsWhenASlotsGateChanges holds the stage cache to the
// lanes it was built for.
//
// A current-only locate binds slot one's gate to slot zero's, because there is
// no second lane to bind. Reusing that stage once the second family arrives
// would read BSI demand from the current family's gate, which is the same
// suppression the slot fix exists to prevent.
func TestFinderScanStageRebuildsWhenASlotsGateChanges(t *testing.T) {
	const width, height = 192, 160
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close scan stage device: %v", err)
		}
	})
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if err := resident.ensureFinderDirectionalControlLocked(); err != nil {
		t.Skipf("directional control unavailable: %v", err)
	}

	lanes, err := resident.ensureFinderLanesLocked(false)
	if err != nil {
		t.Fatalf("take the current-only lanes: %v", err)
	}
	first, err := resident.ensureFinderScanStageLocked(lanes)
	if err != nil {
		t.Fatalf("build the current-only scan stage: %v", err)
	}
	if first.bound.row[0] != first.bound.row[1] ||
		first.bound.retry[0] != first.bound.retry[1] {
		t.Fatal("a current-only stage bound two different gates")
	}

	// Change the row gate alone, then the retry gate alone. Both are part of the
	// cached stage's identity because it owns a binding set for each kind.
	rowGate, err := device.NewBuffer(gpuFinderDecisionIndirectWords * 4)
	if err != nil {
		t.Fatalf("allocate a second row gate: %v", err)
	}
	t.Cleanup(func() { _ = rowGate.Close() })
	resident.finderLanes[1] = &gpuFinderLane{
		slot:             1,
		family:           gpuFinderResidentFamily{channel: bsiFamilySeekChannel},
		decisionIndirect: first.bound.retry[1],
		rowIndirect:      rowGate,
	}
	rowChanged, err := resident.ensureFinderScanStageLocked(lanes)
	if err != nil {
		t.Fatalf("rebuild the scan stage for a row gate: %v", err)
	}
	if rowChanged == first {
		t.Fatal("the stage was reused after a slot's row gate changed")
	}
	if rowChanged.bound.row[1] != rowGate {
		t.Error("slot one is still bound to the current family's row gate")
	}
	if rowChanged.bound.retry[1] != first.bound.retry[1] {
		t.Error("changing the row gate also changed the retry gate")
	}

	retryGate, err := device.NewBuffer(gpuFinderDecisionIndirectWords * 4)
	if err != nil {
		t.Fatalf("allocate a second retry gate: %v", err)
	}
	t.Cleanup(func() { _ = retryGate.Close() })
	resident.finderLanes[1].decisionIndirect = retryGate
	retryChanged, err := resident.ensureFinderScanStageLocked(lanes)
	if err != nil {
		t.Fatalf("rebuild the scan stage for a retry gate: %v", err)
	}
	if retryChanged == rowChanged {
		t.Fatal("the stage was reused after a slot's retry gate changed")
	}
	if retryChanged.bound.retry[1] != retryGate {
		t.Error("slot one is still bound to the current family's retry gate")
	}
	if retryChanged.bound.row[1] != rowGate {
		t.Error("changing the retry gate also changed the row gate")
	}
}
