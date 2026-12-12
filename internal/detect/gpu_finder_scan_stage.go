//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"

	"github.com/srlehn/vulki"
)

// gpuFinderScanStage is the part of a direction both families share: the
// cursor that allocates the slot, the geometry and channel mask the sweep runs
// under, and the descriptor naming which lanes are in it.
//
// It exists so the family-local half can be dispatched once per lane between
// one pair of barriers. A control writing both could only run once per family,
// and the second run would reconfigure the first family's scan.
// Slot zero is the column pass, gated by each lane's row decision; every later
// slot is a retry direction, gated by its retained one. The gates are bound, so
// the stage carries a set per kind.
type gpuFinderScanStage struct {
	lanes *vulki.Buffer
	args  *vulki.Buffer
	row   *vulki.BindingSet
	retry *vulki.BindingSet
	// bound records both gates each slot was built over. Column and retry
	// controls are separate binding sets; observing only one of them would let a
	// cached column control keep reading stale family state.
	bound struct {
		row   [gpuFinderScanMaxLanes]*vulki.Buffer
		retry [gpuFinderScanMaxLanes]*vulki.Buffer
	}
}

func (stage *gpuFinderScanStage) bindingsFor(slot int) *vulki.BindingSet {
	if slot == 0 {
		return stage.row
	}
	return stage.retry
}

// gpuFinderScanLaneWords is the descriptor: the lane count, then each lane's
// seek channel, then each lane's record region.
const gpuFinderScanLaneWords = 1 + 2*gpuFinderScanMaxLanes

// gpuFinderScanMaxLanes is MAX_LANES in finder_scan_control.wgsl.
const gpuFinderScanMaxLanes = 2

func (stage *gpuFinderScanStage) close() {
	if stage == nil {
		return
	}
	for _, set := range []**vulki.BindingSet{&stage.row, &stage.retry} {
		if *set != nil {
			_ = (*set).Close()
			*set = nil
		}
	}
	if stage.lanes != nil {
		_ = stage.lanes.Close()
		stage.lanes = nil
	}
	if stage.args != nil {
		_ = stage.args.Close()
		stage.args = nil
	}
}

// ensureFinderScanStageLocked builds the shared stage over the workspace's
// fixed lane slots, rebuilding it when a slot's gate changes. The gates are read
// straight from the lanes, so a family that settles drops out of the mask on the
// next direction without the host being told.
func (resident *gpuResidentBinarizer) ensureFinderScanStageLocked(
	lanes []*gpuFinderLane,
) (*gpuFinderScanStage, error) {
	// Slots, not the caller's slice. A one-lane locate leaves the other slot
	// inactive in the descriptor; it does not take its place. An absent second
	// slot binds the first's gate, which the descriptor then never activates.
	slots := [gpuFinderScanMaxLanes]*gpuFinderLane{
		resident.finderLanes[0], resident.finderLanes[1],
	}
	if slots[1] == nil {
		slots[1] = slots[0]
	}
	if stage := resident.finderScanStage; stage != nil {
		if stage.bound.row[0] == slots[0].rowIndirect &&
			stage.bound.row[1] == slots[1].rowIndirect &&
			stage.bound.retry[0] == slots[0].decisionIndirect &&
			stage.bound.retry[1] == slots[1].decisionIndirect {
			return stage, nil
		}
		stage.close()
		resident.finderScanStage = nil
	}
	control, err := resident.kernels.finderScanControl()
	if err != nil {
		return nil, err
	}
	descriptor, err := resident.device.NewBuffer(gpuFinderScanLaneWords * 4)
	if err != nil {
		return nil, fmt.Errorf("jabcode: allocate resident GPU finder scan lanes: %w", err)
	}
	args, err := resident.device.NewBuffer(gpuFinderDirectionalArgsBytes)
	if err != nil {
		_ = descriptor.Close()
		return nil, fmt.Errorf("jabcode: allocate resident GPU finder scan arguments: %w", err)
	}
	stage := &gpuFinderScanStage{lanes: descriptor, args: args}
	stage.bound.row[0] = slots[0].rowIndirect
	stage.bound.row[1] = slots[1].rowIndirect
	stage.bound.retry[0] = slots[0].decisionIndirect
	stage.bound.retry[1] = slots[1].decisionIndirect
	bind := func(first, other *vulki.Buffer) (*vulki.BindingSet, error) {
		return control.NewBindings(
			vulki.BindBuffer(0, resident.binarizer.params),
			vulki.BindBuffer(1, first),
			vulki.BindBuffer(2, other),
			vulki.BindBuffer(3, resident.finderDirectionalCursor),
			vulki.BindBuffer(4, resident.binarizer.dirParams),
			vulki.BindBuffer(5, args),
			vulki.BindBuffer(6, descriptor),
			vulki.BindBuffer(7, resident.primaryLevelSuccess),
		)
	}
	if stage.row, err = bind(slots[0].rowIndirect, slots[1].rowIndirect); err != nil {
		stage.close()
		return nil, fmt.Errorf("jabcode: bind resident GPU finder column control: %w", err)
	}
	if stage.retry, err = bind(
		slots[0].decisionIndirect, slots[1].decisionIndirect,
	); err != nil {
		stage.close()
		return nil, fmt.Errorf("jabcode: bind resident GPU finder scan control: %w", err)
	}
	if resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(
			gpuFinderScanLaneWords*4 + gpuFinderDirectionalArgsBytes,
		)
	}
	resident.finderScanStage = stage
	return stage, nil
}

// recordLanes writes the descriptor: which slots this locate weighs, and each
// one's channel and record region. Everything is keyed on the lane's own slot,
// never on its position in the slice, so running one family cannot give it the
// other's gate.
func (stage *gpuFinderScanStage) recordLanes(
	recorder *vulki.Recorder, lanes []*gpuFinderLane,
) error {
	descriptor := make([]byte, gpuFinderScanLaneWords*4)
	var active uint32
	for _, lane := range lanes {
		if lane.slot < 0 || lane.slot >= gpuFinderScanMaxLanes {
			return fmt.Errorf(
				"jabcode: resident GPU finder lane has no scan slot: %d", lane.slot,
			)
		}
		active |= 1 << lane.slot
		binary.LittleEndian.PutUint32(
			descriptor[(1+lane.slot)*4:], uint32(lane.family.channel),
		)
		binary.LittleEndian.PutUint32(
			descriptor[(1+gpuFinderScanMaxLanes+lane.slot)*4:], uint32(lane.slot),
		)
	}
	binary.LittleEndian.PutUint32(descriptor, active)
	if err := recorder.Update(stage.lanes, 0, descriptor); err != nil {
		return fmt.Errorf("jabcode: update resident GPU finder scan lanes: %w", err)
	}
	return recorder.Barrier(stage.lanes)
}

// recordDirectionalSweepLanes records one direction stage-major: every active
// lane's dispatch for a stage, then one barrier, then the next stage. No
// barrier sits between two lanes' dispatches of the same stage, which is what
// leaves the driver free to overlap them.
func (resident *gpuResidentBinarizer) recordDirectionalSweepLanes(
	recorder *vulki.Recorder,
	stage *gpuFinderScanStage,
	lanes []*gpuFinderLane,
	slot int,
	pass uint32,
	capture *gpuPassCapture,
) error {
	if slot < 0 || slot >= gpuFinderDirectionalBatchMax {
		return fmt.Errorf("jabcode: invalid resident GPU directional sweep slot %d", slot)
	}
	binarizer := resident.binarizer
	control, err := resident.kernels.finderScanControl()
	if err != nil {
		return err
	}
	if err := recorder.Dispatch(
		control, stage.bindingsFor(slot), vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU finder scan control: %w", err)
	}
	if err := recorder.Barrier(
		resident.finderDirectionalCursor, binarizer.dirParams, stage.args,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU finder scan control: %w", err)
	}
	if err := recorder.Fill(
		binarizer.dirCounters, 0, gpuFinderDirectionalCounterBytes, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU directional counters: %w", err)
	}
	cleared := []*vulki.Buffer{binarizer.packedMasks, binarizer.dirCounters}
	for _, lane := range lanes {
		if err := recorder.Fill(
			lane.chainSummary, 0, gpuFinderDirectionalSummaryBytes, 0,
		); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU directional summary: %w", err)
		}
		cleared = append(cleared, lane.chainSummary)
	}
	if err := recorder.Barrier(cleared...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU directional scan: %w", err)
	}

	scan, err := resident.kernels.finderWindows(finderScanInterleaved)
	if err != nil {
		return err
	}
	if err := recorder.DispatchIndirect(
		scan, binarizer.dirBindings, stage.args, 0,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU directional scan: %w", err)
	}
	if err := recorder.Barrier(binarizer.dirRecords, binarizer.dirCounters); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU directional scan results: %w", err)
	}

	chainControl, err := resident.kernels.finderChainControl()
	if err != nil {
		return err
	}
	configured := make([]*vulki.Buffer, 0, 2*len(lanes))
	for _, lane := range lanes {
		if err := recorder.Dispatch(
			chainControl, lane.bindings.chainControlFor(slot),
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU chain control: %w", err)
		}
		configured = append(configured, lane.chainParams, lane.chainArgs)
	}
	if err := recorder.Barrier(configured...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU chain control: %w", err)
	}

	written := []*vulki.Buffer{binarizer.seedHistogram}
	for _, lane := range lanes {
		kernel, err := resident.kernels.finderChainDirectionalFor(lane.family.channel)
		if err != nil {
			return err
		}
		bindings := lane.bindings.chain
		if capture != nil && slot != 0 && lane.slot == int(FinderFamilyCurrent) {
			if err := capture.prepareFinderRejections(recorder, binarizer, lane, int(pass), scanDirections[slot]); err != nil {
				return err
			}
			kernel, bindings = capture.rejectKernel, capture.rejectBinding
			written = append(written, capture.rejects)
		}
		if err := recorder.DispatchIndirect(kernel, bindings, lane.chainArgs, 0); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU directional chain: %w", err)
		}
		if capture != nil && kernel == capture.rejectKernel {
			if err := recorder.Barrier(capture.rejects); err != nil {
				return err
			}
			if err := recorder.Fill(capture.rejects, uint64(gpuDiagRejectSelect*4), 4, 1); err != nil {
				return err
			}
			if err := recorder.Barrier(capture.rejects); err != nil {
				return err
			}
			if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: (maxRejectionSamples + 63) / 64, Y: 1, Z: 1}); err != nil {
				return fmt.Errorf("jabcode: select GPU finder rejection samples: %w", err)
			}
		}
		written = append(written, lane.chainOutcomes, lane.chainSummary)
	}
	if err := recorder.Barrier(written...); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU directional outcomes: %w", err)
	}

	preserved := make([]*vulki.Buffer, 0, 2*len(lanes))
	for _, lane := range lanes {
		if err := recorder.Copy(
			lane.batchSummary, uint64(slot*gpuFinderDirectionalSummaryBytes),
			lane.chainSummary, 0, gpuFinderDirectionalSummaryBytes,
		); err != nil {
			return fmt.Errorf("jabcode: preserve resident GPU directional summary: %w", err)
		}
		if err := recorder.Copy(
			lane.batchOutcomes, uint64(slot*gpuFinderDirectionalOutcomeBytes),
			lane.chainOutcomes, 0, gpuFinderDirectionalOutcomeBytes,
		); err != nil {
			return fmt.Errorf("jabcode: preserve resident GPU directional outcomes: %w", err)
		}
		preserved = append(preserved, lane.batchSummary, lane.batchOutcomes)
	}
	return recorder.Barrier(preserved...)
}
