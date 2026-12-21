//go:build !js

package detect

import (
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/srlehn/vulki"
)

// The quad consensus's stages and records, matching finder_consensus.wgsl.
const (
	gpuFinderConsensusPartition = 0
	gpuFinderConsensusScore     = 1
	gpuFinderConsensusPick      = 2
	gpuFinderConsensusApply     = 3
	gpuFinderConsensusSnapshot  = 4

	gpuFinderConsensusMetaWords     = 10
	gpuFinderConsensusBestWords     = 2
	gpuFinderConsensusParamWords    = 2
	gpuFinderConsensusSnapshotWords = 2 + gpuFinderFamilyPoolSlots*gpuFinderFoldPatternWords
)

// gpuFinderConsensus is the resident state of SelectFinderQuadByGeometry over
// the current family's pool: its kernel, stage word, scratch, the copy of the
// pool it scores and bindings, made on first use and kept with the workspace.
// The copy has its own stage word and bindings, so recording it after every
// fold needs no write before the dispatch.
type gpuFinderConsensus struct {
	kernel           *vulki.Kernel
	params           *vulki.Buffer
	scratch          *vulki.Buffer
	best             *vulki.Buffer
	indirect         *vulki.Buffer
	snapshot         *vulki.Buffer
	snapshotParams   *vulki.Buffer
	bindings         *vulki.BindingSet
	snapshotBindings *vulki.BindingSet
}

func (consensus *gpuFinderConsensus) close() error {
	var errs []error
	for _, bindings := range []*vulki.BindingSet{consensus.bindings, consensus.snapshotBindings} {
		if bindings != nil {
			errs = append(errs, bindings.Close())
		}
	}
	for _, buffer := range []*vulki.Buffer{
		consensus.params, consensus.scratch, consensus.best, consensus.indirect,
		consensus.snapshot, consensus.snapshotParams,
	} {
		if buffer != nil {
			errs = append(errs, buffer.Close())
		}
	}
	*consensus = gpuFinderConsensus{}
	return errors.Join(errs...)
}

// ensureFinderConsensusLocked makes the consensus over the lead lane's
// decision and family pool, whose buffers the workspace owns.
func (resident *gpuResidentBinarizer) ensureFinderConsensusLocked() error {
	consensus := &resident.consensus
	if consensus.bindings != nil {
		return nil
	}
	if resident.finderDecision == nil || resident.finderDecisionIndirect == nil ||
		resident.familyPool == nil || resident.familyPoolRecord == nil {
		return fmt.Errorf("jabcode: resident GPU quad consensus has no decision or pool")
	}
	kernel, err := resident.kernels.finderConsensus()
	if err != nil {
		return err
	}
	consensus.kernel = kernel
	sizes := []struct {
		buffer **vulki.Buffer
		words  int
	}{
		{&consensus.params, gpuFinderConsensusParamWords},
		{&consensus.scratch, gpuFinderConsensusMetaWords + gpuFinderFamilyPoolSlots},
		{&consensus.best, gpuFinderConsensusBestWords},
		{&consensus.indirect, gpuFinderDecisionIndirectWords},
		{&consensus.snapshot, gpuFinderConsensusSnapshotWords},
		{&consensus.snapshotParams, gpuFinderConsensusParamWords},
	}
	var retained uint64
	for _, size := range sizes {
		if *size.buffer, err = resident.device.NewBuffer(uint64(size.words) * 4); err != nil {
			_ = consensus.close()
			return fmt.Errorf("jabcode: allocate resident GPU quad consensus: %w", err)
		}
		retained += uint64(size.words) * 4
	}
	// The copy's header starts empty, and its stage word never changes.
	if err := consensus.snapshot.Upload(make([]byte, 8)); err != nil {
		_ = consensus.close()
		return fmt.Errorf("jabcode: clear resident GPU quad consensus copy: %w", err)
	}
	stage := make([]byte, gpuFinderConsensusParamWords*4)
	binary.LittleEndian.PutUint32(stage, gpuFinderConsensusSnapshot)
	if err := consensus.snapshotParams.Upload(stage); err != nil {
		_ = consensus.close()
		return fmt.Errorf("jabcode: select resident GPU quad consensus copy stage: %w", err)
	}
	bind := func(params *vulki.Buffer) (*vulki.BindingSet, error) {
		return kernel.NewBindings(
			vulki.BindBuffer(0, params),
			vulki.BindBuffer(1, resident.finderDecision),
			vulki.BindBuffer(2, resident.familyPool),
			vulki.BindBuffer(3, resident.familyPoolRecord),
			vulki.BindBuffer(4, consensus.scratch),
			vulki.BindBuffer(5, consensus.best),
			vulki.BindBuffer(6, consensus.indirect),
			vulki.BindBuffer(7, resident.finderDecisionIndirect),
			vulki.BindBuffer(8, consensus.snapshot),
		)
	}
	if consensus.bindings, err = bind(consensus.params); err == nil {
		consensus.snapshotBindings, err = bind(consensus.snapshotParams)
	}
	if err != nil {
		_ = consensus.close()
		return fmt.Errorf("jabcode: bind resident GPU quad consensus: %w", err)
	}
	if resident.binarizer != nil && resident.binarizer.onRetainedAllocation != nil {
		resident.binarizer.onRetainedAllocation(retained)
	}
	return nil
}

// recordFinderConsensusSnapshot records the copy of the lead lane's family
// pool the consensus scores, after a fold's decision. It copies only the first
// time the decision holds a quad the consensus may replace, so every other
// fold pays one workgroup that reads the decision and stops.
func (resident *gpuResidentBinarizer) recordFinderConsensusSnapshot(recorder *vulki.Recorder) error {
	if err := resident.ensureFinderConsensusLocked(); err != nil {
		return err
	}
	consensus := &resident.consensus
	if err := recorder.Dispatch(
		consensus.kernel, consensus.snapshotBindings, vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch resident GPU quad consensus copy: %w", err)
	}
	if err := recorder.Barrier(consensus.snapshot); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU quad consensus copy: %w", err)
	}
	return nil
}

// recordFinderConsensus records SelectFinderQuadByGeometry over the lead
// lane's family pool, which replaces the decision's quad where that quad is
// inconsistent and a consistent one exists, as the host's sampler does before
// it sizes and samples a selection. The scoring is sized on the device, so a
// decision that needs no consensus costs two single-thread dispatches. In row
// mode, after a stream's row walk, a winner also stops the directional folds
// and marks the decision, since the family is then not weighed.
func (resident *gpuResidentBinarizer) recordFinderConsensus(recorder *vulki.Recorder, row bool) error {
	if err := resident.ensureFinderConsensusLocked(); err != nil {
		return err
	}
	consensus := &resident.consensus
	mode := uint32(0)
	if row {
		mode = 1
	}
	if err := recorder.Fill(consensus.params, 4, 4, mode); err != nil {
		return fmt.Errorf("jabcode: select resident GPU quad consensus mode: %w", err)
	}
	stage := func(value uint32) error {
		if err := recorder.Fill(consensus.params, 0, 4, value); err != nil {
			return fmt.Errorf("jabcode: select resident GPU quad consensus stage: %w", err)
		}
		return recorder.Barrier(consensus.params)
	}
	written := []*vulki.Buffer{
		consensus.scratch, consensus.best, consensus.indirect, consensus.snapshot,
		resident.finderDecision, resident.finderDecisionIndirect,
	}
	for _, step := range []uint32{
		gpuFinderConsensusPartition, gpuFinderConsensusScore,
		gpuFinderConsensusPick, gpuFinderConsensusApply,
	} {
		if err := stage(step); err != nil {
			return err
		}
		var err error
		switch step {
		case gpuFinderConsensusScore, gpuFinderConsensusPick:
			err = recorder.DispatchIndirect(consensus.kernel, consensus.bindings, consensus.indirect, 0)
		default:
			err = recorder.Dispatch(consensus.kernel, consensus.bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1})
		}
		if err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU quad consensus: %w", err)
		}
		if err := recorder.Barrier(written...); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU quad consensus: %w", err)
		}
	}
	return nil
}
