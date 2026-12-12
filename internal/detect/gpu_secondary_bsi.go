//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"
)

const (
	gpuSecondaryIndirectWords = 15
	// gpuSecondaryIndirectMetadataActive gates the metadata walk, which only
	// BSI secondaries carry.
	gpuSecondaryIndirectMetadataActive = 12 * 4
	gpuSecondaryControlRoot            = 1
	gpuSecondaryControlStage           = 44
	gpuSecondaryControlLast            = 110
	gpuSecondaryRetainedBytes          = gpuSecondaryIndirectWords*4 + gpuHistoricalCompactBytes
	gpuSecondaryBufferCount            = 2
)

//go:embed shaders/secondary_bsi_prepare.wgsl
var secondaryBSIPrepareWGSL string

//go:embed shaders/secondary_bsi_cross.wgsl
var secondaryBSICrossWGSL string

//go:embed shaders/secondary_bsi_metadata.wgsl
var secondaryBSIMetadataWGSL string

//go:embed shaders/secondary_bsi_far.wgsl
var secondaryBSIFarWGSL string

//go:embed shaders/secondary_bsi_finish.wgsl
var secondaryBSIFinishWGSL string

//go:embed shaders/secondary_bsi_payload.wgsl
var secondaryBSIPayloadWGSL string

//go:embed shaders/secondary_bsi_finalize.wgsl
var secondaryBSIFinalizeWGSL string

func gpuSecondaryBSIShaderSource(body string) string {
	return fmt.Sprintf(
		"const RESULT_SECONDARY_BASE: u32 = %du;\nconst RESULT_SECONDARY_SLOTS: u32 = %du;\nconst CONTROL_BASE: u32 = %du;\n",
		gpuPrimaryResultSecondaryBase,
		gpuSecondaryResultSlots,
		gpuSecondaryControlBase,
	) + body
}

func (set *gpuDecodeKernels) secondaryBSIPrepare() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary queue",
		gpuSecondaryBSIShaderSource(secondaryBSIPrepareWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
			{Binding: 2, Access: vulki.BufferReadWrite},
			{Binding: 3, Access: vulki.BufferReadWrite},
			{Binding: 4, Access: vulki.BufferReadWrite},
			{Binding: 5, Access: vulki.BufferReadWrite},
			{Binding: 6, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSICross() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary metadata sample",
		gpuSecondaryBSIShaderSource(secondaryBSICrossWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
			{Binding: 2, Access: vulki.BufferReadOnly},
			{Binding: 3, Access: vulki.BufferReadWrite},
			{Binding: 4, Access: vulki.BufferReadWrite},
			{Binding: 5, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSIMetadata() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary metadata",
		gpuSecondaryBSIShaderSource(secondaryBSIMetadataWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadOnly},
			{Binding: 1, Access: vulki.BufferReadOnly},
			{Binding: 2, Access: vulki.BufferReadOnly},
			{Binding: 3, Access: vulki.BufferReadWrite},
			{Binding: 4, Access: vulki.BufferReadOnly},
			{Binding: 5, Access: vulki.BufferReadWrite},
			{Binding: 6, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSIFar() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary far patterns",
		gpuSecondaryBSIShaderSource(secondaryBSIFarWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
			{Binding: 2, Access: vulki.BufferReadWrite},
			{Binding: 3, Access: vulki.BufferReadOnly},
			{Binding: 4, Access: vulki.BufferReadOnly},
			{Binding: 5, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSIFinish() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary full sample",
		gpuSecondaryBSIShaderSource(secondaryBSIFinishWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
			{Binding: 2, Access: vulki.BufferReadOnly},
			{Binding: 3, Access: vulki.BufferReadWrite},
			{Binding: 4, Access: vulki.BufferReadWrite},
			{Binding: 5, Access: vulki.BufferReadOnly},
			{Binding: 6, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSIPayload() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary payload control",
		gpuSecondaryBSIShaderSource(secondaryBSIPayloadWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
			{Binding: 2, Access: vulki.BufferReadOnly},
			{Binding: 3, Access: vulki.BufferReadWrite},
			{Binding: 4, Access: vulki.BufferReadWrite},
			{Binding: 5, Access: vulki.BufferReadWrite},
			{Binding: 6, Access: vulki.BufferReadWrite},
		},
	)
}

func (set *gpuDecodeKernels) secondaryBSIFinalize() (*vulki.Kernel, error) {
	return set.kernel(
		"BSI secondary commit",
		gpuSecondaryBSIShaderSource(secondaryBSIFinalizeWGSL),
		[]vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
			{Binding: 1, Access: vulki.BufferReadWrite},
		},
	)
}

func (resident *gpuResidentBinarizer) initializeSecondaryBSI() error {
	var err error
	resident.secondaryIndirect, err = resident.device.NewBuffer(gpuSecondaryIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU BSI secondary dispatches: %w", err)
	}
	resident.secondaryBSIPrepareKernel, err = resident.kernels.secondaryBSIPrepare()
	if err != nil {
		return err
	}
	resident.secondaryBSIPrepareBindings, err = resident.secondaryBSIPrepareKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.alignParams),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.secondaryIndirect),
		vulki.BindBuffer(5, resident.metadataRecord),
		vulki.BindBuffer(6, resident.primaryLevelSuccess),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary queue: %w", err)
	}
	resident.secondaryBSICrossKernel, err = resident.kernels.secondaryBSICross()
	if err != nil {
		return err
	}
	resident.secondaryBSICrossBindings, err = resident.secondaryBSICrossKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.alignCells),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.sampleResult),
		vulki.BindBuffer(5, resident.secondaryIndirect),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary cross sample: %w", err)
	}
	resident.secondaryBSIMetadataKernel, err = resident.kernels.secondaryBSIMetadata()
	if err != nil {
		return err
	}
	resident.secondaryBSIMetadataBindings, err = resident.secondaryBSIMetadataKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.sampleResult),
		vulki.BindBuffer(3, resident.ldpcBits),
		vulki.BindBuffer(4, resident.ldpcNet),
		vulki.BindBuffer(5, resident.metadataRecord),
		vulki.BindBuffer(6, resident.sampleParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary metadata: %w", err)
	}
	resident.secondaryBSIFarKernel, err = resident.kernels.secondaryBSIFar()
	if err != nil {
		return err
	}
	resident.secondaryBSIFarBindings, err = resident.secondaryBSIFarKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.alignParams),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.metadataRecord),
		vulki.BindBuffer(5, resident.secondaryIndirect),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary far patterns: %w", err)
	}
	resident.secondaryBSIFinishKernel, err = resident.kernels.secondaryBSIFinish()
	if err != nil {
		return err
	}
	resident.secondaryBSIFinishBindings, err = resident.secondaryBSIFinishKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.alignCells),
		vulki.BindBuffer(3, resident.sampleParams),
		vulki.BindBuffer(4, resident.sampleResult),
		vulki.BindBuffer(5, resident.metadataRecord),
		vulki.BindBuffer(6, resident.secondaryIndirect),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary full sample: %w", err)
	}
	resident.secondaryBSIPayloadKernel, err = resident.kernels.secondaryBSIPayload()
	if err != nil {
		return err
	}
	resident.secondaryBSIPayloadBindings, err = resident.secondaryBSIPayloadKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
		vulki.BindBuffer(2, resident.sampleResult),
		vulki.BindBuffer(3, resident.metadataRecord),
		vulki.BindBuffer(4, resident.payloadParams),
		vulki.BindBuffer(5, resident.ldpcParams),
		vulki.BindBuffer(6, resident.ldpcBits),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary payload control: %w", err)
	}
	resident.secondaryBSIFinalizeKernel, err = resident.kernels.secondaryBSIFinalize()
	if err != nil {
		return err
	}
	resident.secondaryBSIFinalizeBindings, err = resident.secondaryBSIFinalizeKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.primaryResultControl),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU BSI secondary commit: %w", err)
	}
	return resident.initializeHistoricalCompact()
}

// recordSecondaryQueue records the docked-secondary queue over the root slots
// firstSlot through lastSlot, every historical variant's at once: each
// iteration reads its variant from the root it serves, and the metadata walk
// only BSI secondaries carry is gated on the device rather than left out of
// the recording. One queue instead of one per variant keeps the command
// count, which the device pays even while the queue is gated off, to one pass
// over the result pool. The device works through every admitted root in the
// order the host tries them, one tree after another. The queue runs a fixed
// number of iterations: one per secondary the result pool can hold, plus one
// per possible root to close its tree. A tree closes complete or failed, or
// exhausted when earlier trees hold the pool; a root the budget never reaches
// stays open, which the host reads as complete only if it docks nothing. An
// exhausted tree, or an unreached one that docks a secondary, leaves the
// family unjudged on the host, which then falls back to the level's own locate
// rather than comparing an incomplete set of candidates. metadata says whether a BSI variant is queued at all;
// without one the gate could never open, so the walk is not recorded.
// A non-nil capture records, between the queue's stages, the diagnostic
// record of every secondary the queue starts.
func (resident *gpuResidentBinarizer) recordSecondaryQueue(
	recorder *vulki.Recorder,
	firstSlot, lastSlot int,
	roots int,
	metadata bool,
	capture *gpuPassCapture,
) error {
	if roots < 1 || firstSlot < 0 || lastSlot < firstSlot ||
		lastSlot >= gpuPrimaryResultBatchSlots {
		return fmt.Errorf("jabcode: GPU secondary roots %d..%d are out of range", firstSlot, lastSlot)
	}
	base := gpuSecondaryControlBase
	if err := recorder.Fill(
		resident.primaryResultControl, uint64((base+1)*4),
		(gpuSecondaryControlWords-1)*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear resident GPU BSI secondary root: %w", err)
	}
	if err := recorder.FillRegions(
		vulki.FillRegion{
			Buffer: resident.primaryResultControl,
			Offset: uint64((base + gpuSecondaryControlRoot) * 4), Size: 4, Value: uint32(firstSlot),
		},
		vulki.FillRegion{
			Buffer: resident.primaryResultControl,
			Offset: uint64((base + gpuSecondaryControlLast) * 4), Size: 4, Value: uint32(lastSlot),
		},
	); err != nil {
		return fmt.Errorf("jabcode: select resident GPU BSI secondary roots: %w", err)
	}
	// The queue samples the level's frame, whose size the sampler block holds
	// only after a geometry that located something; the last geometry before
	// the queue need not have.
	if err := recorder.Copy(
		resident.sampleParams, 0, resident.binarizer.params, 0, 2*4,
	); err != nil {
		return fmt.Errorf("jabcode: seed resident GPU BSI secondary frame: %w", err)
	}
	if err := recorder.Barrier(
		resident.primaryResultControl, resident.primaryResult, resident.sampleParams,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary root: %w", err)
	}
	if capture != nil {
		if err := capture.startSecondaries(recorder, resident); err != nil {
			return err
		}
	}
	capturePhase := func(phase uint32) error {
		if capture == nil {
			return nil
		}
		return capture.recordSecondaryPhase(recorder, phase)
	}

	alignPass := func(mode uint32, offset uint64, name string) error {
		if err := recorder.Fill(resident.alignParams, uint64(gpuAlignParamMode*4), 4, mode); err != nil {
			return fmt.Errorf("jabcode: select resident GPU BSI secondary %s: %w", name, err)
		}
		if err := recorder.Barrier(resident.alignParams); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary %s: %w", name, err)
		}
		if err := recorder.DispatchIndirect(
			resident.alignKernel, resident.alignBindings, resident.secondaryIndirect, offset,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary %s: %w", name, err)
		}
		if err := recorder.Barrier(resident.alignCells, resident.alignTiles); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary %s result: %w", name, err)
		}
		return nil
	}
	metadataStage := func(stage uint32, name string) error {
		if err := recorder.Fill(resident.ldpcBits, 0, 60*4, 0); err != nil {
			return fmt.Errorf("jabcode: clear resident GPU BSI secondary %s bits: %w", name, err)
		}
		if err := recorder.Fill(
			resident.primaryResultControl,
			uint64((base+gpuSecondaryControlStage)*4), 4, stage,
		); err != nil {
			return fmt.Errorf("jabcode: select resident GPU BSI secondary %s: %w", name, err)
		}
		if err := recorder.Barrier(resident.ldpcBits, resident.primaryResultControl); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary %s inputs: %w", name, err)
		}
		if err := recordGPUOneWorkgroupAt(
			recorder, resident.secondaryBSIMetadataKernel,
			resident.secondaryBSIMetadataBindings, resident.secondaryIndirect,
			gpuSecondaryIndirectMetadataActive,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary %s: %w", name, err)
		}
		if err := recorder.Barrier(
			resident.metadataRecord, resident.ldpcBits, resident.sampleParams,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary %s: %w", name, err)
		}
		return nil
	}
	// The cross kernel opens the metadata sampler and the metadata gate for
	// BSI secondaries only.
	metadataWalk := func() error {
		if err := recorder.DispatchIndirect(
			resident.sampleKernel, resident.sampleBindings,
			resident.secondaryIndirect, 9*4,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary metadata sampler: %w", err)
		}
		if err := recorder.Barrier(resident.sampleResult); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary metadata sample: %w", err)
		}
		if err := capturePhase(gpuDiagSecondaryPhaseMetadata); err != nil {
			return err
		}
		for _, part := range []struct {
			stage      uint32
			name       string
			correction uint32
		}{
			{0, "metadata Part I", gpuMetadataCorrectionPartI},
			{1, "metadata Part II", gpuMetadataCorrectionPartII},
			{2, "metadata Part III", gpuMetadataCorrectionPartIII},
		} {
			if err := metadataStage(part.stage, part.name); err != nil {
				return err
			}
			if err := resident.recordMetadataCorrectionAt(
				recorder, part.correction, resident.secondaryIndirect,
				gpuSecondaryIndirectMetadataActive,
			); err != nil {
				return err
			}
		}
		return metadataStage(3, "metadata fields")
	}

	for range gpuSecondaryResultSlots + roots {
		if err := recorder.Dispatch(
			resident.secondaryBSIPrepareKernel,
			resident.secondaryBSIPrepareBindings,
			vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary queue: %w", err)
		}
		if err := recorder.Barrier(
			resident.primaryResult, resident.primaryResultControl,
			resident.alignParams, resident.secondaryIndirect,
			resident.sampleParams, resident.metadataRecord, resident.primaryLevelSuccess,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary queue: %w", err)
		}
		if err := capturePhase(gpuDiagSecondaryPhaseStart); err != nil {
			return err
		}
		if err := alignPass(gpuAlignModePredict, 0, "near search"); err != nil {
			return err
		}
		if err := alignPass(gpuAlignModeReduce, 3*4, "near fold"); err != nil {
			return err
		}
		if err := recorder.DispatchIndirect(
			resident.secondaryBSICrossKernel, resident.secondaryBSICrossBindings,
			resident.secondaryIndirect, 6*4,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary cross sample: %w", err)
		}
		if err := recorder.Barrier(
			resident.primaryResult, resident.primaryResultControl,
			resident.sampleParams, resident.sampleResult, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary cross sample: %w", err)
		}
		if metadata {
			if err := metadataWalk(); err != nil {
				return err
			}
		}

		if err := recordGPUOneWorkgroup(
			recorder, resident.secondaryBSIFarKernel,
			resident.secondaryBSIFarBindings, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary far patterns: %w", err)
		}
		if err := recorder.Barrier(
			resident.primaryResult, resident.primaryResultControl,
			resident.alignParams, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary far patterns: %w", err)
		}
		if err := alignPass(gpuAlignModePredict, 0, "far search"); err != nil {
			return err
		}
		if err := alignPass(gpuAlignModeReduce, 3*4, "far fold"); err != nil {
			return err
		}
		if err := recorder.DispatchIndirect(
			resident.secondaryBSIFinishKernel, resident.secondaryBSIFinishBindings,
			resident.secondaryIndirect, 6*4,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary full sample: %w", err)
		}
		if err := recorder.Barrier(
			resident.primaryResult, resident.primaryResultControl,
			resident.sampleParams, resident.sampleResult, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary full sample: %w", err)
		}
		if err := recorder.DispatchIndirect(
			resident.sampleKernel, resident.sampleBindings,
			resident.secondaryIndirect, 9*4,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary sampler: %w", err)
		}
		if err := recorder.Barrier(resident.sampleResult); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary sample: %w", err)
		}
		if err := capturePhase(gpuDiagSecondaryPhaseSample); err != nil {
			return err
		}
		if err := recordGPUOneWorkgroup(
			recorder, resident.secondaryBSIPayloadKernel,
			resident.secondaryBSIPayloadBindings, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary payload control: %w", err)
		}
		if err := recorder.Barrier(
			resident.primaryResult, resident.primaryResultControl, resident.ldpcBits,
			resident.metadataRecord, resident.payloadParams, resident.ldpcParams,
		); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary payload control: %w", err)
		}
		if err := resident.recordPayloadCorrection(
			recorder, resident.secondaryIndirect, false, gpuUnsplit,
		); err != nil {
			return err
		}
		if err := recordGPUOneWorkgroup(
			recorder, resident.secondaryBSIFinalizeKernel,
			resident.secondaryBSIFinalizeBindings, resident.secondaryIndirect,
		); err != nil {
			return fmt.Errorf("jabcode: dispatch resident GPU BSI secondary commit: %w", err)
		}
		if err := recorder.Barrier(resident.primaryResult, resident.primaryResultControl); err != nil {
			return fmt.Errorf("jabcode: synchronize resident GPU BSI secondary commit: %w", err)
		}
		if err := capturePhase(gpuDiagSecondaryPhaseEnd); err != nil {
			return err
		}
	}
	return nil
}
