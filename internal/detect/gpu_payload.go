//go:build !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

//go:embed shaders/payload_map.wgsl
var payloadMapWGSL string

//go:embed shaders/payload_permute.wgsl
var payloadPermuteWGSL string

//go:embed shaders/payload_bits.wgsl
var payloadBitsWGSL string

//go:embed shaders/payload_reliability.wgsl
var payloadReliabilityWGSL string

//go:embed shaders/admission_fixed.wgsl
var admissionFixedWGSL string

// Parameter word indices of the payload block. Every shader that reads or
// fills the block takes them from the shader prelude.
const (
	gpuPayloadParamSideX = iota
	gpuPayloadParamSideY
	gpuPayloadParamMeta
	gpuPayloadParamColors
	gpuPayloadParamBits
	gpuPayloadParamMask
	gpuPayloadParamAPNumX
	gpuPayloadParamAPNumY
	gpuPayloadParamGrossBits
	gpuPayloadParamGenerator
	gpuPayloadParamCopies
	gpuPayloadParamSymbolType
	gpuPayloadParamAPPosX
	gpuPayloadParamAPPosY     = gpuPayloadParamAPPosX + len(tables.APPos[0])
	gpuPayloadParamThresholds = gpuPayloadParamAPPosY + len(tables.APPos[0])
	// The eight-colour mode's black and white intensity sums, two per copy.
	gpuPayloadParamExtremes = gpuPayloadParamThresholds + 3*spec.ColorPaletteNumber
	// The normalized palette, four words per entry, read by the modes the
	// classifier ranks by direction.
	gpuPayloadParamPalette = gpuPayloadParamExtremes + 2*spec.ColorPaletteNumber
	// The palette bytes, read only by the modes above eight colours, which
	// classify by absolute distance against them rather than by direction
	// against the normalized entries.
	gpuPayloadParamPaletteBytes = gpuPayloadParamPalette +
		4*gpuPayloadDirectionMaxColors*spec.ColorPaletteNumber
	gpuPayloadParamAdmission = gpuPayloadParamPaletteBytes + spec.MaxPaletteBytes
	// The data-map fold writes these from the exact number of unreserved
	// modules it just numbered. Keeping the result beside the classifier inputs
	// lets later resident stages select their correction shape without asking
	// the host to count the map or interpret metadata first.
	gpuPayloadParamDataModules         = gpuPayloadParamAdmission + 1
	gpuPayloadParamNetBits             = gpuPayloadParamAdmission + 2
	gpuPayloadParamWC                  = gpuPayloadParamAdmission + 3
	gpuPayloadParamWR                  = gpuPayloadParamAdmission + 4
	gpuPayloadParamPaletteSeparation   = gpuPayloadParamAdmission + 5
	gpuPayloadParamPaletteDisagreement = gpuPayloadParamAdmission + 6
	gpuPayloadParamFixedAgreements     = gpuPayloadParamAdmission + 7
	gpuPayloadParamFixedChecks         = gpuPayloadParamAdmission + 8
	gpuPayloadParamEvidenceFlags       = gpuPayloadParamAdmission + 9
	gpuPayloadParamLayout              = gpuPayloadParamAdmission + 10
	gpuPayloadParamWords               = gpuPayloadParamAdmission + 11
)

// gpuPayloadDirectionMaxColors is the largest colour mode the payload
// classifier ranks by normalized direction; the modes above it rank absolute
// distance against the palette bytes.
const gpuPayloadDirectionMaxColors = 8

// gpuPayloadMaxColors bounds the colour modes the device chain classifies, which
// is every mode a JAB symbol can declare. Above eight colours the classifier
// ranks absolute palette distance instead of normalized direction, and the
// palette it ranks against arrives already reconstructed.
const gpuPayloadMaxColors = spec.MaxColors

// gpuPayloadGeneratorLCG selects the C-family 64-bit generator for the
// deinterleaving permutation; zero is the ISO one.
const gpuPayloadGeneratorLCG = 1

// Historical layouts share alignment geometry but reserve different palette
// modules, so the payload map must distinguish BSI from pre-v2 C.
const (
	gpuPayloadLayoutBSI   = 1
	gpuPayloadLayoutPreV2 = 2
)

// gpuPayloadMapWords is one entry per module of the largest legal symbol.
const gpuPayloadMapWords = gpuSampleMaxSide * gpuSampleMaxSide

// gpuPayloadMaxBits bounds the codeword the chain can build.
const gpuPayloadMaxBits = spec.MaxCodewordBits

// gpuPayloadPermutationCacheWords stores validity, length and generator for
// the resident permutation. The device owns this key because metadata selects
// both fields before the host sees them.
const gpuPayloadPermutationCacheWords = 3

// gpuPayloadRetainedBytes is what the payload chain holds on the device: the
// data map, the deinterleaving permutation, and the parameter block.
const gpuPayloadRetainedBytes = uint64(gpuPayloadMapWords+gpuPayloadMaxBits+
	gpuPayloadParamWords+gpuPayloadPermutationCacheWords) * 4

// gpuMetadataRetainedBytes is what the metadata walk holds on the device: its
// parameter block, retained format tables, interpreted record and fixed-code
// parity rows. The rows are separate from payload rows so a repeated payload
// shape can remain cached across the next frame's metadata correction.
const gpuMetadataRetainedBytes = uint64(gpuMetadataParamWords+gpuMetadataRecordWords+
	gpuMetadataLDPCRowSets*gpuMetadataLDPCRowWords)*4 + gpuMetadataStaticBytes

// initializePayload allocates the payload chain's buffers and compiles its
// kernels with the rest of the resident stage set, so the compiles land in
// warm-up rather than on the decode call.
func (resident *gpuResidentBinarizer) initializePayload() error {
	var err error
	resident.payloadParams, err = resident.device.NewBuffer(uint64(gpuPayloadParamWords) * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU payload parameters: %w", err)
	}
	resident.payloadMap, err = resident.device.NewBuffer(gpuPayloadMapWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU payload data map: %w", err)
	}
	resident.payloadPermutation, err = resident.device.NewBuffer(gpuPayloadMaxBits * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU deinterleaving permutation: %w", err)
	}
	resident.payloadPermutationCache, err = resident.device.NewBuffer(gpuPayloadPermutationCacheWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU permutation cache: %w", err)
	}
	resident.permutationCacheDirty = true
	if resident.payloadMapKernel, err = resident.kernels.payloadMap(); err != nil {
		return err
	}
	if resident.payloadPermuteKernel, err = resident.kernels.payloadPermute(); err != nil {
		return err
	}
	if resident.payloadBitsKernel, err = resident.kernels.payloadBits(); err != nil {
		return err
	}
	if resident.payloadReliabilityKernel, err = resident.kernels.payloadReliability(); err != nil {
		return err
	}
	if resident.admissionFixedKernel, err = resident.kernels.admissionFixed(); err != nil {
		return err
	}
	resident.payloadMapBindings, err = resident.payloadMapKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.payloadMap),
		vulki.BindBuffer(2, resident.ldpcParams),
		vulki.BindBuffer(3, resident.ldpcSoftIndirect),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU payload data map: %w", err)
	}
	resident.payloadPermuteBindings, err = resident.payloadPermuteKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.payloadPermutation),
		vulki.BindBuffer(2, resident.payloadPermutationCache),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU deinterleaving permutation: %w", err)
	}
	resident.payloadBitsBindings, err = resident.payloadBitsKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.sampleResult),
		vulki.BindBuffer(2, resident.payloadMap),
		vulki.BindBuffer(3, resident.payloadPermutation),
		vulki.BindBuffer(4, resident.ldpcBits),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU payload classification: %w", err)
	}
	resident.payloadReliabilityBindings, err = resident.payloadReliabilityKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.sampleResult),
		vulki.BindBuffer(2, resident.payloadMap),
		vulki.BindBuffer(3, resident.payloadPermutation),
		vulki.BindBuffer(4, resident.ldpcReliability),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU payload reliability: %w", err)
	}
	resident.admissionFixedBindings, err = resident.admissionFixedKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.sampleResult),
		vulki.BindBuffer(2, resident.ldpcParams),
		vulki.BindBuffer(3, resident.ldpcNet),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU fixed-pattern admission: %w", err)
	}
	resident.ldpcSoftPrepareBindings, err = resident.ldpcSoftPrepareKernel.NewBindings(
		vulki.BindBuffer(0, resident.payloadParams),
		vulki.BindBuffer(1, resident.ldpcParams),
		vulki.BindBuffer(2, resident.ldpcNet),
		vulki.BindBuffer(3, resident.ldpcSoftIndirect),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU soft LDPC preparation: %w", err)
	}
	return resident.initializeLDPCMatrix()
}

// recordPayloadCorrection appends the resident payload chain to a recorder
// whose metadata walk has already published every control field. A fixed
// result batch resets dirty cache keys only on its first slot so later slots
// can reuse device-built matrices and permutations by their resident keys.
// stage splits the chain into timed stages, or is gpuUnsplit.
func (resident *gpuResidentBinarizer) recordPayloadCorrection(
	recorder *vulki.Recorder,
	active *vulki.Buffer,
	resetCaches bool,
	stage gpuStageStart,
) error {
	if err := stage("map"); err != nil {
		return err
	}
	if resetCaches && resident.ldpcMatrixCacheDirty {
		if err := recorder.Fill(resident.ldpcMatrixCache, 0, gpuLDPCMatrixCacheWords*4, 0); err != nil {
			return fmt.Errorf("jabcode: clear GPU LDPC matrix cache: %w", err)
		}
	}
	if resetCaches && resident.permutationCacheDirty {
		if err := recorder.Fill(
			resident.payloadPermutationCache, 0, gpuPayloadPermutationCacheWords*4, 0,
		); err != nil {
			return fmt.Errorf("jabcode: clear GPU permutation cache: %w", err)
		}
	}
	if err := recorder.Barrier(
		resident.payloadParams, resident.ldpcParams,
		resident.ldpcMatrixCache, resident.payloadPermutationCache,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU payload inputs: %w", err)
	}
	if err := resident.clearLDPCEvidence(recorder); err != nil {
		return err
	}
	// An inactive geometry skips payload control entirely. Clear its dependent
	// indirect records first so they cannot replay dimensions from the prior
	// valid slot in the same fixed batch.
	if err := recorder.Fill(
		resident.ldpcSoftIndirect, 0, gpuLDPCSoftIndirectWords*4, 0,
	); err != nil {
		return fmt.Errorf("jabcode: clear GPU payload dispatch control: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcSoftIndirect); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU payload dispatch reset: %w", err)
	}
	if err := recordGPUOneWorkgroup(
		recorder, resident.payloadMapKernel, resident.payloadMapBindings, active,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU payload data map: %w", err)
	}
	if err := recorder.Barrier(
		resident.payloadMap, resident.payloadParams,
		resident.ldpcParams, resident.ldpcSoftIndirect,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU payload data map: %w", err)
	}
	if err := recordGPUOneWorkgroup(
		recorder, resident.admissionFixedKernel, resident.admissionFixedBindings, active,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU fixed-pattern admission: %w", err)
	}
	if err := recorder.Barrier(resident.payloadParams, resident.ldpcParams, resident.ldpcNet); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU fixed-pattern admission: %w", err)
	}
	if err := stage("matrix"); err != nil {
		return err
	}
	if err := recordGPULDPCMatrix(
		recorder, resident,
		resident.ldpcMatrixKernel, resident.ldpcMatrixBindings,
		active, "LDPC matrix builder",
	); err != nil {
		return err
	}
	if err := stage("tail_matrix"); err != nil {
		return err
	}
	if err := recordGPULDPCMatrix(
		recorder, resident,
		resident.ldpcTailMatrixKernel, resident.ldpcTailMatrixBindings,
		active, "trailing LDPC matrix builder",
	); err != nil {
		return err
	}
	if err := stage("permutation"); err != nil {
		return err
	}
	// The builder owns its resident key and becomes a device no-op when length
	// and generator still match. Recording it unconditionally avoids using
	// metadata the host has not downloaded to choose the command stream.
	if err := recordGPUOneWorkgroup(
		recorder, resident.payloadPermuteKernel, resident.payloadPermuteBindings, active,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU deinterleaving permutation: %w", err)
	}
	if err := recorder.Barrier(resident.payloadPermutation, resident.payloadPermutationCache); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU payload permutation: %w", err)
	}

	if err := stage("hard"); err != nil {
		return err
	}
	if err := recorder.DispatchIndirect(
		resident.payloadBitsKernel, resident.payloadBitsBindings,
		resident.ldpcSoftIndirect, gpuPayloadClassificationIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU payload classification: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcBits); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU payload codeword: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.ldpcKernel, resident.ldpcBindings, resident.ldpcSoftIndirect, 0,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU payload correction: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcNet); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU hard payload correction: %w", err)
	}
	if err := stage("soft"); err != nil {
		return err
	}
	if err := recordGPUOneWorkgroup(
		recorder, resident.ldpcSoftPrepareKernel, resident.ldpcSoftPrepareBindings, active,
	); err != nil {
		return fmt.Errorf("jabcode: prepare GPU soft payload dispatches: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcSoftIndirect); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU soft payload dispatches: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.ldpcSoftGraphKernel, resident.ldpcSoftGraphBindings,
		resident.ldpcSoftIndirect, gpuLDPCSoftGraphIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: build GPU soft payload graph: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.payloadReliabilityKernel, resident.payloadReliabilityBindings,
		resident.ldpcSoftIndirect, gpuLDPCSoftReliabilityIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU payload reliability: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcSoftGraph, resident.ldpcReliability); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU soft payload inputs: %w", err)
	}
	if err := recorder.DispatchIndirect(
		resident.ldpcSoftKernel, resident.ldpcSoftBindings,
		resident.ldpcSoftIndirect, gpuLDPCSoftCorrectionIndirectOffset,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU soft payload correction: %w", err)
	}
	// The next correction in this recording works in the same message buffer.
	if err := recorder.Barrier(resident.ldpcNet, resident.ldpcMessages); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU soft payload correction: %w", err)
	}
	if err := stage("result"); err != nil {
		return err
	}
	if err := recordGPUOneWorkgroup(
		recorder, resident.primaryResultKernel, resident.primaryResultBindings, active,
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU primary result packer: %w", err)
	}
	if err := recorder.Barrier(resident.primaryResult, resident.primaryLevelSuccess); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU primary result: %w", err)
	}
	return nil
}
