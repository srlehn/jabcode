//go:build !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"sync/atomic"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

//go:embed shaders/primary_result.wgsl
var primaryResultWGSL string

const (
	gpuPrimaryResultMagic   = 0x4a414252
	gpuPrimaryResultVersion = 3

	gpuPrimaryResultHeaderWords     = 65
	gpuPrimaryResultPaletteWords    = (gpuMetadataMaxPaletteEntries*3 + 3) / 4
	gpuPrimaryResultPayload         = gpuPrimaryResultHeaderWords + gpuPrimaryResultPaletteWords
	gpuPrimaryResultDescriptor      = gpuPrimaryResultPayload + (gpuPayloadMaxBits+31)/32
	gpuPrimaryResultDescriptorWords = 4 * 5
	gpuPrimaryResultWords           = gpuPrimaryResultDescriptor + gpuPrimaryResultDescriptorWords
	gpuPrimaryResultDirectSlots     = 18
	gpuPrimaryResultFamilySlots     = 2 * gpuPrimaryResultDirectSlots
	gpuPrimaryResultBatchSlots      = gpuPrimaryResultFamilySlots + gpuPrimaryResultSecondSlots
	gpuPrimaryResultBatchStatus     = gpuPrimaryResultBatchSlots * gpuPrimaryResultWords
	gpuPrimaryResultBSIStatus       = gpuPrimaryResultBatchStatus + gpuPrimaryBatchStateWords
	gpuPrimaryResultBatchCoreWords  = gpuPrimaryResultBSIStatus + gpuPrimaryResultBSIWords
	gpuPrimaryResultSecondaryBase   = gpuPrimaryResultBatchCoreWords
	gpuPrimaryResultBatchWords      = gpuPrimaryResultSecondaryBase +
		gpuSecondaryResultSlots*gpuPrimaryResultWords
	gpuPrimaryResultCompactBase   = gpuPrimaryResultBatchWords
	gpuPrimaryResultResidentWords = gpuPrimaryResultCompactBase + gpuPrimaryResultWords
	gpuPrimaryCompactStatus       = gpuPrimaryResultWords
	gpuPrimaryCompactWords        = gpuPrimaryCompactStatus + gpuPrimaryBatchStateWords
	gpuPrimaryCompactBytes        = gpuPrimaryCompactWords * 4
	gpuPrimaryResultBatchBytes    = gpuPrimaryResultBatchWords * 4
	gpuPrimaryResultCurrentBytes  = (gpuPrimaryResultBatchStatus + gpuPrimaryBatchStateWords) * 4
	gpuPrimaryResultSecondBytes   = gpuPrimaryResultBatchCoreWords * 4

	// gpuSecondaryRootStride is the slot distance between two geometry
	// alternatives of one variant in the primary result batch.
	gpuSecondaryRootStride = gpuPrimaryResultDirectSlots / (gpuFinderDecisionMaxAlts + 1)

	gpuPrimaryResultMetaStatus            = 2
	gpuPrimaryResultPayloadStatus         = 3
	gpuPrimaryResultMetaModules           = 4
	gpuPrimaryResultNC                    = 5
	gpuPrimaryResultColors                = 6
	gpuPrimaryResultVersionX              = 7
	gpuPrimaryResultVersionY              = 8
	gpuPrimaryResultECLX                  = 9
	gpuPrimaryResultECLY                  = 10
	gpuPrimaryResultMask                  = 11
	gpuPrimaryResultSyndrome1             = 12
	gpuPrimaryResultSyndrome2             = 13
	gpuPrimaryResultPaletteLen            = 14
	gpuPrimaryResultNetBits               = 15
	gpuPrimaryResultMetaPart1Initial      = 16
	gpuPrimaryResultMetaPart1Corrections  = 17
	gpuPrimaryResultMetaPart2Initial      = 18
	gpuPrimaryResultMetaPart2Corrections  = 19
	gpuPrimaryResultPaletteSeparation     = 20
	gpuPrimaryResultPaletteDisagreement   = 21
	gpuPrimaryResultFixedAgreements       = 22
	gpuPrimaryResultFixedChecks           = 23
	gpuPrimaryResultEvidenceFlags         = 24
	gpuPrimaryResultPayloadInitial        = 25
	gpuPrimaryResultPayloadHardResidual   = 26
	gpuPrimaryResultPayloadCorrections    = 27
	gpuPrimaryResultPayloadSoftUsed       = 28
	gpuPrimaryResultPayloadSoftResidual   = 29
	gpuPrimaryResultPayloadSoftIterations = 30
	gpuPrimaryResultSideX                 = 31
	gpuPrimaryResultSideY                 = 32
	gpuPrimaryResultProfile               = 33
	gpuPrimaryResultSlot                  = 34
	gpuPrimaryResultGeometry              = 35
	gpuPrimaryResultCorner                = 36
	gpuPrimaryResultDegrees               = 37
	gpuPrimaryResultPrint                 = 38
	gpuPrimaryResultDockedPosition        = 39
	gpuPrimaryResultPatterns              = 40
	gpuPrimaryResultSecondaryState        = 64
)

const (
	gpuSecondaryStateUnavailable = iota
	gpuSecondaryStateComplete
	gpuSecondaryStateFailed
	// gpuSecondaryStateExhausted closes a tree the shared result pool cut off,
	// which is not a verdict on the tree.
	gpuSecondaryStateExhausted
)

const gpuPrimaryBatchStateWords = gpuFinderDecisionPatterns

func gpuPrimaryResultShaderSource() string {
	return fmt.Sprintf(
		"const RESULT_BATCH_SLOTS: u32 = %du;\nconst RESULT_SECONDARY_BASE: u32 = %du;\nconst RESULT_SECONDARY_SLOTS: u32 = %du;\nconst CONTROL_SECONDARY_BASE: u32 = %du;\nconst RESULT_COMPACT_BASE: u32 = %du;\nconst RESULT_DIRECT_SLOTS: u32 = %du;\n",
		gpuPrimaryResultBatchSlots,
		gpuPrimaryResultSecondaryBase,
		gpuSecondaryResultSlots,
		gpuSecondaryControlBase,
		gpuPrimaryResultCompactBase,
		gpuPrimaryResultDirectSlots,
	) + primaryResultWGSL
}

// weighedEveryPass reports whether the batch actually covered the prepared-pass
// retry graph: either every pass was admitted, or an earlier one produced a
// consistent selection and legitimately suppressed the rest. A batch that
// covered less has not weighed the family, so a caller must not treat its
// silence as a verdict.
func (state gpuPrimaryBatchState) weighedEveryPass() bool {
	// An unsupported slot is geometry this build cannot interpret, not a
	// family this build has rejected, so it leaves the level's own locate
	// with work to do however completely the pass graph ran.
	return state.Decline == 0 && state.Unsupported == 0 &&
		(state.Consistent || state.Admitted == uint32(gpuFinderDiagnosticPassSet))
}

type gpuPrimaryBatchState struct {
	Have           bool
	Consistent     bool
	Decline        uint32
	Pass           int
	Geometry       uint32
	Admitted       uint32
	Located        uint32
	Slots          int
	MetadataFailed int
	Unsupported    int
}

const (
	gpuPrimaryResultGeometryControlWords = 29
	gpuPrimaryResultControlWords         = gpuPrimaryResultGeometryControlWords +
		gpuSecondaryControlWords
	gpuPrimaryResultRetainedBytes = (gpuPrimaryResultResidentWords+
		gpuPrimaryResultControlWords)*4 + gpuSecondaryRetainedBytes

	gpuPrimaryResultControlGeometry = 0
	gpuPrimaryResultControlCorner   = 1
	gpuPrimaryResultControlDegrees  = 2
	gpuPrimaryResultControlValid    = 3
	gpuPrimaryResultControlPatterns = 4
	gpuPrimaryResultControlPrint    = 28
	gpuSecondaryControlBase         = gpuPrimaryResultGeometryControlWords
)

const (
	gpuPrimaryPayloadOK = iota
	gpuPrimaryPayloadFailed
	gpuPrimaryPayloadRejected
	gpuPrimaryPayloadInvalid
)

// gpuPrimaryResultBytes bounds a compact result by the sampled geometry. The
// metadata mode is not host-visible yet, so its prefix reserves the largest
// legal palette; corrected bits are packed and need only the sample's maximum
// possible eight bits per module.
func gpuPrimaryResultBytes(side image.Point) int {
	bits := side.X * side.Y * 8
	if bits < 0 || bits > gpuPayloadMaxBits {
		bits = gpuPayloadMaxBits
	}
	return (gpuPrimaryResultPayload + (bits+31)/32) * 4
}

func gpuPrimaryPayloadResult(out []byte, wantBits int) (dec []byte, ok bool, err error) {
	if !gpuPrimaryResultHeaderOK(out) {
		return nil, false, fmt.Errorf("jabcode: GPU primary result header is invalid")
	}
	status, haveStatus := gpuPrimaryResultWord(out, gpuPrimaryResultPayloadStatus)
	bits, haveBits := gpuPrimaryResultWord(out, gpuPrimaryResultNetBits)
	if !haveStatus || !haveBits || int(bits) != wantBits ||
		wantBits < 0 || wantBits > gpuPayloadMaxBits {
		return nil, false, fmt.Errorf("jabcode: GPU primary payload result shape is invalid")
	}
	last := gpuPrimaryResultPayload + (wantBits+31)/32
	if last*4 > len(out) {
		return nil, false, fmt.Errorf("jabcode: GPU primary payload result is truncated")
	}
	dec = make([]byte, wantBits)
	for at := range dec {
		packed, _ := gpuPrimaryResultWord(out, gpuPrimaryResultPayload+at/32)
		dec[at] = byte((packed >> (at % 32)) & 1)
	}
	return dec, status == gpuPrimaryPayloadOK, nil
}

func gpuPrimaryMetadataResult(out []byte) (gpuMetadataWalk, error) {
	var result gpuMetadataWalk
	if !gpuPrimaryResultHeaderOK(out) {
		return result, fmt.Errorf("jabcode: GPU primary result header is invalid")
	}
	fields := [...]struct {
		result int
		record int
	}{
		{gpuPrimaryResultMetaStatus, gpuMetadataRecordStatus},
		{gpuPrimaryResultMetaModules, gpuMetadataRecordModules},
		{gpuPrimaryResultNC, gpuMetadataRecordNC},
		{gpuPrimaryResultColors, gpuMetadataRecordColors},
		{gpuPrimaryResultVersionX, gpuMetadataRecordVersionX},
		{gpuPrimaryResultVersionY, gpuMetadataRecordVersionY},
		{gpuPrimaryResultECLX, gpuMetadataRecordECLX},
		{gpuPrimaryResultECLY, gpuMetadataRecordECLY},
		{gpuPrimaryResultMask, gpuMetadataRecordMask},
		{gpuPrimaryResultSyndrome1, gpuMetadataRecordSyndrome1},
		{gpuPrimaryResultSyndrome2, gpuMetadataRecordSyndrome2},
		{gpuPrimaryResultDockedPosition, gpuMetadataRecordDockedPosition},
	}
	paletteLen, ok := gpuPrimaryResultWord(out, gpuPrimaryResultPaletteLen)
	if !ok || paletteLen > gpuMetadataMaxPaletteEntries*3 {
		return result, fmt.Errorf("jabcode: GPU primary metadata palette is invalid")
	}
	status, _ := gpuPrimaryResultWord(out, gpuPrimaryResultMetaStatus)
	colors, _ := gpuPrimaryResultWord(out, gpuPrimaryResultColors)
	nc, _ := gpuPrimaryResultWord(out, gpuPrimaryResultNC)
	profile, _ := gpuPrimaryResultWord(out, gpuPrimaryResultProfile)
	historical := profile == gpuMetadataProfileBSI || profile == gpuMetadataProfilePreV2C
	var variant wire.Variant
	switch profile {
	case gpuMetadataProfileISO:
		variant = wire.ISO23634
	case gpuMetadataProfileISOHighColor:
		variant = wire.ISOHighColor
	case gpuMetadataProfileCurrentC:
		variant = wire.CurrentC
	case gpuMetadataProfileBSI:
		variant = wire.BSI
	case gpuMetadataProfilePreV2C:
		variant = wire.PreV2C
	default:
		return result, fmt.Errorf("jabcode: GPU primary metadata profile is invalid")
	}
	physicalCopies := spec.PaletteCopies(int(colors))
	if historical {
		physicalCopies = 2
	}
	minimumColors := uint32(4)
	if historical {
		minimumColors = 2
	}
	if status != gpuMetadataStatusUnsupported {
		if nc >= gpuMetadataModeCount || colors != 1<<(nc+1) ||
			colors < minimumColors ||
			colors > gpuPayloadMaxColors ||
			int(paletteLen) != int(colors)*physicalCopies*3 {
			return result, fmt.Errorf("jabcode: GPU primary metadata palette shape is invalid")
		}
	}
	recordWords := max(
		gpuMetadataRecordPalette+int(paletteLen),
		gpuMetadataRecordDockedPosition+1,
	)
	record := make([]byte, recordWords*4)
	for _, field := range fields {
		value, have := gpuPrimaryResultWord(out, field.result)
		if !have {
			return result, fmt.Errorf("jabcode: GPU primary metadata result is truncated")
		}
		binary.LittleEndian.PutUint32(record[field.record*4:], value)
	}
	physical := make([]byte, int(paletteLen))
	for at := range physical {
		packed, have := gpuPrimaryResultWord(out, gpuPrimaryResultHeaderWords+at/4)
		if !have {
			return result, fmt.Errorf("jabcode: GPU primary metadata palette is truncated")
		}
		physical[at] = byte((packed >> ((at % 4) * 8)) & 0xff)
	}
	for at, value := range physical {
		binary.LittleEndian.PutUint32(record[(gpuMetadataRecordPalette+at)*4:], uint32(value))
	}
	sideX, _ := gpuPrimaryResultWord(out, gpuPrimaryResultSideX)
	sideY, _ := gpuPrimaryResultWord(out, gpuPrimaryResultSideY)
	walk, err := gpuMetadataResult(record, variant, image.Pt(int(sideX), int(sideY)))
	// A pre-v2.0 C symbol announces its docked secondaries in its payload
	// stream, not in Part II, and the packer writes what the stream announced.
	// A defaulted walk never reaches Part II, yet the announcement stands.
	if err == nil && variant == wire.PreV2C {
		docked, _ := gpuPrimaryResultWord(out, gpuPrimaryResultDockedPosition)
		walk.DockedPosition = int(docked)
	}
	return walk, err
}

func gpuPrimaryEvidenceResult(out []byte, metadata gpuMetadataWalk) (core.PrimaryEvidence, error) {
	word := func(index int) (uint32, error) {
		value, ok := gpuPrimaryResultWord(out, index)
		if !ok {
			return 0, fmt.Errorf("jabcode: GPU primary evidence is truncated")
		}
		return value, nil
	}
	indices := [...]int{
		gpuPrimaryResultMetaPart1Initial,
		gpuPrimaryResultSyndrome1,
		gpuPrimaryResultMetaPart1Corrections,
		gpuPrimaryResultMetaPart2Initial,
		gpuPrimaryResultSyndrome2,
		gpuPrimaryResultMetaPart2Corrections,
		gpuPrimaryResultPaletteSeparation,
		gpuPrimaryResultPaletteDisagreement,
		gpuPrimaryResultFixedAgreements,
		gpuPrimaryResultFixedChecks,
		gpuPrimaryResultEvidenceFlags,
		gpuPrimaryResultPayloadInitial,
		gpuPrimaryResultPayloadHardResidual,
		gpuPrimaryResultPayloadCorrections,
		gpuPrimaryResultPayloadSoftUsed,
		gpuPrimaryResultPayloadSoftResidual,
		gpuPrimaryResultPayloadSoftIterations,
	}
	var values [len(indices)]uint32
	for at, index := range indices {
		value, err := word(index)
		if err != nil {
			return core.PrimaryEvidence{}, err
		}
		values[at] = value
	}
	return core.PrimaryEvidence{
		Available:                 true,
		MetadataExplicit:          !metadata.Defaulted,
		MetadataDefaultAllowed:    values[10]&2 != 0,
		FixedPatternUsed:          values[10]&1 != 0,
		SoftFallbackUsed:          values[14] != 0,
		MetadataPartIInitial:      values[0],
		MetadataPartIResidual:     values[1],
		MetadataPartICorrections:  values[2],
		MetadataPartIIInitial:     values[3],
		MetadataPartIIResidual:    values[4],
		MetadataPartIICorrections: values[5],
		PaletteSeparation:         math.Float32frombits(values[6]),
		PaletteDisagreement:       math.Float32frombits(values[7]),
		FixedAgreements:           values[8],
		FixedChecks:               values[9],
		PayloadInitial:            values[11],
		PayloadHardResidual:       values[12],
		PayloadCorrections:        values[13],
		PayloadSoftResidual:       values[15],
		PayloadSoftIterations:     values[16],
	}, nil
}

func gpuPrimaryResultHeaderOK(out []byte) bool {
	magic, haveMagic := gpuPrimaryResultWord(out, 0)
	version, haveVersion := gpuPrimaryResultWord(out, 1)
	return haveMagic && haveVersion && magic == gpuPrimaryResultMagic &&
		version == gpuPrimaryResultVersion
}

func gpuPrimaryResultWord(out []byte, index int) (uint32, bool) {
	if index < 0 || (index+1)*4 > len(out) {
		return 0, false
	}
	return binary.LittleEndian.Uint32(out[index*4:]), true
}

func gpuPrimaryResultSlotBytes(out []byte, slot int) ([]byte, bool) {
	start := slot * gpuPrimaryResultWords * 4
	end := start + gpuPrimaryResultWords*4
	if slot < 0 || start < 0 || end > len(out) {
		return nil, false
	}
	return out[start:end], true
}

// gpuPrimaryBatchTransferBytes omits result sections the recorded graph could
// not have populated. Current-only batches otherwise moved every recursive
// historical slot even though those bytes had been cleared to zero.
func gpuPrimaryBatchTransferBytes(second bool, secondVariants []wire.Variant) int {
	if len(secondVariants) != 0 {
		return gpuPrimaryResultBatchBytes
	}
	if second {
		return gpuPrimaryResultSecondBytes
	}
	return gpuPrimaryResultCurrentBytes
}

func gpuPrimaryBatchResults(
	out []byte,
	variants []wire.Variant,
) ([]PrimaryBatchAttempt, gpuPrimaryBatchState, error) {
	return gpuPrimaryFamilyResults(
		out,
		variants,
		0,
		gpuPrimaryResultFamilySlots,
		gpuPrimaryResultBatchStatus,
		gpuFinderDecisionMode,
	)
}

// gpuPrimaryCompactResults expands the device-selected current attempt only
// far enough to reuse the fixed-batch validator. The transfer stays compact;
// this temporary buffer exists solely to retain one parser for both paths.
func gpuPrimaryCompactResults(
	out []byte,
	variants []wire.Variant,
) ([]PrimaryBatchAttempt, gpuPrimaryBatchState, error) {
	var state gpuPrimaryBatchState
	if len(out) < gpuPrimaryCompactBytes {
		return nil, state, fmt.Errorf("jabcode: compact GPU primary result is truncated")
	}
	expanded := make([]byte, gpuPrimaryResultCurrentBytes)
	copy(
		expanded[gpuPrimaryResultBatchStatus*4:],
		out[gpuPrimaryCompactStatus*4:gpuPrimaryCompactBytes],
	)
	one := out[:gpuPrimaryResultWords*4]
	if gpuPrimaryResultHeaderOK(one) {
		slot, _ := gpuPrimaryResultWord(one, gpuPrimaryResultSlot)
		if slot >= gpuPrimaryResultFamilySlots {
			return nil, state, fmt.Errorf("jabcode: compact GPU primary result slot %d is invalid", slot)
		}
		start := int(slot) * gpuPrimaryResultWords * 4
		copy(expanded[start:start+gpuPrimaryResultWords*4], one)
	}
	return gpuPrimaryBatchResults(expanded, variants)
}

func gpuPrimaryFamilyResults(
	out []byte,
	variants []wire.Variant,
	firstSlot int,
	slotCount int,
	statusWord int,
	diagnosticWord int,
) ([]PrimaryBatchAttempt, gpuPrimaryBatchState, error) {
	state := gpuPrimaryBatchState{Pass: -1}
	requiredWords := max(
		(firstSlot+slotCount)*gpuPrimaryResultWords,
		statusWord+max(gpuFinderDecisionDeclined+1, diagnosticWord+1),
	)
	if len(variants) < 1 || len(variants) > 2 ||
		firstSlot < 0 || slotCount < gpuPrimaryResultDirectSlots ||
		slotCount > gpuPrimaryResultFamilySlots ||
		firstSlot+slotCount > gpuPrimaryResultBatchSlots ||
		statusWord < gpuPrimaryResultBatchSlots*gpuPrimaryResultWords ||
		len(out) < requiredWords*4 {
		return nil, state, fmt.Errorf("jabcode: GPU primary result batch shape is invalid")
	}
	status := out[statusWord*4:]
	have, _ := gpuPrimaryResultWord(status, gpuFinderDecisionHave)
	consistent, _ := gpuPrimaryResultWord(status, gpuFinderDecisionConsistent)
	decline, _ := gpuPrimaryResultWord(status, gpuFinderDecisionDeclined)
	missing, _ := gpuPrimaryResultWord(status, gpuFinderDecisionMissing)
	cornerMiss, _ := gpuPrimaryResultWord(status, gpuFinderDecisionCornerMiss)
	diagnostic, _ := gpuPrimaryResultWord(status, diagnosticWord)
	admitted := (diagnostic & gpuFinderDiagnosticAdmittedMask) >> gpuFinderDiagnosticAdmittedShift
	located := (diagnostic & gpuFinderDiagnosticLocatedMask) >> gpuFinderDiagnosticLocatedShift
	pass := diagnostic & gpuFinderDiagnosticPassMask
	geometry := diagnostic & gpuFinderDiagnosticGeometryMask
	if have > 1 || consistent > have || decline&^uint32(gpuFinderDeclineMask) != 0 {
		return nil, state, fmt.Errorf("jabcode: GPU primary result batch status is invalid")
	}
	if diagnostic&^uint32(gpuFinderDiagnosticMask) != 0 ||
		located&^admitted != 0 ||
		(have == 0 && (pass != 0 || geometry != 0 || located != 0)) ||
		(have != 0 && pass >= maxFinderPreparedPasses) ||
		(have != 0 && located != 0 && located&(1<<pass) == 0) {
		return nil, state, fmt.Errorf("jabcode: GPU primary result batch diagnostics are invalid")
	}
	state.Have = have != 0
	state.Consistent = consistent != 0
	state.Decline = decline
	state.Admitted = admitted
	state.Located = located
	if state.Have {
		state.Pass = int(pass)
	}
	state.Geometry = geometry
	validDegrees := func(value uint32) bool {
		switch value {
		case 0, 15, 30, 45, 60, 75, 90:
			return true
		}
		return false
	}
	var attempts []PrimaryBatchAttempt
	for familySlot := 0; familySlot < slotCount; familySlot++ {
		slot := firstSlot + familySlot
		one, ok := gpuPrimaryResultSlotBytes(out, slot)
		if !ok {
			return nil, state, fmt.Errorf("jabcode: GPU primary result slot %d is truncated", slot)
		}
		sideX, _ := gpuPrimaryResultWord(one, gpuPrimaryResultSideX)
		sideY, _ := gpuPrimaryResultWord(one, gpuPrimaryResultSideY)
		if sideX == 0 && sideY == 0 {
			continue
		}
		state.Slots++
		logicalSlot := familySlot % gpuPrimaryResultDirectSlots
		variantSlot := logicalSlot % 2
		if variantSlot >= len(variants) || !gpuPrimaryResultHeaderOK(one) {
			return nil, state, fmt.Errorf("jabcode: GPU primary result slot %d is invalid", slot)
		}
		word := func(index int) uint32 {
			value, _ := gpuPrimaryResultWord(one, index)
			return value
		}
		geometry := logicalSlot / 2
		degrees := word(gpuPrimaryResultDegrees)
		corner := CornerSource(word(gpuPrimaryResultCorner))
		if int(word(gpuPrimaryResultSlot)) != slot ||
			int(word(gpuPrimaryResultGeometry)) != geometry ||
			word(gpuPrimaryResultProfile) != gpuMetadataProfile(variants[variantSlot]) ||
			!spec.ValidSideSize(int(sideX)) || !spec.ValidSideSize(int(sideY)) ||
			geometry > gpuFinderDecisionMaxAlts || corner > CornerContextual ||
			!validDegrees(degrees) || word(gpuPrimaryResultPrint) > 1 {
			return nil, state, fmt.Errorf("jabcode: GPU primary result slot %d descriptor is invalid", slot)
		}
		attempt := PrimaryBatchAttempt{
			Variant:        variants[variantSlot],
			Side:           image.Pt(int(sideX), int(sideY)),
			Corner:         corner,
			Degrees:        float64(degrees),
			Slot:           logicalSlot,
			Geometry:       geometry,
			AlignmentRetry: familySlot >= gpuPrimaryResultDirectSlots,
			PrintDetected:  word(gpuPrimaryResultPrint) != 0,
		}
		if firstSlot == 0 && geometry == 0 && !attempt.AlignmentRetry &&
			attempt.Corner == CornerConstructed && missing == 1 && cornerMiss < uint32(len(attempt.Patterns)) {
			attempt.constructedCorner = int(cornerMiss) + 1
		}
		for pattern := range attempt.Patterns {
			base := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
			typ := word(base)
			x := math.Float32frombits(word(base + 2))
			y := math.Float32frombits(word(base + 3))
			module := math.Float32frombits(word(base + 4))
			found := word(base + 5)
			if typ != uint32(pattern) || found == 0 || module <= 0 ||
				math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) ||
				math.IsNaN(float64(y)) || math.IsInf(float64(y), 0) ||
				math.IsNaN(float64(module)) || math.IsInf(float64(module), 0) {
				return nil, state, fmt.Errorf(
					"jabcode: GPU primary result slot %d finder %d is invalid", slot, pattern)
			}
			attempt.Patterns[pattern] = FinderPattern{
				Typ:        pattern,
				direction:  int(int32(word(base + 1))),
				Center:     core.PointF{X: float64(x), Y: float64(y)},
				ModuleSize: float64(module),
				FoundCount: int(found),
			}
		}
		if word(gpuPrimaryResultMetaStatus) == gpuMetadataStatusFailed {
			state.MetadataFailed++
			continue
		}
		walk, err := gpuPrimaryMetadataResult(one)
		if err != nil {
			return nil, state, fmt.Errorf("jabcode: parse GPU primary result slot %d: %w", slot, err)
		}
		if walk.Unsupported {
			state.Unsupported++
			continue
		}
		bits := word(gpuPrimaryResultNetBits)
		if bits > gpuPayloadMaxBits {
			return nil, state, fmt.Errorf("jabcode: GPU primary result slot %d payload is invalid", slot)
		}
		payload, payloadOK, err := gpuPrimaryPayloadResult(one, int(bits))
		if err != nil {
			return nil, state, fmt.Errorf("jabcode: parse GPU primary result slot %d payload: %w", slot, err)
		}
		attempt.Result = core.PrimaryDeviceResult{
			Metadata:  gpuPrimaryMetadata(walk),
			Payload:   payload,
			PayloadOK: payloadOK,
		}
		attempt.Result.Evidence, err = gpuPrimaryEvidenceResult(one, walk)
		if err != nil {
			return nil, state, fmt.Errorf("jabcode: parse GPU primary result slot %d evidence: %w", slot, err)
		}
		attempts = append(attempts, attempt)
	}
	if len(attempts) != 0 && !state.Have {
		return nil, state, fmt.Errorf("jabcode: GPU primary result batch has payloads without a finder")
	}
	return attempts, state, nil
}

func (resident *gpuResidentBinarizer) initializePrimaryResult() error {
	var err error
	resident.primaryResult, err = resident.device.NewBuffer(gpuPrimaryResultResidentWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU primary result: %w", err)
	}
	resident.primaryResultControl, err = resident.device.NewBuffer(gpuPrimaryResultControlWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU primary result control: %w", err)
	}
	resident.primaryResultKernel, err = resident.kernels.primaryResult()
	if err != nil {
		return err
	}
	resident.primaryResultBindings, err = resident.primaryResultKernel.NewBindings(
		vulki.BindBuffer(0, resident.metadataRecord),
		vulki.BindBuffer(1, resident.payloadParams),
		vulki.BindBuffer(2, resident.ldpcParams),
		vulki.BindBuffer(3, resident.ldpcNet),
		vulki.BindBuffer(4, resident.primaryResult),
		vulki.BindBuffer(5, resident.sampleParams),
		vulki.BindBuffer(6, resident.primaryResultControl),
		vulki.BindBuffer(7, resident.primaryLevelSuccess),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU primary result: %w", err)
	}
	return nil
}

// gpuPrimaryDecoder holds the fused decode to the route lease that produced the
// sampled grid. A stale detector must decline instead of consuming the next
// route's resident buffers.
type gpuPrimaryDecoder struct {
	resident *gpuResidentBinarizer
	epoch    *atomic.Uint64
	lease    uint64
}

func (decoder gpuPrimaryDecoder) DecodePrimary(
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
) (core.PrimaryDeviceResult, error) {
	if decoder.epoch.Load() != decoder.lease {
		return core.PrimaryDeviceResult{}, fmt.Errorf(
			"jabcode: GPU route context was released before primary decode")
	}
	return decoder.resident.DecodePrimary(matrix, symbol)
}

// DecodePrimary records metadata interpretation through payload correction and
// result packing as one submission. The sampled module grid is its only input;
// the packed primary result is its only transfer back.
func (resident *gpuResidentBinarizer) DecodePrimary(
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
) (core.PrimaryDeviceResult, error) {
	var result core.PrimaryDeviceResult
	if resident == nil || resident.closed || resident.primaryResultBindings == nil ||
		matrix == nil || symbol == nil {
		return result, fmt.Errorf("jabcode: resident GPU primary decoder is unavailable")
	}
	side := image.Pt(matrix.Width, matrix.Height)
	if !spec.ValidSideSize(side.X) || !spec.ValidSideSize(side.Y) ||
		side.X > gpuSampleMaxSide || side.Y > gpuSampleMaxSide {
		return result, fmt.Errorf("jabcode: GPU primary side %dx%d is out of range", side.X, side.Y)
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if matrix != resident.sampledGrid {
		return result, fmt.Errorf("jabcode: GPU primary decode was asked about another sample")
	}
	resident.payloadControlReady = false

	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return result, fmt.Errorf("jabcode: create GPU primary recorder: %w", err)
	}
	defer recorder.Close()
	if err := resident.recordMetadataWalk(recorder, symbol.WireVariant); err != nil {
		return result, err
	}
	if err := resident.recordPayloadCorrection(recorder, nil, nil, true); err != nil {
		return result, err
	}

	out := make([]byte, gpuPrimaryResultBytes(side))
	phaseprobe.Count("download.primary_result", len(out))
	if err := recorder.Download(resident.primaryResult, 0, out); err != nil {
		return result, fmt.Errorf("jabcode: record GPU primary result download: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		resident.permutationCacheDirty = true
		resident.ldpcMatrixCacheDirty = true
		return result, fmt.Errorf("jabcode: run fused GPU primary decode: %w", err)
	}
	resident.permutationCacheDirty = false
	resident.ldpcMatrixCacheDirty = false
	resident.metadataRowsReady = true

	walk, err := gpuPrimaryMetadataResult(out)
	if err != nil {
		return result, err
	}
	if walk.Unsupported {
		return result, fmt.Errorf("jabcode: GPU primary decode does not cover %d colours", walk.Colors)
	}
	bits, haveBits := gpuPrimaryResultWord(out, gpuPrimaryResultNetBits)
	if !haveBits || bits > gpuPayloadMaxBits {
		return result, fmt.Errorf("jabcode: GPU primary result payload length is invalid")
	}
	payload, payloadOK, err := gpuPrimaryPayloadResult(out, int(bits))
	if err != nil {
		return result, err
	}
	result.Metadata = gpuPrimaryMetadata(walk)
	result.Payload = payload
	result.PayloadOK = payloadOK
	result.Evidence, err = gpuPrimaryEvidenceResult(out, walk)
	if err != nil {
		return core.PrimaryDeviceResult{}, err
	}
	return result, nil
}
