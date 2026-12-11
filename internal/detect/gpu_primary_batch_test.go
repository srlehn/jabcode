//go:build !js

package detect

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestGPUHistoricalPrimaryResultExpandsPhysicalPalette(t *testing.T) {
	out := make([]byte, gpuPrimaryResultWords*4)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(out[index*4:], value)
	}
	put(0, gpuPrimaryResultMagic)
	put(1, gpuPrimaryResultVersion)
	put(gpuPrimaryResultMetaStatus, gpuMetadataStatusOK)
	put(gpuPrimaryResultNC, 2)
	put(gpuPrimaryResultColors, 8)
	put(gpuPrimaryResultVersionX, 8)
	put(gpuPrimaryResultVersionY, 6)
	put(gpuPrimaryResultECLX, 3)
	put(gpuPrimaryResultECLY, 7)
	put(gpuPrimaryResultProfile, gpuMetadataProfileBSI)
	put(gpuPrimaryResultSideX, uint32(spec.VersionToSize(8)))
	put(gpuPrimaryResultSideY, uint32(spec.VersionToSize(6)))
	put(gpuPrimaryResultDockedPosition, 9)
	physical := make([]byte, 8*2*3)
	for at := range physical {
		physical[at] = byte(at + 1)
	}
	put(gpuPrimaryResultPaletteLen, uint32(len(physical)))
	for word := 0; word < (len(physical)+3)/4; word++ {
		var packed uint32
		for octet := 0; octet < 4 && word*4+octet < len(physical); octet++ {
			packed |= uint32(physical[word*4+octet]) << (octet * 8)
		}
		put(gpuPrimaryResultHeaderWords+word, packed)
	}

	walk, err := gpuPrimaryMetadataResult(out)
	if err != nil {
		t.Fatal(err)
	}
	stride := 8 * 3
	want := append([]byte(nil), physical[:stride]...)
	want = append(want, physical[stride:]...)
	want = append(want, physical[stride:]...)
	want = append(want, physical[:stride]...)
	if !bytes.Equal(walk.Palette, want) || walk.DockedPosition != 9 {
		t.Fatalf("historical result palette/docked = (%v, %d), want (%v, 9)",
			walk.Palette, walk.DockedPosition, want)
	}
}

// TestGPUPreV2PrimaryResultKeepsStreamDockingWhenDefaulted holds the docking a
// pre-v2.0 C primary announces in its stream. Its metadata walk defaults
// without Part II, so a parser that took docking from Part II alone read every
// such primary as single and rejected the secondary tree the device decoded.
func TestGPUPreV2PrimaryResultKeepsStreamDockingWhenDefaulted(t *testing.T) {
	out := make([]byte, gpuPrimaryResultWords*4)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(out[index*4:], value)
	}
	put(0, gpuPrimaryResultMagic)
	put(1, gpuPrimaryResultVersion)
	put(gpuPrimaryResultMetaStatus, gpuMetadataStatusDefault)
	put(gpuPrimaryResultNC, 2)
	put(gpuPrimaryResultColors, 8)
	put(gpuPrimaryResultProfile, gpuMetadataProfilePreV2C)
	put(gpuPrimaryResultDockedPosition, 0x8)
	put(gpuPrimaryResultPaletteLen, 8*2*3)

	walk, err := gpuPrimaryMetadataResult(out)
	if err != nil {
		t.Fatal(err)
	}
	if !walk.Defaulted || walk.DockedPosition != 0x8 {
		t.Fatalf("pre-v2.0 C defaulted/docked = (%v, %#x), want (true, 0x8)",
			walk.Defaulted, walk.DockedPosition)
	}
}

func TestGPUPrimaryBatchParsesOneActiveFixedSlot(t *testing.T) {
	out := make([]byte, gpuPrimaryResultBatchWords*4)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(out[index*4:], value)
	}
	put(0, gpuPrimaryResultMagic)
	put(1, gpuPrimaryResultVersion)
	put(gpuPrimaryResultMetaStatus, gpuMetadataStatusDefault)
	put(gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
	put(gpuPrimaryResultMetaModules, 64)
	put(gpuPrimaryResultNC, 1)
	put(gpuPrimaryResultColors, 4)
	put(gpuPrimaryResultPaletteLen, uint32(4*spec.PaletteCopies(4)*3))
	put(gpuPrimaryResultNetBits, 1)
	put(gpuPrimaryResultPaletteSeparation, math.Float32bits(12))
	put(gpuPrimaryResultPaletteDisagreement, math.Float32bits(1))
	put(gpuPrimaryResultFixedAgreements, 20)
	put(gpuPrimaryResultFixedChecks, 20)
	put(gpuPrimaryResultEvidenceFlags, 1)
	put(gpuPrimaryResultPayload, 1)
	put(gpuPrimaryResultSideX, 21)
	put(gpuPrimaryResultSideY, 21)
	put(gpuPrimaryResultProfile, gpuMetadataProfileISO)
	put(gpuPrimaryResultSlot, 0)
	put(gpuPrimaryResultGeometry, 0)
	put(gpuPrimaryResultCorner, uint32(CornerFound))
	put(gpuPrimaryResultDegrees, 0)
	put(gpuPrimaryResultPrint, 1)
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionHave, 1)
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionConsistent, 1)
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionMode,
		4|gpuFinderDiagnosticGeometrySeen|gpuFinderDiagnosticGeometryValid|
			0x1f<<gpuFinderDiagnosticAdmittedShift|
			0x10<<gpuFinderDiagnosticLocatedShift)
	for pattern := range 4 {
		base := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
		put(base, uint32(pattern))
		put(base+2, math.Float32bits(float32(10+pattern*20)))
		put(base+3, math.Float32bits(float32(15+pattern*20)))
		put(base+4, math.Float32bits(4))
		put(base+5, 1)
	}

	attempts, state, err := gpuPrimaryBatchResults(out, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatal(err)
	}
	if !state.Have || !state.Consistent || state.Decline != 0 || state.Pass != 4 ||
		state.Geometry != gpuFinderDiagnosticGeometrySeen|gpuFinderDiagnosticGeometryValid ||
		state.Admitted != 0x1f || state.Located != 0x10 ||
		state.Slots != 1 ||
		state.MetadataFailed != 0 || state.Unsupported != 0 {
		t.Fatalf("active primary batch state = %+v", state)
	}
	if len(attempts) != 1 {
		t.Fatalf("attempts = %d, want 1", len(attempts))
	}
	if got := attempts[0]; got.Slot != 0 || got.Geometry != 0 ||
		got.Side.X != 21 || got.Side.Y != 21 || !got.Result.PayloadOK ||
		!got.Result.Evidence.Admitted() || got.AlignmentRetry || !got.PrintDetected {
		t.Fatalf("parsed attempt = %+v", got)
	}

	alignmentBase := gpuPrimaryResultDirectSlots * gpuPrimaryResultWords
	copy(out[alignmentBase*4:], out[:gpuPrimaryResultWords*4])
	put(alignmentBase+gpuPrimaryResultSlot, gpuPrimaryResultDirectSlots)
	attempts, state, err = gpuPrimaryBatchResults(out, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatal(err)
	}
	if !state.Have || !state.Consistent || state.Decline != 0 || state.Slots != 2 ||
		state.MetadataFailed != 0 || state.Unsupported != 0 {
		t.Fatalf("paired primary batch state = %+v", state)
	}
	if len(attempts) != 2 {
		t.Fatalf("paired attempts = %d, want 2", len(attempts))
	}
	if got := attempts[1]; !got.AlignmentRetry || got.Slot != 0 || got.Geometry != 0 {
		t.Fatalf("parsed alignment attempt = %+v", got)
	}

	put(gpuPrimaryResultCorner, uint32(CornerConstructed))
	put(alignmentBase+gpuPrimaryResultCorner, uint32(CornerConstructed))
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionMissing, 1)
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionCornerMiss, fp3)
	attempts, _, err = gpuPrimaryBatchResults(out, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatal(err)
	}
	if attempts[0].constructedCorner != fp3+1 || attempts[1].constructedCorner != 0 {
		t.Fatalf("unexpected constructed-corner indices: direct %d, aligned %d",
			attempts[0].constructedCorner, attempts[1].constructedCorner)
	}
}

func TestGPUPrimaryBatchPreservesDeviceDecline(t *testing.T) {
	out := make([]byte, gpuPrimaryResultCurrentBytes)
	binary.LittleEndian.PutUint32(
		out[(gpuPrimaryResultBatchStatus+gpuFinderDecisionDeclined)*4:],
		gpuFinderDeclineAssemblyDeferred,
	)
	attempts, state, err := gpuPrimaryBatchResults(out, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatal(err)
	}
	if len(attempts) != 0 || state.Decline != gpuFinderDeclineAssemblyDeferred {
		t.Fatalf("declined batch = (%d, %#x), want (0, %#x)",
			len(attempts), state.Decline, gpuFinderDeclineAssemblyDeferred)
	}
}

func TestGPUPrimaryCompactResultRetainsSelectedSlotAndState(t *testing.T) {
	full := make([]byte, gpuPrimaryResultCurrentBytes)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(full[index*4:], value)
	}
	put(0, gpuPrimaryResultMagic)
	put(1, gpuPrimaryResultVersion)
	put(gpuPrimaryResultMetaStatus, gpuMetadataStatusDefault)
	put(gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
	put(gpuPrimaryResultMetaModules, 64)
	put(gpuPrimaryResultNC, 1)
	put(gpuPrimaryResultColors, 4)
	put(gpuPrimaryResultPaletteLen, uint32(4*spec.PaletteCopies(4)*3))
	put(gpuPrimaryResultNetBits, 1)
	put(gpuPrimaryResultPayload, 1)
	put(gpuPrimaryResultSideX, 21)
	put(gpuPrimaryResultSideY, 21)
	put(gpuPrimaryResultProfile, gpuMetadataProfileISO)
	put(gpuPrimaryResultSlot, 0)
	put(gpuPrimaryResultGeometry, 0)
	put(gpuPrimaryResultCorner, uint32(CornerFound))
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionHave, 1)
	put(gpuPrimaryResultBatchStatus+gpuFinderDecisionConsistent, 1)
	for pattern := range gpuFinderDecisionPatterns {
		base := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
		put(base, uint32(pattern))
		put(base+2, math.Float32bits(float32(pattern+1)))
		put(base+3, math.Float32bits(float32(pattern+2)))
		put(base+4, math.Float32bits(3))
		put(base+5, 1)
	}

	compact := make([]byte, gpuPrimaryCompactBytes)
	copy(compact, full[:gpuPrimaryResultWords*4])
	copy(compact[gpuPrimaryCompactStatus*4:],
		full[gpuPrimaryResultBatchStatus*4:(gpuPrimaryResultBatchStatus+gpuPrimaryBatchStateWords)*4])
	attempts, state, err := gpuPrimaryCompactResults(compact, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatalf("parse compact primary result: %v", err)
	}
	if len(attempts) != 1 || !attempts[0].Result.PayloadOK || !state.Have || !state.Consistent {
		t.Fatalf("compact primary result = attempts=%d payload=%t state=%+v",
			len(attempts), len(attempts) == 1 && attempts[0].Result.PayloadOK, state)
	}
}

func TestGPUPrimaryBatchPreservesPassAdmissionWithoutFinder(t *testing.T) {
	out := make([]byte, gpuPrimaryResultBatchBytes)
	binary.LittleEndian.PutUint32(
		out[(gpuPrimaryResultBatchStatus+gpuFinderDecisionMode)*4:],
		0x2b<<gpuFinderDiagnosticAdmittedShift,
	)
	attempts, state, err := gpuPrimaryBatchResults(out, []wire.Variant{wire.ISO23634})
	if err != nil {
		t.Fatal(err)
	}
	if len(attempts) != 0 || state.Have || state.Pass != -1 ||
		state.Geometry != 0 || state.Admitted != 0x2b || state.Located != 0 {
		t.Fatalf("empty admitted batch = %+v with %d attempts", state, len(attempts))
	}
}

func TestGPUPrimaryResultBatchBoundMatchesShader(t *testing.T) {
	declineReasons := map[string]uint32{
		"DECLINE_ASSEMBLY_INVALID":        gpuFinderDeclineAssemblyInvalid,
		"DECLINE_ASSEMBLY_DEFERRED":       gpuFinderDeclineAssemblyDeferred,
		"DECLINE_FOLD_DROPPED":            gpuFinderDeclineFoldDropped,
		"DECLINE_FAMILY_POOL_DROPPED":     gpuFinderDeclineFamilyPoolDropped,
		"DECLINE_CONTEXTUAL_POOL_DROPPED": gpuFinderDeclineContextualPoolDropped,
	}
	for name, want := range declineReasons {
		if got := wgslUintConstant(t, finderDecisionWGSL, name); got != want {
			t.Errorf("%s = %#x, want %#x", name, got, want)
		}
	}
	diagnostics := map[string]uint32{
		"DIAGNOSTIC_GEOMETRY_SEEN":     gpuFinderDiagnosticGeometrySeen,
		"DIAGNOSTIC_SIDE_INVALID":      gpuFinderDiagnosticSideInvalid,
		"DIAGNOSTIC_FRAME_INVALID":     gpuFinderDiagnosticFrameInvalid,
		"DIAGNOSTIC_TRANSFORM_INVALID": gpuFinderDiagnosticTransformInvalid,
		"DIAGNOSTIC_MODULE_INVALID":    gpuFinderDiagnosticModuleInvalid,
		"DIAGNOSTIC_GEOMETRY_VALID":    gpuFinderDiagnosticGeometryValid,
	}
	for name, want := range diagnostics {
		if got := wgslUintConstant(t, finderGeometryWGSL, name); got != want {
			t.Errorf("%s = %#x, want %#x", name, got, want)
		}
	}
	if gpuFinderDeclineMask != gpuFinderDeclineAssemblyInvalid|
		gpuFinderDeclineAssemblyDeferred|gpuFinderDeclineFoldDropped|
		gpuFinderDeclineFamilyPoolDropped|gpuFinderDeclineContextualPoolDropped {
		t.Fatal("resident finder decline mask omits a reason")
	}
	if gpuPrimaryResultDirectSlots != 2*(1+gpuFinderDecisionMaxAlts) {
		t.Fatalf("direct slots = %d, want two interpretations of every geometry",
			gpuPrimaryResultDirectSlots)
	}
	if gpuPrimaryResultBatchSlots != gpuPrimaryResultFamilySlots+gpuPrimaryResultSecondSlots {
		t.Fatalf("batch slots = %d, want current and enabled historical results",
			gpuPrimaryResultBatchSlots)
	}
	if gpuPrimaryResultBatchStatus != gpuPrimaryResultBatchSlots*gpuPrimaryResultWords ||
		gpuPrimaryBatchStateWords != gpuFinderDecisionPatterns ||
		gpuPrimaryResultBSIStatus != gpuPrimaryResultBatchStatus+gpuPrimaryBatchStateWords ||
		gpuPrimaryResultBatchCoreWords != gpuPrimaryResultBSIStatus+gpuPrimaryResultBSIWords ||
		gpuPrimaryResultSecondaryBase != gpuPrimaryResultBatchCoreWords ||
		gpuPrimaryResultBatchWords != gpuPrimaryResultSecondaryBase+
			gpuSecondaryResultSlots*gpuPrimaryResultWords ||
		gpuPrimaryResultCompactBase != gpuPrimaryResultBatchWords ||
		gpuPrimaryResultResidentWords != gpuPrimaryResultCompactBase+gpuPrimaryResultWords ||
		gpuPrimaryCompactWords != gpuPrimaryResultWords+gpuPrimaryBatchStateWords {
		t.Fatalf("primary batch status is outside the fixed result download")
	}
	if gpuPrimaryBatchTransferBytes(false, nil) != gpuPrimaryResultCurrentBytes ||
		gpuPrimaryBatchTransferBytes(true, nil) != gpuPrimaryResultSecondBytes ||
		gpuPrimaryBatchTransferBytes(true, []wire.Variant{wire.BSI}) !=
			gpuPrimaryResultBatchBytes ||
		gpuPrimaryResultCurrentBytes > gpuPrimaryResultSecondBytes ||
		gpuPrimaryResultSecondBytes > gpuPrimaryResultBatchBytes {
		t.Fatal("primary batch transfer sizes do not follow the recorded families")
	}
	// A build with no second family must not pay for one in every batch.
	if gpuPrimaryResultBSIWords != 0 && !bsiFamilyFinderEnabled {
		t.Fatal("the fixed result batch reserves a family this build cannot decode")
	}
	if gpuPrimaryResultControlPatterns+4*gpuFinderFoldPatternWords !=
		gpuPrimaryResultControlPrint ||
		gpuPrimaryResultControlPrint+1 != gpuPrimaryResultGeometryControlWords ||
		gpuPrimaryResultControlWords != gpuPrimaryResultGeometryControlWords+
			gpuSecondaryControlWords {
		t.Fatalf("primary result control holds an incomplete finder quad")
	}
	source := gpuPrimaryResultShaderSource()
	wants := map[string]uint32{
		"RESULT_BATCH_SLOTS":     gpuPrimaryResultBatchSlots,
		"RESULT_SECONDARY_BASE":  gpuPrimaryResultSecondaryBase,
		"RESULT_SECONDARY_SLOTS": gpuSecondaryResultSlots,
		"CONTROL_SECONDARY_BASE": gpuSecondaryControlBase,
		"RESULT_COMPACT_BASE":    gpuPrimaryResultCompactBase,
		"RESULT_DIRECT_SLOTS":    gpuPrimaryResultDirectSlots,
		"RESULT_PRINT":           gpuPrimaryResultPrint,
	}
	for name, want := range wants {
		if got := wgslUintConstant(t, source, name); got != want {
			t.Errorf("%s = %d, want %d", name, got, want)
		}
	}
}

func TestGPUPrimaryPrintProvenanceLayoutMatchesShaders(t *testing.T) {
	wants := []struct {
		name   string
		source string
		want   uint32
	}{
		{"finder decision print", finderDecisionWGSL, gpuFinderDecisionPrint},
		{"finder geometry decision print", finderGeometryWGSL, gpuFinderDecisionPrint},
		{"finder geometry control print", finderGeometryWGSL, gpuPrimaryResultControlPrint},
		{"primary result control print", primaryResultWGSL, gpuPrimaryResultControlPrint},
	}
	names := []string{"DECISION_PRINT", "DECISION_PRINT", "CONTROL_PRINT", "CONTROL_PRINT"}
	for index, check := range wants {
		if got := wgslUintConstant(t, check.source, names[index]); got != check.want {
			t.Errorf("%s = %d, want %d", check.name, got, check.want)
		}
	}
	decisionWords := map[string]uint32{
		"DECISION_DIAGNOSTIC": uint32(gpuFinderDecisionDiagnostic),
		"DECISION_PASS_INPUT": uint32(gpuFinderDecisionPassInput),
	}
	for name, want := range decisionWords {
		if got := wgslUintConstant(t, finderDecisionWGSL, name); got != want {
			t.Errorf("finder decision %s = %d, want %d", name, got, want)
		}
	}
	if gpuFinderDecisionPrint+1 != gpuFinderDecisionDiagnostic ||
		gpuFinderDecisionDiagnostic+1 != gpuFinderDecisionPassInput ||
		gpuFinderDecisionPassInput+1 != gpuFinderDecisionWords {
		t.Fatalf("finder decision diagnostics are outside the retained record")
	}
}

func TestGPUPrimaryPrintOffsetControlMatchesResidentSearch(t *testing.T) {
	if gpuFinderGeometryIndirectWords != 12 ||
		gpuFinderGeometryOffsetSelectIndirectOffset != 9*4 {
		t.Fatalf("finder geometry does not reserve both print-offset dispatches")
	}
	checks := []struct {
		name   string
		source string
		want   uint32
	}{
		{"OFFSET_SCORE_SLOTS", finderGeometryWGSL, gpuChannelOffsetSlots},
		{"CANDIDATE_SIDE", channelOffsetSelectWGSL, gpuChannelOffsetSteps},
		{"NOMINAL", channelOffsetSelectWGSL, uint32(len(channelOffsetGrid) / 2 * (len(channelOffsetGrid) + 1))},
	}
	for _, check := range checks {
		if got := wgslUintConstant(t, check.source, check.name); got != check.want {
			t.Errorf("%s = %d, want %d", check.name, got, check.want)
		}
	}
}
