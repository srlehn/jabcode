//go:build !js

package detect

import (
	"fmt"
	"strings"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/ldpccatalog"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

// gpuShaderOverrideValues holds the values Go owns that shaders declare as
// `override NAME: u32;` or `f32;` without a default: symbol geometry, the
// message code bounds, the metadata parameter layout's host-side bounds, the
// catalog layout, the result record's header, the LDPC evidence words, the
// finder list bound and corner sources, the samplers' boundary margin and the
// admission thresholds. Each shader names what it reads, and a value it
// declares but Go does not supply fails the kernel's creation by name.
var gpuShaderOverrideValues = func() map[string]float64 {
	values := make(map[string]float64)
	for _, value := range []struct {
		name  string
		value int
	}{
		{"SIDE_BASE", spec.SideBase},
		{"SIDE_STEP", spec.SideStep},
		{"MIN_SIDE_VERSION", spec.MinSideVersion},
		{"MAX_SIDE_VERSION", spec.MaxSideVersion},
		{"MIN_SIDE", spec.MinSideSize},
		{"MAX_SIDE", spec.MaxSideSize},
		{"MAX_PAYLOAD_BITS", spec.MaxCodewordBits},
		{"FIRST_ALIGNMENT_VERSION", tables.FirstAlignmentVersion},

		{"ERROR_CORRECTION_BITS", spec.ErrorCorrectionBits},
		{"MIN_COL_WEIGHT", ldpccatalog.MinColWeight},
		{"MIN_ROW_WEIGHT", ldpccatalog.MinRowWeight},
		{"SUB_BLOCK_LIMIT", ecc.SubBlockLimit},
		{"MAX_BLOCKS", gpuLDPCMaxBlocks},
		{"LDPC_PARAM_NO_REPAIR", gpuLDPCParamNoRepair},
		{"BSI_MAX_ROW_WEIGHT", spec.BSIMaxRowWeight},

		{"METADATA_AP_POS_SLOTS", len(tables.APPos[0])},
		{"METADATA_PARAM_MAX_ROW_WEIGHT", gpuMetadataParamMaxRowWeight},
		{"METADATA_PARAM_NO_REPAIR", gpuMetadataParamNoRepair},
		{"METADATA_REPAIR_PARTS", gpuMetadataRepairParts},
		{"METADATA_REPAIR_COLOR_SLOTS", gpuMetadataRepairColorSlots},
		{"METADATA_PARAM_WORDS", gpuMetadataParamWords},
		{"METADATA_STATIC_AP_NUM_BASE", gpuMetadataStaticAPNumBase},
		{"METADATA_STATIC_AP_POS_BASE", gpuMetadataStaticAPPosBase},

		{"CATALOG_MAGIC", ldpccatalog.Magic},
		{"CATALOG_FORMAT", ldpccatalog.FormatMajor},
		{"CATALOG_HEADER_WORDS", ldpccatalog.HeaderWords},
		{"CATALOG_PREFIX_WORDS", ldpccatalog.PrefixWords},
		{"CATALOG_GENERATORS", ldpccatalog.Generators},
		{"PIVOT_BITS", ldpccatalog.PivotBits},
		{"PIVOT_NONE", ldpccatalog.PivotNone},

		{"RESULT_MAGIC", gpuPrimaryResultMagic},
		{"RESULT_VERSION", gpuPrimaryResultVersion},
		{"RESULT_HEADER_WORDS", gpuPrimaryResultHeaderWords},
		{"RESULT_PALETTE_WORDS", gpuPrimaryResultPaletteWords},
		{"RESULT_PAYLOAD", gpuPrimaryResultPayload},
		{"RESULT_DESCRIPTOR", gpuPrimaryResultDescriptor},
		{"RESULT_DESCRIPTOR_WORDS", gpuPrimaryResultDescriptorWords},

		{"EVIDENCE_INITIAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceInitial},
		{"EVIDENCE_HARD_RESIDUAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceHardResidual},
		{"EVIDENCE_CORRECTIONS", gpuLDPCEvidenceBase + gpuLDPCEvidenceCorrections},
		{"EVIDENCE_SOFT_USED", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftUsed},
		{"EVIDENCE_SOFT_RESIDUAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftResidual},
		{"EVIDENCE_SOFT_ITERATIONS", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftIterations},

		{"MAX_FINDER_PATTERNS", maxFinderPatterns},
		{"SOURCE_FOUND", int(CornerFound)},
		{"SOURCE_CONSTRUCTED", int(CornerConstructed)},
		{"SOURCE_POOLED", int(CornerPooled)},
		{"SOURCE_SOUGHT", int(CornerSought)},

		{"ADMIT_MIN_CHECKED_PATTERNS", core.AdmitMinCheckedPatterns},
		{"ADMIT_FIXED_AGREEMENT_NUMERATOR", core.AdmitFixedAgreementNumerator},
		{"ADMIT_FIXED_AGREEMENT_DENOMINATOR", core.AdmitFixedAgreementDenominator},
		{"PART2_RANDOM_SHARE", core.PartIIRandomShare},
	} {
		values[value.name] = float64(value.value)
	}
	values["PIXEL_SNAP"] = pixelSnap
	values["ADMIT_MAX_PALETTE_RATIO"] = core.AdmitMaxPaletteRatio
	values["ADMIT_MIN_PALETTE_SEPARATION"] = core.AdmitMinPaletteSeparation
	return values
}()

// gpuShaderPrelude declares, for every compiled shader, the values Go owns
// that WGSL does not accept as overrides, because the shaders read them in
// const declarations, private array sizes or switch cases: the LDPC row and
// column bounds and the metadata and payload parameter and record layouts.
// A shader uses these names and never declares them, so a stale copy fails as
// a redeclaration instead of reading the wrong word.
var gpuShaderPrelude = func() string {
	var prelude strings.Builder
	for _, constant := range []struct {
		name  string
		value int
	}{
		{"MAX_ROW_WEIGHT", ldpccatalog.MaxRowWeight},
		{"MAX_COLUMN_DEGREE", gpuLDPCSoftMaxColumnDegree},
		{"MAX_SUB", gpuLDPCMaxSub},
		{"LDPC_ROW_SET_WORDS", gpuLDPCRowWords},

		{"METADATA_PARAM_PLACEMENT", gpuMetadataParamPlacement},
		{"METADATA_PARAM_PAYLOAD_AP_NUM_X", gpuMetadataParamPayloadAPNumX},
		{"METADATA_PARAM_PAYLOAD_AP_NUM_Y", gpuMetadataParamPayloadAPNumY},
		{"METADATA_PARAM_PAYLOAD_AP_POS_X", gpuMetadataParamPayloadAPPosX},
		{"METADATA_PARAM_PAYLOAD_AP_POS_Y", gpuMetadataParamPayloadAPPosY},
		{"METADATA_PARAM_PROFILE", gpuMetadataParamProfile},
		{"METADATA_PARAM_PART2_WORDS", gpuMetadataParamPart2Words},

		{"METADATA_RECORD_STATUS", gpuMetadataRecordStatus},
		{"METADATA_RECORD_MODULES", gpuMetadataRecordModules},
		{"METADATA_RECORD_WALK_X", gpuMetadataRecordWalkX},
		{"METADATA_RECORD_WALK_Y", gpuMetadataRecordWalkY},
		{"METADATA_RECORD_NC", gpuMetadataRecordNC},
		{"METADATA_RECORD_COLORS", gpuMetadataRecordColors},
		{"METADATA_RECORD_VERSION_X", gpuMetadataRecordVersionX},
		{"METADATA_RECORD_VERSION_Y", gpuMetadataRecordVersionY},
		{"METADATA_RECORD_ECL_X", gpuMetadataRecordECLX},
		{"METADATA_RECORD_ECL_Y", gpuMetadataRecordECLY},
		{"METADATA_RECORD_MASK", gpuMetadataRecordMask},
		{"METADATA_RECORD_FLAGS", gpuMetadataRecordFlags},
		{"METADATA_RECORD_SYNDROME_1", gpuMetadataRecordSyndrome1},
		{"METADATA_RECORD_SYNDROME_2", gpuMetadataRecordSyndrome2},
		{"METADATA_RECORD_PART1_INITIAL", gpuMetadataRecordPart1Initial},
		{"METADATA_RECORD_PART1_CORRECTIONS", gpuMetadataRecordPart1Corrections},
		{"METADATA_RECORD_PALETTE", gpuMetadataRecordPalette},
		{"METADATA_RECORD_NORMALIZED", gpuMetadataRecordNormalized},
		{"METADATA_RECORD_THRESHOLDS", gpuMetadataRecordThresholds},
		{"METADATA_RECORD_PART2_INITIAL", gpuMetadataRecordPart2Initial},
		{"METADATA_RECORD_PART2_CORRECTIONS", gpuMetadataRecordPart2Corrections},
		{"METADATA_RECORD_SYNDROME_3", gpuMetadataRecordPart3Syndrome},
		{"METADATA_RECORD_PART3_INITIAL", gpuMetadataRecordPart3Initial},
		{"METADATA_RECORD_PART3_CORRECTIONS", gpuMetadataRecordPart3Corrections},
		{"METADATA_RECORD_DOCKED_POSITION", gpuMetadataRecordDockedPosition},
		{"METADATA_RECORD_PART3_GROSS", gpuMetadataRecordPart3Gross},
		{"METADATA_RECORD_PENDING_VALUE", gpuMetadataRecordPendingValue},
		{"METADATA_RECORD_PENDING_BITS", gpuMetadataRecordPendingBits},
		{"METADATA_RECORD_WORDS", gpuMetadataRecordWords},

		{"PAYLOAD_PARAM_SIDE_X", gpuPayloadParamSideX},
		{"PAYLOAD_PARAM_SIDE_Y", gpuPayloadParamSideY},
		{"PAYLOAD_PARAM_META_MODULES", gpuPayloadParamMeta},
		{"PAYLOAD_PARAM_COLOR_NUMBER", gpuPayloadParamColors},
		{"PAYLOAD_PARAM_BITS_PER_MODULE", gpuPayloadParamBits},
		{"PAYLOAD_PARAM_MASK_TYPE", gpuPayloadParamMask},
		{"PAYLOAD_PARAM_AP_NUM_X", gpuPayloadParamAPNumX},
		{"PAYLOAD_PARAM_AP_NUM_Y", gpuPayloadParamAPNumY},
		{"PAYLOAD_PARAM_GROSS_BITS", gpuPayloadParamGrossBits},
		{"PAYLOAD_PARAM_GENERATOR", gpuPayloadParamGenerator},
		{"PAYLOAD_PARAM_PALETTE_COPIES", gpuPayloadParamCopies},
		{"PAYLOAD_PARAM_SYMBOL_TYPE", gpuPayloadParamSymbolType},
		{"PAYLOAD_PARAM_AP_POS_X", gpuPayloadParamAPPosX},
		{"PAYLOAD_PARAM_AP_POS_Y", gpuPayloadParamAPPosY},
		{"PAYLOAD_PARAM_PALETTE_THRESHOLDS", gpuPayloadParamThresholds},
		{"PAYLOAD_PARAM_PALETTE_EXTREMES", gpuPayloadParamExtremes},
		{"PAYLOAD_PARAM_NORMALIZED_PALETTE", gpuPayloadParamPalette},
		{"PAYLOAD_PARAM_PALETTE_BYTES", gpuPayloadParamPaletteBytes},
		{"PAYLOAD_PARAM_ADMISSION", gpuPayloadParamAdmission},
		{"PAYLOAD_PARAM_DATA_MODULES", gpuPayloadParamDataModules},
		{"PAYLOAD_PARAM_NET_BITS", gpuPayloadParamNetBits},
		{"PAYLOAD_PARAM_WC", gpuPayloadParamWC},
		{"PAYLOAD_PARAM_WR", gpuPayloadParamWR},
		{"PAYLOAD_PARAM_PALETTE_SEPARATION", gpuPayloadParamPaletteSeparation},
		{"PAYLOAD_PARAM_PALETTE_DISAGREEMENT", gpuPayloadParamPaletteDisagreement},
		{"PAYLOAD_PARAM_FIXED_AGREEMENTS", gpuPayloadParamFixedAgreements},
		{"PAYLOAD_PARAM_FIXED_CHECKS", gpuPayloadParamFixedChecks},
		{"PAYLOAD_PARAM_EVIDENCE_FLAGS", gpuPayloadParamEvidenceFlags},
		{"PAYLOAD_PARAM_LAYOUT", gpuPayloadParamLayout},
		{"PAYLOAD_PARAM_WORDS", gpuPayloadParamWords},

		{"RESULT_WORDS", gpuPrimaryResultWords},
	} {
		fmt.Fprintf(&prelude, "const %s: u32 = %du;\n", constant.name, constant.value)
	}
	return prelude.String()
}()

// gpuShaderSource is a shader as the kernel set compiles it: the prelude after
// any leading enable directive, which WGSL requires before every declaration.
func gpuShaderSource(source string) string {
	if body, ok := strings.CutPrefix(source, enableSubgroupsWGSL); ok {
		return enableSubgroupsWGSL + gpuShaderPrelude + body
	}
	return gpuShaderPrelude + source
}

// gpuShaderOverrides returns the value of every override the source declares
// that Go owns. A name it declares that Go does not own gets no value, so its
// kernel fails to compile naming it.
func gpuShaderOverrides(source string) map[string]float64 {
	var overrides map[string]float64
	for line := range strings.Lines(source) {
		declaration, ok := strings.CutPrefix(strings.TrimSpace(line), "override ")
		if !ok {
			continue
		}
		name, _, _ := strings.Cut(declaration, ":")
		name = strings.TrimSpace(name)
		value, ok := gpuShaderOverrideValues[name]
		if !ok {
			continue
		}
		if overrides == nil {
			overrides = make(map[string]float64)
		}
		overrides[name] = value
	}
	return overrides
}
