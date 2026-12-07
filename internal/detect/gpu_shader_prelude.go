//go:build !js

package detect

import (
	"fmt"
	"strings"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/ldpccatalog"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

// gpuShaderPrelude declares, for every compiled shader, the values Go owns:
// symbol geometry, the metadata and message code bounds, the metadata
// parameter layout, the catalog layout, the result record's size and format,
// and the LDPC correction buffer layout.
// A shader uses these names and never declares them, so a stale copy fails as
// a redeclaration instead of reading the wrong word.
var gpuShaderPrelude = func() string {
	var prelude strings.Builder
	for _, constant := range []struct {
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
		{"MAX_PALETTE_BYTES", spec.MaxPaletteBytes},
		{"FIRST_ALIGNMENT_VERSION", tables.FirstAlignmentVersion},

		{"ERROR_CORRECTION_BITS", spec.ErrorCorrectionBits},
		{"MIN_COL_WEIGHT", ldpccatalog.MinColWeight},
		{"MIN_ROW_WEIGHT", ldpccatalog.MinRowWeight},
		{"MAX_ROW_WEIGHT", ldpccatalog.MaxRowWeight},
		{"MAX_COLUMN_DEGREE", gpuLDPCSoftMaxColumnDegree},
		{"SUB_BLOCK_LIMIT", ecc.SubBlockLimit},
		{"MAX_SUB", gpuLDPCMaxSub},
		{"MAX_BLOCKS", gpuLDPCMaxBlocks},
		{"LDPC_ROW_SET_WORDS", gpuLDPCRowWords},
		{"BSI_MAX_ROW_WEIGHT", spec.BSIMaxRowWeight},

		{"METADATA_PARAM_MAX_ROW_WEIGHT", gpuMetadataParamMaxRowWeight},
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
		{"RESULT_WORDS", gpuPrimaryResultWords},

		{"EVIDENCE_BASE", gpuLDPCEvidenceBase},
		{"EVIDENCE_INITIAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceInitial},
		{"EVIDENCE_HARD_RESIDUAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceHardResidual},
		{"EVIDENCE_CORRECTIONS", gpuLDPCEvidenceBase + gpuLDPCEvidenceCorrections},
		{"EVIDENCE_SOFT_USED", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftUsed},
		{"EVIDENCE_SOFT_RESIDUAL", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftResidual},
		{"EVIDENCE_SOFT_ITERATIONS", gpuLDPCEvidenceBase + gpuLDPCEvidenceSoftIterations},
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
