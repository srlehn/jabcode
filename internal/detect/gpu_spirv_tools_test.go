//go:build !js

package detect

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/srlehn/vulki"
	"github.com/srlehn/vulki/shader"
)

// TestGPUShaderFilesLeavePreludeNamesToGo holds every shader file, fragments
// included, to the values Go owns, whether or not a compile test assembles
// it: none declares a name the prelude supplies, with or without a type, each
// declares every override value it reads, and every override is one Go owns
// and has no default, which would be a second copy of the value that could
// go stale.
func TestGPUShaderFilesLeavePreludeNamesToGo(t *testing.T) {
	supplied := map[string]bool{}
	for _, match := range regexp.MustCompile(`const (\w+):`).FindAllStringSubmatch(gpuShaderPrelude, -1) {
		supplied[match[1]] = true
	}
	files, err := os.ReadDir("shaders")
	if err != nil {
		t.Fatal(err)
	}
	// Every declaration ends at a semicolon, also one in a for header, so the
	// rest of it holds the type and the initializer when there are any.
	declaration := regexp.MustCompile(`\b(const|override|let|var(?:<[^>]*>)?)\s+(\w+)([^;]*)`)
	comment := regexp.MustCompile(`//[^\n]*`)
	for _, file := range files {
		source, err := os.ReadFile(filepath.Join("shaders", file.Name()))
		if err != nil {
			t.Fatal(err)
		}
		code := comment.ReplaceAllString(string(source), "")
		declared := map[string]bool{}
		for _, match := range declaration.FindAllStringSubmatch(code, -1) {
			keyword, name, initialized := match[1], match[2], strings.Contains(match[3], "=")
			if supplied[name] {
				t.Errorf("%s declares %s, which the prelude supplies", file.Name(), name)
			}
			_, owned := gpuShaderOverrideValues[name]
			if keyword == "override" {
				if initialized {
					t.Errorf("%s gives override %s a default", file.Name(), name)
				}
				if !owned {
					t.Errorf("%s declares override %s, which Go has no value for", file.Name(), name)
				}
			} else if owned {
				t.Errorf("%s declares %s, a value Go owns, other than as an override", file.Name(), name)
			}
			if owned {
				declared[name] = true
			}
		}
		for name := range gpuShaderOverrideValues {
			used := regexp.MustCompile(`\b` + name + `\b`).MatchString(code)
			if used && !declared[name] {
				t.Errorf("%s reads %s without declaring it as an override", file.Name(), name)
			}
		}
	}
}

// TestGPUKernelWithoutAnOverrideValueFailsNamingIt creates the symbol sampler
// through the kernel set with its PIXEL_SNAP override renamed to one Go has no
// value for, as a value Go stopped supplying would leave it, and requires the
// creation to fail with the missing-value error naming that override.
func TestGPUKernelWithoutAnOverrideValueFailsNamingIt(t *testing.T) {
	const missing = "PIXEL_SNAP_UNSUPPLIED"
	source := samplePixelWGSL + sampleSymbolWGSL
	renamed := regexp.MustCompile(`\bPIXEL_SNAP\b`).ReplaceAllString(source, missing)
	if renamed == source || !strings.Contains(renamed, "override "+missing+":") {
		t.Fatal("the symbol sampler declares no PIXEL_SNAP override")
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		_ = kernels.Close()
		_ = device.Close()
	})
	_, err = kernels.kernel("symbol sampler without "+missing, renamed, gpuKernelLayoutInOutParams)
	var compileErr *shader.CompileError
	if !errors.Is(err, shader.ErrOverrideMissingValue) || !errors.As(err, &compileErr) || compileErr.Key != missing {
		t.Fatalf("create kernel without %s: %v, want %v naming it", missing, err, shader.ErrOverrideMissingValue)
	}
}

// TestGPUShadersPassSPIRVValidation compiles each kernel source as the kernel
// set does, prelude included, which needs no external tool, and validates the
// SPIR-V where spirv-val is installed.
func TestGPUShadersPassSPIRVValidation(t *testing.T) {
	validator, _ := exec.LookPath("spirv-val")
	shaders := []struct {
		name   string
		source string
	}{
		{name: "binarize_rgb", source: binarizeRGBWGSL},
		{name: "filter_binary", source: filterBinaryWGSL},
		{name: "pack_binary_masks", source: packBinaryMasksWGSL},
		{name: "halve_nrgba", source: halveNRGBAWGSL},
		{name: "diag_overlay_mark", source: diagOverlayMarkWGSL},
		{name: "diag_overlay_resolve", source: diagOverlayResolveWGSL},
		{name: "diag_threshold_composite", source: diagThresholdCompositeWGSL},
		{name: "diag_picture", source: diagPictureWGSL},
		{name: "diag_picture_digest", source: gpuDiagPictureDigestSource()},
		{name: "histogram_rgb", source: histogramRGBWGSL},
		{name: "histogram_bounds", source: histogramBoundsWGSL},
		{name: "balance_rgb", source: balanceRGBWGSL},
		{name: "block_thresholds", source: blockThresholdsWGSL},
		{name: "binarizer_primary_control", source: binarizerPrimaryControlWGSL},
		{name: "finder_average", source: finderAverageWGSL},
		{name: "finder_average_reduce", source: finderAverageReduceWGSL},
		{name: "finder_retry_control", source: finderRetryControlWGSL},
		{name: "finder_candidates", source: finderCandidatesWGSL},
		{name: "finder_decision", source: finderDecisionWGSL},
		// The two scan controls take the region stride from Go, so validate what
		// is actually compiled rather than the embedded body alone.
		{name: "finder_directional_control", source: gpuFinderDirectionalControlSource()},
		{name: "finder_scan_control", source: gpuFinderScanControlSource()},
		{name: "finder_chain_control", source: finderChainControlWGSL},
		{name: "finder_fold_control", source: gpuFinderFoldControlSource()},
		{name: "finder_geometry", source: finderGeometryWGSL},
		{name: "finder_corner", source: finderQuadScoreWGSL + finderCornerWGSL},
		{name: "finder_consensus", source: finderQuadScoreWGSL + finderConsensusWGSL},
		{name: "finder_seek", source: finderSeekWGSL + finderChainMachinesWGSL},
		{name: "finder_chain_current", source: finderChainBindingsWGSL +
			finderChainPreludeWGSL + finderChainMachinesWGSL + finderChainRowWGSL + finderChainCurrentWGSL},
		{name: "sample_symbol", source: samplePixelWGSL + sampleSymbolWGSL},
		{name: "channel_offsets", source: channelOffsetsWGSL},
		{name: "channel_offset_select", source: channelOffsetSelectWGSL},
		{name: "alignment_search", source: alignmentSearchWGSL},
		{name: "alignment_prepare", source: alignmentPrepareSource()},
		{name: "alignment_confirm", source: alignmentConfirmWGSL},
		{name: "alignment_rects", source: alignmentRectsWGSL},
		{name: "alignment_sample", source: samplePixelWGSL + alignmentSampleWGSL},
		{name: "ldpc_hard", source: ldpcHardWGSL},
		{name: "ldpc_soft", source: ldpcSoftWGSL},
		{name: "ldpc_soft_graph", source: ldpcSoftGraphWGSL},
		{name: "ldpc_soft_prepare", source: ldpcSoftPrepareWGSL},
		{name: "ldpc_matrix_regular", source: gpuLDPCMatrixSource(0)},
		{name: "ldpc_matrix_tail", source: gpuLDPCMatrixSource(1)},
		{name: "metadata_params", source: metadataParamsWGSL},
		{name: "metadata_rows", source: metadataRowsHistoricalWGSL + metadataRowsWGSL},
		{name: "metadata_ldpc_control", source: metadataLDPCControlWGSL},
		{name: "metadata_part1", source: metadataPart1WGSL},
		{name: "metadata_palette", source: metadataPaletteWGSL},
		{name: "metadata_finish", source: metadataFinishWGSL},
		{name: "metadata_historical", source: metadataHistoricalWGSL},
		{name: "metadata_payload", source: metadataPayloadWGSL},
		{name: "payload_map", source: payloadMapWGSL},
		{name: "payload_permute", source: payloadPermuteWGSL},
		{name: "primary_result", source: gpuPrimaryResultShaderSource()},
		{name: "payload_bits", source: payloadBitsWGSL},
		{name: "payload_reliability", source: payloadReliabilityWGSL},
		{name: "admission_fixed", source: admissionFixedWGSL},
		{name: "resident_local_module_count", source: residentLocalModuleCountWGSL},
		{name: "pitch_samples", source: pitchSamplesWGSL},
		{name: "pitch_line_sums", source: pitchLineSumsWGSL},
		{name: "pitch_center", source: pitchCenterWGSL},
		{name: "pitch_acf", source: pitchACFWGSL},
		{name: "pitch_schedule", source: pitchScheduleWGSL},
		{name: "descreen_horizontal", source: descreenHorizontalWGSL},
		{name: "descreen_vertical", source: descreenVerticalWGSL},
	}
	if finderChainBSIWGSL != "" {
		shaders = append(shaders, struct {
			name   string
			source string
		}{
			name: "finder_chain_bsi",
			source: finderChainBindingsWGSL + finderChainPreludeWGSL + finderChainMachinesWGSL +
				finderChainRowWGSL + finderChainBSIWGSL,
		})
	}
	if secondaryBSIPrepareWGSL != "" {
		shaders = append(
			shaders,
			struct {
				name   string
				source string
			}{name: "secondary_bsi_prepare", source: gpuSecondaryBSIShaderSource(secondaryBSIPrepareWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_cross", source: gpuSecondaryBSIShaderSource(secondaryBSICrossWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_metadata", source: gpuSecondaryBSIShaderSource(secondaryBSIMetadataWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_far", source: gpuSecondaryBSIShaderSource(secondaryBSIFarWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_finish", source: gpuSecondaryBSIShaderSource(secondaryBSIFinishWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_payload", source: gpuSecondaryBSIShaderSource(secondaryBSIPayloadWGSL)},
			struct {
				name   string
				source string
			}{name: "secondary_bsi_finalize", source: gpuSecondaryBSIShaderSource(secondaryBSIFinalizeWGSL)},
			struct {
				name   string
				source string
			}{name: "historical_compact", source: gpuHistoricalCompactShaderSource(gpuHistoricalCompactWords)},
			struct {
				name   string
				source string
			}{name: "diag_secondary_capture", source: gpuDiagSecondaryShaderSource()},
		)
	}
	for _, shaderSource := range shaders {
		t.Run(shaderSource.name, func(t *testing.T) {
			source := gpuShaderSource(shaderSource.source)
			spirv, err := shader.Compile(source, shader.WithOverrides(gpuShaderOverrides(source)))
			if err != nil {
				t.Fatalf("compile WGSL: %v", err)
			}
			if validator == "" {
				return
			}
			cmd := exec.Command(validator, "--target-env", "vulkan1.1", "-")
			cmd.Stdin = bytes.NewReader(spirv)
			if output, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val: %v\n%s", err, output)
			}
		})
	}
}
