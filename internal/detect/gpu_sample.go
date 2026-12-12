//go:build !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/spec"
)

//go:embed shaders/sample_symbol.wgsl
var sampleSymbolWGSL string

// gpuSampleSource gives a module sampler shader the host sampler's boundary
// margin, so both sides truncate a warped position to the same pixel.
func gpuSampleSource(source string) string {
	return fmt.Sprintf("const PIXEL_SNAP: f32 = %v;\n", pixelSnap) + source
}

// gpuSampleMaxSide bounds the module grid the resident sampler can hold. It is
// the largest legal side, so one allocation covers every symbol the decoder
// will ever be asked to sample.
const gpuSampleMaxSide = spec.MaxSideSize

// Parameter word indices, matching sample_symbol.wgsl.
const (
	gpuSampleParamWidth      = 0
	gpuSampleParamHeight     = 1
	gpuSampleParamSideX      = 2
	gpuSampleParamSideY      = 3
	gpuSampleParamRegime     = 4
	gpuSampleParamKX         = 5
	gpuSampleParamKY         = 6
	gpuSampleParamUseDelta   = 7
	gpuSampleParamTransform  = 8
	gpuSampleParamDelta      = 17
	gpuSampleParamDestX      = 23
	gpuSampleParamDestY      = 24
	gpuSampleParamDestWidth  = 25
	gpuSampleParamDestHeight = 26
	// Metadata reuses the completed sampler control after the grid dispatch.
	// Keeping the wire profile in its spare tail word lets the device build the
	// metadata table without another command-buffer upload.
	gpuSampleParamMetadataProfile = 27
	gpuSampleParamWords           = 28

	gpuSampleRegimeCentre    = 0
	gpuSampleRegimeFootprint = 1
)

// gpuSampleResultWords is the module grid in words, after the reserved word
// every consumer of the buffer addresses modules from.
const gpuSampleResultWords = 1 + gpuSampleMaxSide*gpuSampleMaxSide

// initializeSampler allocates the module grid and compiles the sampler. It runs
// with the rest of the resident stage set rather than on first sample, so the
// compile lands in warm-up where there is idle time for it instead of on the
// decode call.
func (resident *gpuResidentBinarizer) initializeSampler() error {
	var err error
	resident.sampleResult, err = resident.device.NewBuffer(gpuSampleResultWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU module grid: %w", err)
	}
	resident.sampleParams, err = resident.device.NewBuffer(gpuSampleParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU sampler parameters: %w", err)
	}
	resident.sampleKernel, err = resident.kernels.sampleSymbol()
	if err != nil {
		return err
	}
	resident.sampleBindings, err = resident.sampleKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.sampleResult),
		vulki.BindBuffer(2, resident.sampleParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU symbol sampler: %w", err)
	}
	return nil
}
