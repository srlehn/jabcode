//go:build !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"
)

//go:embed shaders/channel_offsets.wgsl
var channelOffsetsWGSL string

//go:embed shaders/channel_offset_select.wgsl
var channelOffsetSelectWGSL string

// Parameter word indices, matching channel_offsets.wgsl.
const (
	gpuChannelOffsetParamWidth      = 0
	gpuChannelOffsetParamHeight     = 1
	gpuChannelOffsetParamSideX      = 2
	gpuChannelOffsetParamSideY      = 3
	gpuChannelOffsetParamCandidates = 4
	gpuChannelOffsetParamModW       = 5
	gpuChannelOffsetParamModH       = 6
	gpuChannelOffsetParamMinRange   = 7
	gpuChannelOffsetParamTransform  = 8
	gpuChannelOffsetParamGrid       = 17
	gpuChannelOffsetParamWords      = gpuChannelOffsetParamGrid + 16

	// Three channels and two interleaved module halves per candidate offset.
	gpuChannelOffsetSlotsPerCandidate = 6
)

// gpuChannelOffsetSteps is the candidate grid's length per axis, as a constant
// so the route context's byte accounting can name this stage's buffers. The
// host grid stays its definition; this stops compiling if the two diverge.
const gpuChannelOffsetSteps = 9

var _ [len(channelOffsetGrid) - gpuChannelOffsetSteps]struct{}

// gpuChannelOffsetSlots is the score table's length: one score per candidate
// offset per channel per parity.
const gpuChannelOffsetSlots = gpuChannelOffsetSteps * gpuChannelOffsetSteps *
	gpuChannelOffsetSlotsPerCandidate

// initializeChannelOffsets allocates the score table and compiles the search,
// with the rest of the resident stages so the compile lands in warm-up. Only a
// print-level detection ever dispatches it.
func (resident *gpuResidentBinarizer) initializeChannelOffsets() error {
	var err error
	resident.offsetScores, err = resident.device.NewBuffer(uint64(gpuChannelOffsetSlots) * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU channel-offset scores: %w", err)
	}
	resident.offsetParams, err = resident.device.NewBuffer(gpuChannelOffsetParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU channel-offset parameters: %w", err)
	}
	resident.offsetKernel, err = resident.kernels.channelOffsets()
	if err != nil {
		return err
	}
	resident.offsetBindings, err = resident.offsetKernel.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, resident.offsetScores),
		vulki.BindBuffer(2, resident.offsetParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU channel-offset search: %w", err)
	}
	resident.offsetSelectKernel, err = resident.kernels.channelOffsetSelect()
	if err != nil {
		return err
	}
	resident.offsetSelectBindings, err = resident.offsetSelectKernel.NewBindings(
		vulki.BindBuffer(0, resident.offsetScores),
		vulki.BindBuffer(1, resident.offsetParams),
		vulki.BindBuffer(2, resident.sampleParams),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU channel-offset selection: %w", err)
	}
	return nil
}
