//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// SampleSymbol samples one symbol's module grid from the resident balanced
// image and downloads it, leaving the same grid resident for the metadata and
// payload stages. It returns nil, nil when a module maps too far outside the
// image, the host sampler's own refusal.
func (resident *gpuResidentBinarizer) SampleSymbol(
	width, height int,
	pt core.Perspective,
	side image.Point,
	delta [3]core.PointF,
) (*core.Bitmap, error) {
	return resident.sampleBlocks(width, height, side, []AlignmentBlock{{Transform: pt, Size: side}}, delta)
}

// SampleBlocks assembles an alignment resample from its blocks, in the order
// given, since a later, tighter block is the one whose modules survive.
func (resident *gpuResidentBinarizer) SampleBlocks(
	width, height int,
	side image.Point,
	blocks []AlignmentBlock,
) (*core.Bitmap, error) {
	return resident.sampleBlocks(width, height, side, blocks, [3]core.PointF{})
}

func (resident *gpuResidentBinarizer) sampleBlocks(
	width, height int,
	side image.Point,
	blocks []AlignmentBlock,
	delta [3]core.PointF,
) (*core.Bitmap, error) {
	if side.X <= 0 || side.Y <= 0 || side.X > gpuSampleMaxSide || side.Y > gpuSampleMaxSide {
		return nil, fmt.Errorf("GPU sampler side %v is out of range", side)
	}
	for _, block := range blocks {
		if !sampleGridFits(block.Transform, block.Size, width, height) {
			return nil, nil
		}
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, err
	}
	defer recorder.Close()
	modules := side.X * side.Y
	// The reserved first word admits the grid until a sampling lane clears it.
	if err := recorder.Fill(resident.sampleResult, 0, uint64((1+modules)*4), 0); err != nil {
		return nil, err
	}
	if err := recorder.Fill(resident.sampleResult, 0, 4, 1); err != nil {
		return nil, err
	}
	if err := recorder.Barrier(resident.sampleResult); err != nil {
		return nil, err
	}
	for _, block := range blocks {
		params := gpuSampleParams(width, height, block, side, delta)
		if err := recordGPUUpdate(
			recorder, "upload.sample_params", resident.sampleParams, 0, params[:],
		); err != nil {
			return nil, err
		}
		if err := recorder.Barrier(resident.sampleParams); err != nil {
			return nil, err
		}
		if err := recorder.Dispatch(resident.sampleKernel, resident.sampleBindings, vulki.Workgroups{
			X: uint32((block.Size.X*block.Size.Y + 63) / 64), Y: 1, Z: 1,
		}); err != nil {
			return nil, err
		}
		if err := recorder.Barrier(resident.sampleResult); err != nil {
			return nil, err
		}
	}
	result := make([]byte, (1+modules)*4)
	if err := recorder.Download(resident.sampleResult, 0, result); err != nil {
		return nil, err
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, err
	}
	return &core.Bitmap{Width: side.X, Height: side.Y, Channels: 4, Pix: result[4:]}, nil
}

// sampleGridFits is the host sampler's accept rule: a centre one pixel outside
// clamps to the edge and anything further out abandons the whole grid.
func sampleGridFits(pt core.Perspective, side image.Point, width, height int) bool {
	for y := range side.Y {
		for x := range side.X {
			p := pt.Warp(core.Pt(float64(x)+0.5, float64(y)+0.5))
			mx, my := pixelOf(p.X), pixelOf(p.Y)
			if mx < -1 || mx > width || my < -1 || my > height {
				return false
			}
		}
	}
	return true
}

func gpuSampleParams(
	width, height int,
	block AlignmentBlock,
	side image.Point,
	delta [3]core.PointF,
) [gpuSampleParamWords * 4]byte {
	var params [gpuSampleParamWords * 4]byte
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(params[index*4:], value)
	}
	putFloat := func(index int, value float64) {
		put(index, math.Float32bits(float32(value)))
	}
	pt := block.Transform
	put(gpuSampleParamWidth, uint32(width))
	put(gpuSampleParamHeight, uint32(height))
	put(gpuSampleParamSideX, uint32(block.Size.X))
	put(gpuSampleParamSideY, uint32(block.Size.Y))
	put(gpuSampleParamDestX, uint32(block.Origin.X))
	put(gpuSampleParamDestY, uint32(block.Origin.Y))
	put(gpuSampleParamDestWidth, uint32(side.X))
	put(gpuSampleParamDestHeight, uint32(side.Y))

	modW, modH := moduleExtent(pt, block.Size)
	if min(modW, modH) < legacySampleBelowPx {
		put(gpuSampleParamRegime, gpuSampleRegimeCentre)
	} else {
		put(gpuSampleParamRegime, gpuSampleRegimeFootprint)
		kx, ky := sampleGridSize(modW, modH)
		put(gpuSampleParamKX, uint32(kx))
		put(gpuSampleParamKY, uint32(ky))
	}
	if delta != ([3]core.PointF{}) {
		put(gpuSampleParamUseDelta, 1)
	}
	for i, coefficient := range pt.Coefficients() {
		putFloat(gpuSampleParamTransform+i, coefficient)
	}
	for i, d := range delta {
		putFloat(gpuSampleParamDelta+i*2, d.X)
		putFloat(gpuSampleParamDelta+i*2+1, d.Y)
	}
	return params
}

// LocalModuleCounts walks the four finder-to-finder edges of a quad the caller
// states as a published finder decision, and returns their module counts in
// SideEdges order. The frame extent is the last Binarize call's.
func (resident *gpuResidentBinarizer) LocalModuleCounts(fps []FinderPattern) ([4]int, error) {
	var counts [4]int
	if err := resident.ensureFinderGeometryLocked(); err != nil {
		return counts, err
	}
	decision := make([]byte, gpuFinderDecisionWords*4)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(decision[index*4:], value)
	}
	put(gpuFinderDecisionHave, 1)
	for slot, fp := range fps[:4] {
		base := gpuFinderDecisionPatterns + slot*gpuFinderFoldPatternWords
		put(base+2, math.Float32bits(float32(fp.Center.X)))
		put(base+3, math.Float32bits(float32(fp.Center.Y)))
		put(base+4, math.Float32bits(float32(fp.ModuleSize)))
	}
	if err := resident.finderDecision.Upload(decision); err != nil {
		return counts, err
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return counts, err
	}
	defer recorder.Close()
	if err := recorder.Dispatch(
		resident.moduleCountResidentKernel, resident.moduleCountResidentBindings,
		vulki.Workgroups{X: gpuModuleCountEdges, Y: 1, Z: 1},
	); err != nil {
		return counts, err
	}
	if err := recorder.Barrier(resident.moduleCountResult); err != nil {
		return counts, err
	}
	result := make([]byte, gpuModuleCountResultWords*4)
	if err := recorder.Download(resident.moduleCountResult, 0, result); err != nil {
		return counts, err
	}
	if err := submitAndWait(recorder); err != nil {
		return counts, err
	}
	for i := range counts {
		counts[i] = int(int32(binary.LittleEndian.Uint32(result[i*4:])))
	}
	return counts, nil
}

// SearchChannelOffsets scores every candidate plane displacement and returns
// the offsets the host's selection makes of the scores, with the scores. A
// symbol too small for the search has neither.
func (resident *gpuResidentBinarizer) SearchChannelOffsets(
	width, height int,
	pt core.Perspective,
	side image.Point,
) ([3]core.PointF, []float64, error) {
	var delta [3]core.PointF
	modW, modH := moduleExtent(pt, side)
	if min(modW, modH) < legacySampleBelowPx || ((side.X+1)/2)*((side.Y+1)/2) < 16 {
		return delta, nil, nil
	}
	var params [gpuChannelOffsetParamWords * 4]byte
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(params[index*4:], value)
	}
	putFloat := func(index int, value float64) {
		put(index, math.Float32bits(float32(value)))
	}
	put(gpuChannelOffsetParamWidth, uint32(width))
	put(gpuChannelOffsetParamHeight, uint32(height))
	put(gpuChannelOffsetParamSideX, uint32(side.X))
	put(gpuChannelOffsetParamSideY, uint32(side.Y))
	put(gpuChannelOffsetParamCandidates, uint32(len(channelOffsetGrid)*len(channelOffsetGrid)))
	putFloat(gpuChannelOffsetParamModW, modW)
	putFloat(gpuChannelOffsetParamModH, modH)
	putFloat(gpuChannelOffsetParamMinRange, minBimodalRange)
	for i, coefficient := range pt.Coefficients() {
		putFloat(gpuChannelOffsetParamTransform+i, coefficient)
	}
	for i, fraction := range channelOffsetGrid {
		putFloat(gpuChannelOffsetParamGrid+i, fraction)
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return delta, nil, err
	}
	defer recorder.Close()
	if err := recordGPUUpdate(
		recorder, "upload.channel_offset_params", resident.offsetParams, 0, params[:],
	); err != nil {
		return delta, nil, err
	}
	if err := recorder.Barrier(resident.offsetParams); err != nil {
		return delta, nil, err
	}
	if err := recorder.Dispatch(
		resident.offsetKernel, resident.offsetBindings,
		vulki.Workgroups{X: uint32(gpuChannelOffsetSlots), Y: 1, Z: 1},
	); err != nil {
		return delta, nil, err
	}
	if err := recorder.Barrier(resident.offsetScores); err != nil {
		return delta, nil, err
	}
	scores := make([]byte, gpuChannelOffsetSlots*4)
	if err := recorder.Download(resident.offsetScores, 0, scores); err != nil {
		return delta, nil, err
	}
	if err := submitAndWait(recorder); err != nil {
		return delta, nil, err
	}
	table := make([]float64, gpuChannelOffsetSlots)
	for slot := range table {
		table[slot] = float64(math.Float32frombits(binary.LittleEndian.Uint32(scores[slot*4:])))
	}
	return pickChannelOffsets(func(c, candidate, parity int) float64 {
		return table[channelOffsetSlot(c, candidate, parity)]
	}, modW, modH), table, nil
}

// WalkMetadata interprets the metadata strip of the grid SampleSymbol left
// resident and downloads the whole record, derived palette included.
func (resident *gpuResidentBinarizer) WalkMetadata(
	side image.Point,
	variant wire.Variant,
) (gpuMetadataWalk, error) {
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return gpuMetadataWalk{}, err
	}
	defer recorder.Close()
	if err := resident.recordMetadataWalk(recorder, variant); err != nil {
		return gpuMetadataWalk{}, err
	}
	record := make([]byte, gpuMetadataRecordWords*4)
	if err := recorder.Download(resident.metadataRecord, 0, record); err != nil {
		return gpuMetadataWalk{}, err
	}
	if err := submitAndWait(recorder); err != nil {
		return gpuMetadataWalk{}, err
	}
	resident.metadataRowsReady = true
	return gpuMetadataResult(record, variant, side)
}

func (resident *gpuResidentBinarizer) recordMetadataWalk(
	recorder *vulki.Recorder,
	variant wire.Variant,
) error {
	if err := resident.recordMetadataRows(recorder); err != nil {
		return err
	}
	return resident.recordMetadataWalkReady(recorder, variant, 0, false, false, nil)
}

// DecodePrimary decodes the grid SampleSymbol left resident, metadata through
// corrected payload, and hands the packed result to the host parser the batch
// uses.
func (resident *gpuResidentBinarizer) DecodePrimary(
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
) (ret int, handled bool, err error) {
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return core.Failure, false, err
	}
	defer recorder.Close()
	if err := resident.recordMetadataWalk(recorder, symbol.WireVariant); err != nil {
		return core.Failure, false, err
	}
	if err := resident.recordPayloadCorrection(recorder, nil, true); err != nil {
		return core.Failure, false, err
	}
	// One palette length and one bit length bound every mode at this side.
	netBits := min(matrix.Width*matrix.Height*spec.MaxBitsPerModule, gpuPayloadMaxBits)
	out := make([]byte, (gpuPrimaryResultPayload+(netBits+31)/32)*4)
	if err := recorder.Download(resident.primaryResult, 0, out); err != nil {
		return core.Failure, false, err
	}
	if err := submitAndWait(recorder); err != nil {
		return core.Failure, false, err
	}
	resident.permutationCacheDirty = false
	resident.ldpcMatrixCacheDirty = false
	resident.metadataRowsReady = true

	walk, err := gpuPrimaryMetadataResult(out)
	if err != nil {
		return core.Failure, false, err
	}
	if walk.Unsupported {
		return core.Failure, false, fmt.Errorf("GPU primary decode does not cover %d colours", walk.Colors)
	}
	bits, ok := gpuPrimaryResultWord(out, gpuPrimaryResultNetBits)
	if !ok || bits > gpuPayloadMaxBits {
		return core.Failure, false, fmt.Errorf("GPU primary result payload length is invalid")
	}
	result := core.PrimaryDeviceResult{Metadata: gpuPrimaryMetadata(walk)}
	if result.Payload, result.PayloadOK, err = gpuPrimaryPayloadResult(out, int(bits)); err != nil {
		return core.Failure, false, err
	}
	if result.Evidence, err = gpuPrimaryEvidenceResult(out, walk); err != nil {
		return core.Failure, false, err
	}
	ret, handled = decode.DecodePrimaryResult(result, matrix, symbol)
	return ret, handled, nil
}
