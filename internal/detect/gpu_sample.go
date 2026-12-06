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
)

//go:embed shaders/sample_symbol.wgsl
var sampleSymbolWGSL string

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

// gpuSampleRetainSlots is how many displaced samples stay on the device, and it
// is derived from what a route can hold at once rather than chosen.
//
// One physical sample is decoded once per compiled wire variant, so the shared
// sample stays live across the loop; the variant being decoded may resample at
// the metadata version; and the alignment cache may still hold the resample the
// previous variant produced. That is three live grids beside the one being
// sampled. A grid displaced past that is dropped rather than fetched: crossing
// the bus to preserve it would put a transfer nobody asked for into a route
// whose whole contract is one upload and one download.
const gpuSampleRetainSlots = 3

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
	for slot := range resident.sampleRetain {
		resident.sampleRetain[slot], err = resident.device.NewBuffer(gpuSampleResultWords * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate resident GPU retained module grid: %w", err)
		}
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

// SampleSymbol reads the module grid straight off the resident balanced image
// and leaves it there, returning the grid's shape. Nothing a successful device
// read does with the grid happens on the host, so the modules cross only when
// a fallback asks for them through MaterializeGrid.
//
// It returns nil, nil when a module maps too far outside the image, which is
// the host sampler's own failure and not an error.
func (resident *gpuResidentBinarizer) SampleSymbol(
	width, height int,
	pt core.Perspective,
	side image.Point,
	delta [3]core.PointF,
) (*core.Bitmap, error) {
	whole := []AlignmentBlock{{Transform: pt, Size: side}}
	return resident.sampleBlocks(width, height, side, whole, delta)
}

// SampleBlocks assembles a whole alignment resample in the resident grid: every
// block is scattered into its own region there and the assembled grid stays.
// Sampling block by block instead cost one download each and left the assembled
// matrix a host object the payload chain could not recognize.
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
	if resident == nil || resident.closed || resident.sampleBindings == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	if side.X <= 0 || side.Y <= 0 || side.X > gpuSampleMaxSide || side.Y > gpuSampleMaxSide {
		return nil, fmt.Errorf("jabcode: GPU sampler side %dx%d is out of range", side.X, side.Y)
	}
	if len(blocks) == 0 {
		return nil, fmt.Errorf("jabcode: GPU sampler was given no blocks")
	}
	for _, block := range blocks {
		if block.Size.X <= 0 || block.Size.Y <= 0 ||
			block.Size.X > gpuSampleMaxSide || block.Size.Y > gpuSampleMaxSide {
			return nil, fmt.Errorf("jabcode: GPU sampler block %dx%d is out of range",
				block.Size.X, block.Size.Y)
		}
		// The shader addresses the destination in unsigned words, so a negative
		// origin would wrap into another block's modules rather than clip.
		if block.Origin.X < 0 || block.Origin.Y < 0 {
			return nil, fmt.Errorf("jabcode: GPU sampler block origin %d,%d is negative",
				block.Origin.X, block.Origin.Y)
		}
	}
	if width <= 0 || height <= 0 ||
		width > resident.binarizer.maxWidth || height > resident.binarizer.maxHeight {
		return nil, fmt.Errorf("jabcode: GPU sampler dimensions are unavailable")
	}

	// Whether a module centre lands on the image is a property of the
	// transform, so it is settled here rather than dispatched for and read
	// back. A rejected grid costs no submission at all.
	for _, block := range blocks {
		if !sampleGridFits(block.Transform, block.Size, width, height) {
			return nil, nil
		}
	}

	modules := side.X * side.Y
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU sampler recorder: %w", err)
	}
	defer recorder.Close()
	// The grid buffer is about to be overwritten, so whatever the payload chain
	// was allowed to classify stops being valid here rather than on success. The
	// modules themselves move to a retained slot first, because the host may
	// still be handed the displaced grid.
	retained, err := resident.retainSampledGrid(recorder)
	if err != nil {
		return nil, err
	}
	// Everything from here to the submission can fail, and an aborted recording
	// executes nothing: the working buffer still holds the sample this took out
	// of circulation and the retained slot still holds its own. Both go back
	// unless the submission actually runs.
	defer resident.rollbackRetainedSample(&retained)
	// Modules no block covers stay zero, as they do in the host's freshly
	// allocated matrix, rather than carrying whatever the previous grid left.
	if err := recorder.Fill(resident.sampleResult, 0, uint64((1+modules)*4), 0); err != nil {
		return nil, fmt.Errorf("jabcode: clear GPU module grid: %w", err)
	}
	// The host fit check above proves this grid until a sampling lane says
	// otherwise. Resident geometry sets the same word itself before its indirect
	// dispatch, so metadata has one validity contract for both entry points.
	if err := recorder.Fill(resident.sampleResult, 0, 4, 1); err != nil {
		return nil, fmt.Errorf("jabcode: admit GPU module grid: %w", err)
	}
	if err := recorder.Barrier(resident.sampleResult); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU sampler reset: %w", err)
	}
	for _, block := range blocks {
		params := gpuSampleParams(width, height, block, side, delta)
		if err := recordGPUUpdate(
			recorder, "upload.sample_params", resident.sampleParams, 0, params[:],
		); err != nil {
			return nil, fmt.Errorf("jabcode: update GPU sampler parameters: %w", err)
		}
		if err := recorder.Barrier(resident.sampleParams); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize GPU sampler parameters: %w", err)
		}
		count := block.Size.X * block.Size.Y
		if err := recorder.Dispatch(
			resident.sampleKernel,
			resident.sampleBindings,
			vulki.Workgroups{X: uint32((count + 63) / 64), Y: 1, Z: 1},
		); err != nil {
			return nil, fmt.Errorf("jabcode: dispatch GPU sampler: %w", err)
		}
		// Blocks overlap, and the selection orders them widest first so the
		// tighter one wins. They therefore have to land in sequence.
		if err := recorder.Barrier(resident.sampleResult); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize GPU module grid: %w", err)
		}
	}
	if err := submitAndWait(recorder); err != nil {
		// A failed submission may have merged an unknown prefix of this
		// recording, so the working buffer and the retained slot are both
		// indeterminate. Restoring bookkeeping here would point a host stage at
		// modules that may already have been overwritten, which is worse than
		// losing the grids: the transaction is abandoned instead of rolled back.
		retained.abandon()
		return nil, fmt.Errorf("jabcode: run GPU sampler: %w", err)
	}
	resident.commitRetainedSample(&retained)
	// The grid stays where it was written. Everything a successful device read
	// does with it - the metadata walk, classification, unmasking, correction -
	// happens on this side, so the modules cross only when a host fallback
	// reads one, through MaterializeGrid.
	grid := &core.Bitmap{Width: side.X, Height: side.Y, Channels: 4}
	// The device copy of this grid is what the payload chain classifies, so the
	// chain has to be able to prove it is being asked about this sample and not
	// a later one that overwrote the buffer.
	resident.mu.Lock()
	resident.sampledGrid = grid
	resident.payloadControlReady = false
	resident.mu.Unlock()
	return grid, nil
}

// gpuGridMaterializer holds the fill to the route context that produced the
// grid, as the payload and metadata adapters do.
type gpuGridMaterializer struct {
	resident *gpuResidentBinarizer
	epoch    *atomic.Uint64
	lease    uint64
}

func (materializer gpuGridMaterializer) MaterializeGrid(
	matrix *core.Bitmap,
	reason core.GridReason,
) bool {
	if materializer.epoch.Load() != materializer.lease {
		return false
	}
	return materializer.resident.MaterializeGrid(matrix, reason)
}

// retainedSample is a recorded retention waiting on its submission: the slot
// the modules are being copied into, the grid that slot is about to hold, and
// what has to go back if the submission never happens.
//
// It is a transaction because the state it takes out of circulation is real: the
// working buffer's grid and whatever the chosen slot already held are both still
// readable until the copy runs, and a recording that fails on its next line
// would otherwise lose them for nothing.
type retainedSample struct {
	slot     int
	current  *core.Bitmap
	previous *core.Bitmap
	// displaced records that choosing this slot advanced the round robin, which
	// a rollback has to undo with everything else.
	displaced bool
	// settled marks a transaction that must not be rolled back: either it
	// committed, or its submission failed and the device state is unknown.
	settled bool
}

// abandon settles the transaction without restoring anything: the grids it took
// are gone, so a displacement it caused is real and is counted here.
func (retained *retainedSample) abandon() {
	if retained.settled {
		return
	}
	retained.settled = true
	retained.reportDisplacement()
}

// reportDisplacement puts a displaced grid in the census, and only once the
// transaction has actually spent it. Counting at slot selection instead put a
// line in the census that a rollback could not take out again.
//
// A displacement is the derived capacity being wrong for this route, and the
// grid it drops is a fallback a later stage may ask for, so a production read
// shows it rather than only a test that forces it.
func (retained *retainedSample) reportDisplacement() {
	if !retained.displaced {
		return
	}
	retained.displaced = false
	phaseprobe.Count("resident.module_grid_displaced", 0)
}

// retainSampledGrid records a copy of the current sample out of the working
// buffer before the caller's recording overwrites it, so a grid the host still
// holds stays readable without having crossed the bus for it.
//
// The slot it copies into is emptied here, before the submission, and the new
// identity is published only after that submission succeeds. Both halves matter
// and neither is enough alone: leaving the old identity in place across the copy
// would let a materialization read the new sample's modules under the old
// grid's name, which is the cross-sample answer this whole mechanism exists to
// refuse; and publishing the new identity early would do the same in the other
// direction if the submission failed.
func (resident *gpuResidentBinarizer) retainSampledGrid(
	recorder *vulki.Recorder,
) (retainedSample, error) {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	current := resident.sampledGrid
	resident.sampledGrid = nil
	resident.payloadControlReady = false
	if current == nil || current.HasPixels() {
		return retainedSample{}, nil
	}
	slot, displaced, ok := resident.freeRetainSlotLocked()
	var retain *vulki.Buffer
	if ok {
		retain = resident.sampleRetain[slot]
	}
	if retain == nil {
		// Nothing is retained, so the ring gets its choice back. The working
		// grid stays out of circulation regardless: the caller overwrites that
		// buffer next, which is what makes this grid unreadable rather than any
		// bookkeeping here.
		resident.undoSlotChoiceLocked(slot, displaced)
		return retainedSample{current: current, settled: true}, nil
	}
	// The transaction exists from here, so both recording errors below restore
	// it themselves: the caller cannot, because it only receives a transaction
	// once this returns without one.
	pending := retainedSample{
		slot:      slot,
		current:   current,
		previous:  resident.sampleRetained[slot],
		displaced: displaced,
	}
	words := uint64((1 + current.Width*current.Height) * 4)
	if err := recorder.Copy(retain, 0, resident.sampleResult, 0, words); err != nil {
		resident.rollbackLocked(&pending)
		return retainedSample{}, fmt.Errorf("jabcode: retain the GPU module grid: %w", err)
	}
	if err := recorder.Barrier(retain, resident.sampleResult); err != nil {
		resident.rollbackLocked(&pending)
		return retainedSample{}, fmt.Errorf("jabcode: synchronize the retained GPU module grid: %w", err)
	}
	resident.sampleRetained[slot] = nil
	return pending, nil
}

// undoSlotChoiceLocked gives back a slot choice that never became a retention.
func (resident *gpuResidentBinarizer) undoSlotChoiceLocked(slot int, displaced bool) {
	if !displaced {
		return
	}
	resident.sampleDisplaced--
	resident.sampleRetainNext = slot
}

// rollbackLocked is rollbackRetainedSample without taking the lock, for the
// mutation's own error paths. Recording an operation that fails leaves the
// recording unusable and nothing executed, so everything this took goes back.
func (resident *gpuResidentBinarizer) rollbackLocked(retained *retainedSample) {
	if retained == nil || retained.settled || retained.current == nil {
		return
	}
	retained.settled = true
	if resident.sampledGrid == nil {
		resident.sampledGrid = retained.current
	}
	if resident.sampleRetained[retained.slot] == nil {
		resident.sampleRetained[retained.slot] = retained.previous
	}
	resident.undoSlotChoiceLocked(retained.slot, retained.displaced)
	retained.displaced = false
}

// rollbackRetainedSample puts back what a transaction took out of circulation.
// It is a no-op once the transaction has settled, so the ordinary path pays
// nothing for it.
func (resident *gpuResidentBinarizer) rollbackRetainedSample(retained *retainedSample) {
	if retained == nil || retained.settled || retained.current == nil {
		return
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	resident.rollbackLocked(retained)
}

// freeRetainSlotLocked chooses the slot the next retention takes.
//
// A slot whose grid has already crossed to the host is free: that grid answers
// from its own pixels and needs no device copy. Only when every slot still holds
// an unread grid does the round robin displace one, and the displaced grid stops
// being readable rather than being fetched. That count is kept so a route which
// holds more live samples than this was derived for is visible instead of
// quietly losing one.
func (resident *gpuResidentBinarizer) freeRetainSlotLocked() (slot int, displaced, ok bool) {
	for at, held := range resident.sampleRetained {
		if held == nil || held.HasPixels() {
			return at, false, true
		}
	}
	slot = resident.sampleRetainNext
	resident.sampleRetainNext = (slot + 1) % len(resident.sampleRetain)
	resident.sampleDisplaced++
	return slot, true, true
}

// commitRetainedSample publishes a retention whose copy has run. Until this
// point the slot belongs to no grid, so nothing can be answered from it.
func (resident *gpuResidentBinarizer) commitRetainedSample(retained *retainedSample) {
	if retained == nil || retained.settled || retained.current == nil {
		return
	}
	retained.settled = true
	retained.reportDisplacement()
	resident.mu.Lock()
	defer resident.mu.Unlock()
	resident.sampleRetained[retained.slot] = retained.current
}

// MaterializeGrid fills a sampled grid's module data from the device that
// produced it, for the host stages that read modules.
//
// It refuses any grid the device is not still holding, by identity. A sample
// lives in one buffer at a time, so filling a bitmap from a later sample would
// hand a host stage another symbol's modules under this one's metadata, which
// is the failure hard LDPC cannot report.
func (resident *gpuResidentBinarizer) MaterializeGrid(
	matrix *core.Bitmap,
	reason core.GridReason,
) bool {
	if resident == nil || matrix == nil {
		return false
	}
	if matrix.HasPixels() {
		return true
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || resident.sampleBindings == nil {
		return false
	}
	source := resident.sampleResult
	if matrix != resident.sampledGrid {
		source = nil
		for slot, held := range resident.sampleRetained {
			if held == matrix {
				source = resident.sampleRetain[slot]
				break
			}
		}
	}
	if source == nil {
		return false
	}

	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return false
	}
	defer recorder.Close()
	result := make([]byte, (1+matrix.Width*matrix.Height)*4)
	phaseprobe.Count("download.module_grid."+string(reason), len(result))
	if err := recorder.Download(source, 0, result); err != nil {
		return false
	}
	if err := submitAndWait(recorder); err != nil {
		return false
	}
	// The grid words are packed in the balanced image's own channel order, so
	// the tail is already the bitmap's pixel buffer.
	matrix.Pix = result[4:]
	return true
}

// sampleGridFits reports whether every module centre of one block warps close
// enough to the frame for the sampler to place it.
//
// This is the sampler's own accept/reject rule, and both samplers apply it
// identically: a centre one pixel outside clamps to the edge and anything
// further out abandons the whole grid. Evaluating it here rather than reading a
// flag the device raised also collapses two predicates into one, so the two
// routes can no longer disagree about a centre that lands on the boundary in
// f64 and just outside it in f32.
func sampleGridFits(pt core.Perspective, side image.Point, width, height int) bool {
	for y := range side.Y {
		for x := range side.X {
			p := pt.Warp(core.Pt(float64(x)+0.5, float64(y)+0.5))
			mx, my := int(p.X), int(p.Y)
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
