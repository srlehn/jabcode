//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
)

// gpuOverlaySegmentWords is one OverlaySegment as the overlay shaders read it:
// both end points, the thickness and the packed colour.
const gpuOverlaySegmentWords = 6

// gpuOverlayMarkWorkgroup is diag_overlay_mark.wgsl's workgroup width.
const gpuOverlayMarkWorkgroup = 64

// DrawOverlay paints segments over the prepared image of the pass the route
// last balanced and returns the finished image, for `--diag` to write. The
// frame never leaves the device to be drawn on; only the painted image comes
// back.
func (resident *gpuResidentBinarizer) DrawOverlay(
	width, height int,
	segments []OverlaySegment,
) (*image.NRGBA, error) {
	if resident == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || resident.binarizer == nil || resident.balanced == nil {
		return nil, fmt.Errorf("jabcode: resident GPU binarizer is closed")
	}
	if width <= 0 || height <= 0 || width > resident.binarizer.maxWidth || height > resident.binarizer.maxHeight {
		return nil, fmt.Errorf("jabcode: GPU overlay %dx%d exceeds the resident frame", width, height)
	}
	mark, err := resident.kernels.diagOverlayMark()
	if err != nil {
		return nil, err
	}
	resolve, err := resident.kernels.diagOverlayResolve()
	if err != nil {
		return nil, err
	}
	packed := make([]byte, max(len(segments), 1)*gpuOverlaySegmentWords*4)
	for index, segment := range segments {
		words := packed[index*gpuOverlaySegmentWords*4:]
		for word, value := range [gpuOverlaySegmentWords]uint32{
			math.Float32bits(float32(segment.A.X)), math.Float32bits(float32(segment.A.Y)),
			math.Float32bits(float32(segment.B.X)), math.Float32bits(float32(segment.B.Y)),
			uint32(max(segment.Thickness, 0)),
			uint32(segment.Color.R) | uint32(segment.Color.G)<<8 |
				uint32(segment.Color.B)<<16 | uint32(segment.Color.A)<<24,
		} {
			binary.LittleEndian.PutUint32(words[word*4:], value)
		}
	}
	var params [12]byte
	binary.LittleEndian.PutUint32(params[0:], uint32(width))
	binary.LittleEndian.PutUint32(params[4:], uint32(height))
	binary.LittleEndian.PutUint32(params[8:], uint32(len(segments)))

	pixels := uint64(width * height * 4)
	var buffers []*vulki.Buffer
	defer func() {
		for _, buffer := range buffers {
			_ = buffer.Close()
		}
	}()
	newBuffer := func(size uint64) (*vulki.Buffer, error) {
		buffer, err := resident.device.NewBuffer(size)
		if err != nil {
			return nil, fmt.Errorf("jabcode: allocate GPU overlay buffer: %w", err)
		}
		buffers = append(buffers, buffer)
		return buffer, nil
	}
	segmentBuffer, err := newBuffer(uint64(len(packed)))
	if err != nil {
		return nil, err
	}
	paramBuffer, err := newBuffer(uint64(len(params)))
	if err != nil {
		return nil, err
	}
	owner, err := newBuffer(pixels)
	if err != nil {
		return nil, err
	}
	painted, err := newBuffer(pixels)
	if err != nil {
		return nil, err
	}
	markBindings, err := mark.NewBindings(
		vulki.BindBuffer(0, segmentBuffer),
		vulki.BindBuffer(1, owner),
		vulki.BindBuffer(2, paramBuffer),
	)
	if err != nil {
		return nil, fmt.Errorf("jabcode: bind GPU overlay mark: %w", err)
	}
	defer markBindings.Close()
	resolveBindings, err := resolve.NewBindings(
		vulki.BindBuffer(0, resident.balanced),
		vulki.BindBuffer(1, owner),
		vulki.BindBuffer(2, segmentBuffer),
		vulki.BindBuffer(3, painted),
		vulki.BindBuffer(4, paramBuffer),
	)
	if err != nil {
		return nil, fmt.Errorf("jabcode: bind GPU overlay resolve: %w", err)
	}
	defer resolveBindings.Close()

	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU overlay recorder: %w", err)
	}
	defer recorder.Close()
	regions := []vulki.UploadRegion{
		{Buffer: segmentBuffer, Data: packed},
		{Buffer: paramBuffer, Data: params[:]},
	}
	phaseprobe.Count("upload.diag_overlay_segments", gpuUploadBytes(regions))
	if err := recorder.UploadRegions(regions...); err != nil {
		return nil, fmt.Errorf("jabcode: upload GPU overlay segments: %w", err)
	}
	if err := recorder.Fill(owner, 0, pixels, 0); err != nil {
		return nil, fmt.Errorf("jabcode: clear GPU overlay owners: %w", err)
	}
	if err := recorder.Barrier(segmentBuffer, paramBuffer, owner); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU overlay inputs: %w", err)
	}
	if len(segments) > 0 {
		groups := vulki.Workgroups{
			X: uint32((len(segments) + gpuOverlayMarkWorkgroup - 1) / gpuOverlayMarkWorkgroup),
			Y: 1, Z: 1,
		}
		if err := recorder.Dispatch(mark, markBindings, groups); err != nil {
			return nil, fmt.Errorf("jabcode: dispatch GPU overlay mark: %w", err)
		}
		if err := recorder.Barrier(owner); err != nil {
			return nil, fmt.Errorf("jabcode: synchronize GPU overlay owners: %w", err)
		}
	}
	if err := recorder.Dispatch(resolve, resolveBindings, gpuCanvasWorkgroups(width, height)); err != nil {
		return nil, fmt.Errorf("jabcode: dispatch GPU overlay resolve: %w", err)
	}
	if err := recorder.Barrier(painted); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU overlay image: %w", err)
	}
	out := image.NewNRGBA(image.Rect(0, 0, width, height))
	phaseprobe.Count("download.diag_overlay", len(out.Pix))
	if err := recorder.Download(painted, 0, out.Pix); err != nil {
		return nil, fmt.Errorf("jabcode: record GPU overlay download: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: draw GPU overlay: %w", err)
	}
	return out, nil
}

// gpuPassCapture keeps the finder passes' input images and packed masks that
// `--diag` will write. The batch overwrites both with each pass inside one
// submission, so the copies are recorded into that submission, and they reach
// the host only to be written: an input as it is, masks as the one composed
// picture.
//
// It keeps each current-family sampled module grid the same way, since every
// sample lands in the one working grid: each geometry's direct sample, which
// both its variants read, and each alignment retry's resample, one per direct
// slot. The report walks the grid, so it is kept whatever images are written.
type gpuPassCapture struct {
	device        *vulki.Device
	kernels       *gpuDecodeKernels
	images        BatchImages
	width, height int
	inputs        [maxFinderPreparedPasses]*vulki.Buffer
	masks         [maxFinderPreparedPasses]*vulki.Buffer
	direct        [gpuFinderDecisionMaxAlts + 1]*vulki.Buffer
	aligned       [gpuPrimaryResultDirectSlots]*vulki.Buffer
}

// recordDirectGrid copies geometry's direct sample aside before its alignment
// retries or the next geometry overwrite it.
func (capture *gpuPassCapture) recordDirectGrid(recorder *vulki.Recorder, geometry int, sample *vulki.Buffer) error {
	if geometry < 0 || geometry >= len(capture.direct) {
		return fmt.Errorf("jabcode: GPU grid capture has no geometry %d", geometry)
	}
	return capture.recordGrid(recorder, &capture.direct[geometry], sample)
}

// recordAlignedGrid copies the alignment retry's resample of directSlot aside.
func (capture *gpuPassCapture) recordAlignedGrid(recorder *vulki.Recorder, directSlot int, sample *vulki.Buffer) error {
	if directSlot < 0 || directSlot >= len(capture.aligned) {
		return fmt.Errorf("jabcode: GPU grid capture has no direct slot %d", directSlot)
	}
	return capture.recordGrid(recorder, &capture.aligned[directSlot], sample)
}

func (capture *gpuPassCapture) recordGrid(recorder *vulki.Recorder, kept **vulki.Buffer, sample *vulki.Buffer) error {
	if *kept == nil {
		buffer, err := capture.device.NewBuffer(gpuSampleResultWords * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU grid capture: %w", err)
		}
		*kept = buffer
	}
	if err := recorder.Copy(*kept, 0, sample, 0, gpuSampleResultWords*4); err != nil {
		return fmt.Errorf("jabcode: capture GPU sampled grid: %w", err)
	}
	if err := recorder.Barrier(sample); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU grid capture: %w", err)
	}
	return nil
}

// grid downloads the captured sample an attempt was read from. Its words
// follow a status word and are packed in the balanced image's channel order,
// as MaterializeGrid reads the working grid.
func (capture *gpuPassCapture) grid(attempt PrimaryBatchAttempt) (*core.Bitmap, error) {
	var kept *vulki.Buffer
	switch {
	case attempt.AlignmentRetry && attempt.Slot >= 0 && attempt.Slot < len(capture.aligned):
		kept = capture.aligned[attempt.Slot]
	case !attempt.AlignmentRetry && attempt.Geometry >= 0 && attempt.Geometry < len(capture.direct):
		kept = capture.direct[attempt.Geometry]
	}
	if kept == nil {
		return nil, fmt.Errorf("jabcode: GPU sample of attempt %+v was not captured", attempt.GridKey())
	}
	side := attempt.Side
	if side.X <= 0 || side.Y <= 0 || 1+side.X*side.Y > gpuSampleResultWords {
		return nil, fmt.Errorf("jabcode: GPU grid capture cannot hold %dx%d modules", side.X, side.Y)
	}
	words := make([]byte, (1+side.X*side.Y)*4)
	phaseprobe.Count("download.diag_sampled_grid", len(words))
	if err := kept.DownloadAt(0, words); err != nil {
		return nil, fmt.Errorf("jabcode: download GPU sampled grid: %w", err)
	}
	return &core.Bitmap{Width: side.X, Height: side.Y, Channels: 4, Pix: words[4:]}, nil
}

func (capture *gpuPassCapture) inputBytes() uint64 { return uint64(capture.width * capture.height * 4) }

func (capture *gpuPassCapture) maskBytes() uint64 {
	return uint64(((capture.width*capture.height + 7) / 8) * 4)
}

// record copies aside the pass's input and masks the capture writes, before
// the next pass replaces them.
func (capture *gpuPassCapture) record(
	recorder *vulki.Recorder,
	pass int,
	input, masks *vulki.Buffer,
) error {
	if pass < 0 || pass >= maxFinderPreparedPasses {
		return fmt.Errorf("jabcode: GPU pass capture has no pass %d", pass)
	}
	keep := func(kept **vulki.Buffer, source *vulki.Buffer, size uint64, what string) error {
		if *kept == nil {
			buffer, err := capture.device.NewBuffer(size)
			if err != nil {
				return fmt.Errorf("jabcode: allocate GPU pass %s capture: %w", what, err)
			}
			*kept = buffer
		}
		if err := recorder.Copy(*kept, 0, source, 0, size); err != nil {
			return fmt.Errorf("jabcode: capture GPU pass %s: %w", what, err)
		}
		if err := recorder.Barrier(source); err != nil {
			return fmt.Errorf("jabcode: synchronize GPU pass %s capture: %w", what, err)
		}
		return nil
	}
	if capture.images.Inputs {
		if err := keep(&capture.inputs[pass], input, capture.inputBytes(), "input"); err != nil {
			return err
		}
	}
	if capture.images.Thresholds {
		if err := keep(&capture.masks[pass], masks, capture.maskBytes(), "masks"); err != nil {
			return err
		}
	}
	return nil
}

// input downloads one captured pass's input for writing.
func (capture *gpuPassCapture) input(pass int) (*core.Bitmap, error) {
	if pass < 0 || pass >= maxFinderPreparedPasses || capture.inputs[pass] == nil {
		return nil, fmt.Errorf("jabcode: GPU pass %d input was not captured", pass)
	}
	input := core.NewBitmap(capture.width, capture.height, 4)
	phaseprobe.Count("download.diag_pass_input", len(input.Pix))
	if err := capture.inputs[pass].Download(input.Pix); err != nil {
		return nil, fmt.Errorf("jabcode: download GPU pass input: %w", err)
	}
	return input, nil
}

// thresholds composes one captured pass's masks into its threshold picture on
// the device, and downloads only that picture for writing.
func (capture *gpuPassCapture) thresholds(pass int) (*image.NRGBA, error) {
	if pass < 0 || pass >= maxFinderPreparedPasses || capture.masks[pass] == nil {
		return nil, fmt.Errorf("jabcode: GPU pass %d masks were not captured", pass)
	}
	return composeThresholdMasks(capture.device, capture.kernels, capture.masks[pass], capture.width, capture.height)
}

// composeThresholdMasks draws packed binarizer masks as the RGB picture
// `--diag` writes, each channel's mask in its own colour, on the device.
func composeThresholdMasks(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	masks *vulki.Buffer,
	width, height int,
) (*image.NRGBA, error) {
	kernel, err := kernels.diagThresholdComposite()
	if err != nil {
		return nil, err
	}
	out := image.NewNRGBA(image.Rect(0, 0, width, height))
	picture, err := device.NewBuffer(uint64(len(out.Pix)))
	if err != nil {
		return nil, fmt.Errorf("jabcode: allocate GPU threshold picture: %w", err)
	}
	defer picture.Close()
	var params [8]byte
	binary.LittleEndian.PutUint32(params[0:], uint32(width))
	binary.LittleEndian.PutUint32(params[4:], uint32(height))
	paramBuffer, err := device.NewBuffer(uint64(len(params)))
	if err != nil {
		return nil, fmt.Errorf("jabcode: allocate GPU threshold parameters: %w", err)
	}
	defer paramBuffer.Close()
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, masks),
		vulki.BindBuffer(1, picture),
		vulki.BindBuffer(2, paramBuffer),
	)
	if err != nil {
		return nil, fmt.Errorf("jabcode: bind GPU threshold composite: %w", err)
	}
	defer bindings.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU threshold recorder: %w", err)
	}
	defer recorder.Close()
	regions := []vulki.UploadRegion{{Buffer: paramBuffer, Data: params[:]}}
	phaseprobe.Count("upload.diag_threshold_params", gpuUploadBytes(regions))
	if err := recorder.UploadRegions(regions...); err != nil {
		return nil, fmt.Errorf("jabcode: upload GPU threshold parameters: %w", err)
	}
	if err := recorder.Barrier(paramBuffer); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU threshold parameters: %w", err)
	}
	if err := recorder.Dispatch(kernel, bindings, gpuCanvasWorkgroups(width, height)); err != nil {
		return nil, fmt.Errorf("jabcode: dispatch GPU threshold composite: %w", err)
	}
	if err := recorder.Barrier(picture); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU threshold picture: %w", err)
	}
	phaseprobe.Count("download.diag_pass_thresholds", len(out.Pix))
	if err := recorder.Download(picture, 0, out.Pix); err != nil {
		return nil, fmt.Errorf("jabcode: record GPU threshold download: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: compose GPU threshold masks: %w", err)
	}
	return out, nil
}

func (capture *gpuPassCapture) close() {
	for pass := range capture.inputs {
		if capture.inputs[pass] != nil {
			_ = capture.inputs[pass].Close()
		}
		if capture.masks[pass] != nil {
			_ = capture.masks[pass].Close()
		}
	}
	for _, grid := range append(capture.direct[:], capture.aligned[:]...) {
		if grid != nil {
			_ = grid.Close()
		}
	}
}

// finderPreparedPassLabel names a batched pass as the staged route names the
// same pass, so a report reads the same on either route.
func finderPreparedPassLabel(pass int) string {
	switch retry := pass - 2; {
	case pass == 0:
		return "raw"
	case pass == 1:
		return "avg-RGB retry"
	case retry < finderRetryPrintFirst:
		return fmt.Sprintf("resident descreen retry %d", retry+1)
	default:
		return fmt.Sprintf("resident print retry %d", retry-finderRetryPrintFirst+1)
	}
}
