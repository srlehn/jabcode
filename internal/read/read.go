// Package read coordinates detection and decoding into the full JAB Code
// reading pipeline: it owns the orientation and region-of-interest retries,
// the detect-then-decode handoff for the primary symbol (including the
// alignment-pattern fallback that needs the decoded side version), and the
// docked-secondary walk that derives each secondary's geometry from its
// decoded host metadata.
package read

import (
	"errors"
	"fmt"
	"image"
	"math"
	"reflect"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/overlay"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// maxSymbolNumber is the maximum number of symbols in a JAB Code.
const maxSymbolNumber = 61

// maxDerivedPixels accounts for the largest image-derived allocation: the
// enlarged retry can expand a frame by enlargeFactor in both dimensions.
const maxDerivedPixels = 128 * 1024 * 1024

// maxImagePixels limits caller-controlled allocations and the corresponding
// pyramid work before the reader has had a chance to inspect the image.
const maxImagePixels = maxDerivedPixels / (enlargeFactor * enlargeFactor)

// errDecodeFailed is returned when no orientation of img yields a readable symbol.
var errDecodeFailed = errors.New("jabcode: detecting or decoding the JAB Code failed")

var errInvalidImage = errors.New("jabcode: invalid image")

func validateImage(img image.Image) error {
	if img == nil {
		return errInvalidImage
	}
	v := reflect.ValueOf(img)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		if v.IsNil() {
			return errInvalidImage
		}
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return errInvalidImage
	}
	if h > math.MaxInt/4 || w > math.MaxInt/(h*4) {
		return errInvalidImage
	}
	if w > maxImagePixels/h {
		return errInvalidImage
	}
	if err := validateRasterStorage(img, b); err != nil {
		return errInvalidImage
	}
	return nil
}

// planeOffset returns y*stride + x when every step stays within int, reporting
// false on overflow or a negative input. Stride is caller-controlled and only
// the pixel count is bounded above, so a large stride can wrap the product; a
// wrapped offset compares as in range while the rows between the endpoints are
// not, which is why this is computed rather than asserted.
func planeOffset(y, stride, x int) (int, bool) {
	if y < 0 || stride < 0 || x < 0 {
		return 0, false
	}
	if y != 0 && stride != 0 && y > math.MaxInt/stride {
		return 0, false
	}
	p := y * stride
	if p > math.MaxInt-x {
		return 0, false
	}
	return p + x, true
}

// planeFits reports whether rows of rowBytes each, laid out at stride from
// base, stay inside length. Every intermediate is overflow-checked, so the span
// is monotone in the row index and checking the last row covers all of them.
func planeFits(base, stride, rows, rowBytes, length int) bool {
	if base < 0 || rows < 0 || rowBytes < 0 || stride < rowBytes {
		return false
	}
	if rows == 0 {
		return true
	}
	span, ok := planeOffset(rows-1, stride, rowBytes)
	if !ok {
		return false
	}
	if base > math.MaxInt-span {
		return false
	}
	return base+span <= length
}

func validateRasterStorage(img image.Image, b image.Rectangle) error {
	validRows := func(base, stride, pixelBytes, length int) error {
		if stride < 0 || pixelBytes <= 0 {
			return errInvalidImage
		}
		w := b.Dx()
		if w < 0 || w > math.MaxInt/pixelBytes {
			return errInvalidImage
		}
		if !planeFits(base, stride, b.Dy(), w*pixelBytes, length) {
			return errInvalidImage
		}
		return nil
	}
	// The chroma and alpha planes carry their own strides and lengths, so each
	// is bounded against the subsampled extent it is actually indexed by.
	validPlane := func(minX, minY, maxX, maxY, stride, length int) error {
		last, ok := planeOffset(maxY-minY, stride, maxX-minX)
		if !ok || stride < maxX-minX+1 || last >= length {
			return errInvalidImage
		}
		return nil
	}
	switch src := img.(type) {
	case *image.NRGBA:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 4, len(src.Pix))
	case *image.RGBA:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 4, len(src.Pix))
	case *image.NRGBA64:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 8, len(src.Pix))
	case *image.RGBA64:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 8, len(src.Pix))
	case *image.Gray:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 1, len(src.Pix))
	case *image.Gray16:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 2, len(src.Pix))
	case *image.CMYK:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 4, len(src.Pix))
	case *image.Paletted:
		if len(src.Palette) > 256 {
			return errInvalidImage
		}
		if err := validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 1, len(src.Pix)); err != nil {
			return err
		}
		for y := b.Min.Y; y < b.Max.Y; y++ {
			row := src.Pix[src.PixOffset(b.Min.X, y):]
			for x := 0; x < b.Dx(); x++ {
				if int(row[x]) >= len(src.Palette) {
					return errInvalidImage
				}
			}
		}
		return nil
	case *image.Alpha:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 1, len(src.Pix))
	case *image.Alpha16:
		return validRows(src.PixOffset(b.Min.X, b.Min.Y), src.Stride, 2, len(src.Pix))
	case *image.YCbCr:
		return validYCbCrPlanes(src, b, validPlane)
	case *image.NYCbCrA:
		// NYCbCrA is classified safe for concurrent reads, so its alpha plane is
		// indexed from parallel workers through AOffset, which bounds-checks
		// nothing. Validating only the embedded YCbCr would leave that plane
		// free to be inconsistent with the rectangle.
		if err := validYCbCrPlanes(&src.YCbCr, b, validPlane); err != nil {
			return err
		}
		return validPlane(src.Rect.Min.X, src.Rect.Min.Y, b.Max.X-1, b.Max.Y-1, src.AStride, len(src.A))
	}
	return nil
}

// validYCbCrPlanes bounds the luma and both chroma planes of src against b.
// Chroma is indexed at the subsampled resolution, so its extent is taken from
// COffset's own divisors rather than from the full rectangle.
func validYCbCrPlanes(src *image.YCbCr, b image.Rectangle, validPlane func(minX, minY, maxX, maxY, stride, length int) error) error {
	if src.YStride <= 0 || src.CStride <= 0 {
		return errInvalidImage
	}
	if b.Max.X-1 < b.Min.X || b.Max.Y-1 < b.Min.Y {
		return errInvalidImage
	}
	if err := validPlane(src.Rect.Min.X, src.Rect.Min.Y, b.Max.X-1, b.Max.Y-1, src.YStride, len(src.Y)); err != nil {
		return err
	}
	c0 := src.COffset(b.Min.X, b.Min.Y)
	c1 := src.COffset(b.Max.X-1, b.Max.Y-1)
	if c0 < 0 || c1 < c0 || c1 >= len(src.Cb) || c1 >= len(src.Cr) {
		return errInvalidImage
	}
	return nil
}

// compiledCapabilities is the additive decoder capability mask. ISO is always
// present; build tags only add readers and never replace or reprioritize it.
func compiledCapabilities() wire.Capabilities {
	capabilities := wire.ISO23634.Mask()
	if highColorReadEnabled {
		capabilities |= wire.ISOHighColor.Mask()
	}
	if bsiReadEnabled {
		capabilities |= wire.BSI.Mask()
	}
	if currentCReadEnabled {
		capabilities |= wire.CurrentC.Mask()
	}
	if preV2CReadEnabled {
		capabilities |= wire.PreV2C.Mask()
	}
	return capabilities
}

// CompiledCapabilities reports the decoder variants included in this build.
// It is internal API for the CLI's oracle-only selector and capability tests;
// normal callers use Decode and automatically receive the whole set.
func CompiledCapabilities() wire.Capabilities { return compiledCapabilities() }

// maxDecodeROIs bounds how many proposed regions the region-of-interest retry
// probes. The proposer ranks regions by score and a symbol's dense colourful
// texture dominates that ranking, so the true region is expected at the front;
// the cap keeps a failed read's cost bounded on cluttered images.
const maxDecodeROIs = 2

const (
	// enlargeFactor is the one step of the enlarged detection scale
	// (decodeEnlarged). One doubling halves the quantization step the
	// run-length checks round against, which is the whole mechanism; cost
	// grows with the square of the factor, and wider steps add none of it.
	enlargeFactor = 2
	// enlargedTraceLevel stamps that ladder's attempts, which are otherwise
	// indistinguishable from the frame-scale ones (levels count from 0 up,
	// and the single-scale path uses -1).
	enlargedTraceLevel = -2
)

// finding is the detection geometry a read route publishes instead of dropping
// it on a failure exit: where the primary symbol's finder quad sits, at which
// module side size, and under which physical finder signature.
// Another route can re-enter the decode directly at this geometry on a
// different pyramid level - scaling the quad instead of re-running the finder
// search (see decodeSeeded). The quad and module sizes are stored in the
// coordinates of the image the route searched (unrotated, uncropped), so they
// transfer across scales by plain scaling.
type finding struct {
	quad    [4]core.PointF      // finder centers, image coordinates
	sizes   [4]float64          // per-corner module sizes, image scale
	side    image.Point         // module side size from the locate
	family  detect.FinderFamily // physical signature that produced the geometry
	payload *Message            // full decoded message when the route also decoded
	deg     float64             // scan direction that produced the quad, -1 when none
	located bool
	// attempt names the device batch attempt the geometry came from, when
	// batched is set, so the report shows the sample that attempt read.
	attempt detect.BatchGridKey
	batched bool
}

// locateFromBatch publishes a batch attempt's geometry as the finding.
func (f *finding) locateFromBatch(attempt detect.PrimaryBatchAttempt, family detect.FinderFamily) {
	for i, pattern := range attempt.Patterns {
		f.quad[i] = pattern.Center
		f.sizes[i] = pattern.ModuleSize
	}
	f.side = attempt.Side
	f.family = family
	f.deg = attempt.Degrees
	f.located = true
	f.attempt = attempt.GridKey()
	f.batched = true
}

// attemptDeg reports the scan direction an attempt's quad came from, or -1 when
// it located nothing. routeAttempt's zero value cannot carry that on its own:
// zero is a real published direction, the row walk, so an unlocated attempt that
// left the field alone would claim the search stayed on image rows.
func attemptDeg(f *finding) float64 {
	if f == nil || !f.located {
		return -1
	}
	return f.deg
}

// toImage converts a finding located on a region crop back into image
// coordinates. Only the crop origin separates the two frames now; nothing
// resamples a route's pixels, so there is no canvas mapping left to invert.
func (f *finding) toImage(off image.Point) {
	for i := range 4 {
		f.quad[i].X += float64(off.X)
		f.quad[i].Y += float64(off.Y)
	}
}

// scale maps a finding between resolutions of the same frame: quad positions
// scale per axis, module sizes by the mean factor.
func (f *finding) scale(sx, sy float64) {
	for i := range 4 {
		f.quad[i].X *= sx
		f.quad[i].Y *= sy
		f.sizes[i] *= (sx + sy) / 2
	}
}

// Decode decodes the data of a JAB Code from img: the primary symbol and any docked
// secondary symbols. Reading a JAB Code from a file is stdlib decoding (e.g. png.Decode)
// followed by Decode.
//
// A large capture rarely needs its full resolution - only small-module symbols do - so
// Decode searches a resolution pyramid: box-halved levels of the frame decode
// concurrently and the coarsest success wins (see decodePyramid). Small images run the
// single full-resolution search directly and behave exactly as before.
//
// Orientation is not searched. The finder scan turns its own scan lines rather than
// the frame, so one whole-frame read of a level covers every orientation that level can
// present and no route resamples pixels to try an angle.
//
// What a level's whole-frame read can still miss is a symbol competing with the rest of a
// large cluttered frame, so as a last resort the read repeats per proposed region of
// interest. A crop carries no more resolution than the level it came from; what it
// changes is that binarization and the finder scan work against the region's own
// statistics.
func Decode(img image.Image) ([]byte, error) {
	return DecodeCapabilities(img, compiledCapabilities())
}

// DecodeMessage decodes img once and returns both raw application data and the
// standards-facing reader transmission produced from the same corrected bits.
func DecodeMessage(img image.Image) (*Message, error) {
	return DecodeMessageCapabilities(img, compiledCapabilities())
}

// DecodeOnly is Decode under one selected internal wire variant.
func DecodeOnly(img image.Image, variant wire.Variant) ([]byte, error) {
	return DecodeCapabilities(img, variant.Mask())
}

// DecodeCapabilities is Decode with every wire format enabled by capabilities. The
// mask is additive: one physical locate and sample can be interpreted by each
// compatible wire decoder before the route escalates.
func DecodeCapabilities(img image.Image, capabilities wire.Capabilities) ([]byte, error) {
	message, err := DecodeMessageCapabilities(img, capabilities)
	return messageTransmission(message), err
}

// DecodeMessageCapabilities is DecodeMessage with an explicit additive
// capability set for internal oracle and CLI use.
func DecodeMessageCapabilities(img image.Image, capabilities wire.Capabilities) (*Message, error) {
	if err := validateCapabilities(capabilities); err != nil {
		return nil, err
	}
	if err := validateImage(img); err != nil {
		return nil, err
	}
	return decodeRoutesCapabilities(img, nil, capabilities)
}

func validateCapabilities(capabilities wire.Capabilities) error {
	if !capabilities.Valid() {
		return fmt.Errorf("jabcode: invalid decoder capability set %#x", capabilities)
	}
	if unavailable := capabilities &^ compiledCapabilities(); unavailable != 0 {
		return fmt.Errorf("jabcode: decoder capabilities %#x were not compiled into this build", unavailable)
	}
	return nil
}

// decodeTraced is Decode with the per-route observation trace enabled - the
// diagnostic entry the capture harness reads failure attribution from. The
// trace is complete for failed reads; a successful read may return early with
// a partial one.
func decodeTraced(img image.Image) ([]byte, *routeTrace, error) {
	tr := &routeTrace{level: -1}
	message, err := decodeRoutesCapabilities(img, tr, compiledCapabilities())
	return messageTransmission(message), tr, err
}

// decodeRoutes dispatches a read to the pyramid search or, for small images,
// the single full-resolution search, collecting route attempts into tr (nil
// to skip).
func decodeRoutes(img image.Image, tr *routeTrace) ([]byte, error) {
	message, err := decodeRoutesCapabilities(img, tr, compiledCapabilities())
	return messageTransmission(message), err
}

func decodeRoutesOnly(img image.Image, tr *routeTrace, variant wire.Variant) ([]byte, error) {
	message, err := decodeRoutesCapabilities(img, tr, variant.Mask())
	return messageTransmission(message), err
}

func decodeRoutesCapabilities(img image.Image, tr *routeTrace, capabilities wire.Capabilities) (*Message, error) {
	// Building the pyramid is the last substantial piece of host work before a
	// route asks for a session, and device preparation needs none of it, so
	// start the two together. A caller that already warmed from the image
	// header joins that preparation instead of starting a second one.
	bounds := img.Bounds()
	WarmGPUForFrame(bounds.Dx(), bounds.Dy())
	if p := newPyramid(img); p != nil {
		tr.setLevels(p.count())
		if data, _, ok := decodePyramidCapabilities(p, tr, capabilities); ok {
			return data, nil
		}
		return nil, errDecodeFailed
	}
	tr.setLevels(1)
	// The search abandons losing route slots without joining them, so every
	// slot input must be decoder-owned memory: convert the caller's image
	// exactly once here (the pyramid path gets the same guarantee from its
	// level copies). A straggler may then briefly keep reading this base
	// after the decode returns without racing the caller's buffer reuse.
	if data, ok := decodeSearchCapabilities(pyramidBase(img), nil, tr, capabilities); ok {
		return data, nil
	}
	return nil, errDecodeFailed
}

func decodeSearchCapabilities(img image.Image, quit func() bool, tr *routeTrace, capabilities wire.Capabilities) (data *Message, ok bool) {
	return decodeSearchScaled(img, quit, tr, capabilities, true)
}

// decodeSearchScaled is decodeSearchCapabilities with the enlarged detection
// scale as an explicit stage. baseScale distinguishes the two ladders: the
// frame's own scale runs every stage and may escalate, the enlarged copy runs
// the whole-frame stages only and never escalates again.
func decodeSearchScaled(
	img image.Image,
	quit func() bool,
	tr *routeTrace,
	capabilities wire.Capabilities,
	baseScale bool,
) (data *Message, ok bool) {
	var f finding
	detail := tr.beginAttempt(-1)
	data, stage, evidence := decodeBitmapFindingTracedCapabilities(core.BitmapFromImage(img), quit, &f, detail, capabilities)
	tr.finishAttempt(routeAttempt{kind: "frame", roi: -1, stage: stage, side: f.side, deg: attemptDeg(&f)}, detail, messageTransmission(data))
	if stage == readDecoded {
		return data, true
	}
	// A blank or near-uniform image has no finder structure to region-search
	// for either - the cheap uniform bailout.
	if !evidence || (quit != nil && quit()) {
		return nil, false
	}
	if data, ok := decodeRetriesRegionsCapabilities(img, quit, nil, baseScale, tr, capabilities); ok {
		return data, true
	}
	if !baseScale || stage != readNoFinders || (quit != nil && quit()) {
		return nil, false
	}
	return decodeEnlarged(img, quit, tr, capabilities)
}

// decodeEnlarged reruns the whole-frame ladder once on an interpolated
// enlargement. It is the answer to the one failure the rest cannot
// address: run-length seeds by the hundred (the evidence gate above) and no
// finder confirmed anywhere, which is what a capture looks like when its
// modules are too small for the cross-checks rather than too damaged.
//
// The frame must be small enough that no primary symbol placement could have
// resolved in it (detect.SmallestVerifiableFrame: the largest primary side at
// the cross-check module floor). Interpolation invents no detail, so it is
// worth paying exactly where the capture itself is the limit. A larger frame
// that failed did so for some other reason, and enlarging it would multiply
// the cost of the slowest reads in the set to no purpose.
//
// The step is a plain doubling because no module-scale measurement exists at
// this point to size a larger one: before the cross-checks confirm anything,
// the only population available is the raw seeds, whose median follows
// whatever texture dominates the frame rather than the symbol. Enlarging
// cannot add information; it moves the module edges off the pixel grid that
// the run-length quantization rounds against, which is the whole failure.
func decodeEnlarged(
	img image.Image,
	quit func() bool,
	tr *routeTrace,
	capabilities wire.Capabilities,
) (data *Message, ok bool) {
	b := img.Bounds()
	if min(b.Dx(), b.Dy()) >= detect.SmallestVerifiableFrame() {
		return nil, false
	}
	// The enlarged ladder repeats the whole-frame, rotation and region kinds, so
	// its attempts are stamped with their own trace level: a diagnostic reader
	// must be able to tell which scale an attempt ran on.
	sub := tr.slot(enlargedTraceLevel)
	data, ok = decodeSearchScaled(detect.UpscaleNRGBA(nrgbaBase(img), enlargeFactor), quit, sub, capabilities, false)
	tr.merge(sub)
	return data, ok
}

func decodeRetriesRegionsCapabilities(img image.Image, quit func() bool, f *finding, regions bool, tr *routeTrace, capabilities wire.Capabilities) (data *Message, ok bool) {
	return decodeRetriesRegionsLevel(
		levelImageOf(img),
		quit,
		f,
		regions,
		tr,
		capabilities,
	)
}

// levelImage hands the search ladder its CPU-side frame lazily: the
// dimensions are known without pixels, and load materializes the frame on
// first CPU consumption - a route that stays on the GPU never pays for it.
type levelImage struct {
	size image.Point
	load func() image.Image
}

// levelImageOf wraps an already materialized frame.
func levelImageOf(img image.Image) levelImage {
	b := img.Bounds()
	return levelImage{size: image.Pt(b.Dx(), b.Dy()), load: func() image.Image { return img }}
}

// cpuRouteBodies bounds how many full-canvas CPU route bodies run at once
// across the process. Each body already fans its pixel passes over every core
// (core.ParallelRows), so running more bodies than cores adds peak canvas
// memory and scheduler pressure without adding throughput; an escalated
// search's fan-out is bounded here instead of per call site. The bound is a
// scheduling crossover, not an image-processing scale; it never changes which
// routes run or what they return (bodies are pure and results commit in slot
// order), only when they start.
var cpuRouteBodies = make(chan struct{}, max(2, runtime.GOMAXPROCS(0)))

// acquireCPURouteBody blocks until a CPU route body slot frees, then rechecks
// quit: a route that lost while it waited releases the slot and reports it
// should not run. The caller must release() exactly once when ok.
func acquireCPURouteBody(quit func() bool) (release func(), ok bool) {
	cpuRouteBodies <- struct{}{}
	if quit != nil && quit() {
		<-cpuRouteBodies
		return nil, false
	}
	return func() { <-cpuRouteBodies }, true
}

// routeSlotResult is one concurrent route slot's outcome plus the geometry
// needed to convert its finding into image coordinates during the ordered
// commit.
type routeSlotResult struct {
	data  *Message
	stage readStage
	rf    finding
	off   image.Point
}

// runRouteSlots runs count route slots concurrently and commits their results
// in slot order, reproducing the sequential ladder's semantics: the first
// slot that decodes wins, every located slot up to the winner updates f under
// the same rule the sequential ladder used (a decode always publishes its
// finding, a locate-only result never overwrites an earlier locate), and slot
// traces merge in slot order up to the winner. Slots after a winner are told
// to quit through their quit hook and are not waited for - each slot writes
// only its own result, so stragglers cannot corrupt the commit, but they may
// keep reading their inputs briefly after the search returns, which is why
// every slot input must be decoder-owned memory. The committed outcome is
// independent of scheduling as long as every slot's route body is
// deterministic; context admission on an adapter that reports its memory
// size is a pure function of the frame and the device, so the remaining
// timing-dependence is genuine device-memory exhaustion - an adapter without
// a reported size, or memory lost to other users of the device - where a
// route's CPU-or-GPU backend choice can flip and a serial decode the
// backends correct differently can then differ between runs (the documented
// determinism caveat in ARCHITECTURE.md).
func runRouteSlots(
	quit func() bool,
	tr *routeTrace,
	f *finding,
	count int,
	run func(slot int, slotQuit func() bool, slotTr *routeTrace) routeSlotResult,
) (data *Message, ok bool) {
	if count == 0 {
		return nil, false
	}
	results := make([]routeSlotResult, count)
	done := make([]chan struct{}, count)
	traces := make([]*routeTrace, count)
	if tr != nil {
		for slot := range traces {
			traces[slot] = tr.slot(tr.level)
		}
	}
	var winner atomic.Int64
	winner.Store(int64(count))
	for slot := range results {
		done[slot] = make(chan struct{})
		go func() {
			defer close(done[slot])
			slotQuit := func() bool {
				return (quit != nil && quit()) || winner.Load() < int64(slot)
			}
			if slotQuit() {
				results[slot] = routeSlotResult{stage: readAborted}
				return
			}
			results[slot] = run(slot, slotQuit, traces[slot])
			if results[slot].stage != readDecoded {
				return
			}
			for {
				w := winner.Load()
				if int64(slot) >= w || winner.CompareAndSwap(w, int64(slot)) {
					return
				}
			}
		}()
	}
	for slot := range results {
		<-done[slot]
		tr.merge(traces[slot])
		r := &results[slot]
		decoded := r.stage == readDecoded
		if r.rf.located && f != nil && (decoded || !f.located) {
			r.rf.toImage(r.off)
			r.rf.payload = cloneMessage(r.data)
			*f = r.rf
		}
		if decoded {
			return r.data, true
		}
	}
	return nil, false
}

func decodeRetriesRegionsLevel(
	li levelImage,
	quit func() bool,
	f *finding,
	regions bool,
	tr *routeTrace,
	capabilities wire.Capabilities,
) (data *Message, ok bool) {
	// No route resamples the frame to search another angle. The directional
	// finder scan reads orientation out of the symbol's own basis, so the
	// whole-frame attempt that already ran covered every orientation this level
	// can offer, and a second pass over rotated pixels would only re-ask a
	// question the scan has already answered.
	//
	// Regions survive that, but not for the reason the rotation ladder had.
	// Cropping cannot restore resolution: a crop of a level carries exactly the
	// pixels that level already had, so a symbol's pixels per module are the
	// same either way. What a crop changes is context - binarization
	// thresholds are computed over the region instead of the whole frame, and
	// the finder scan sees the symbol without the rest of the frame's clutter
	// competing for its candidate budget.
	if !regions || (quit != nil && quit()) {
		return nil, false
	}
	// From here every route needs CPU pixels: region proposal, the region
	// probes and the region rotations all read the frame directly.
	img := li.load()
	b := img.Bounds()
	// Region-of-interest retry: read each proposed region on its own, so
	// binarization and the finder scan work against the region's statistics
	// rather than the whole frame's. A region spanning the full frame would
	// repeat the whole-frame read exactly, so it is skipped.
	var rois []detect.ROICandidate
	if tr != nil && tr.detailed {
		var tileMap detect.ROITileMap
		rois, tileMap = detect.ProposeROIsTraced(img, maxDecodeROIs)
		tr.rois = append(tr.rois, DiagnosticROIs{
			Level: tr.level, Image: img, TileMap: tileMap,
			Candidates: append([]detect.ROICandidate(nil), rois...),
		})
	} else {
		rois = detect.ProposeROIs(img, maxDecodeROIs)
	}
	// Probe every region concurrently first - each probe is a pure function of
	// its crop and the plans keep proposal order, so both the probe traces and
	// the flattened route order stay deterministic.
	type roiPlan struct {
		index  int
		bounds image.Rectangle
		crop   *image.NRGBA
		off    image.Point
		tr     *routeTrace
	}
	plans := make([]*roiPlan, 0, len(rois))
	for r, roi := range rois {
		if roi.Bounds == img.Bounds() {
			continue
		}
		plans = append(plans, &roiPlan{index: r, bounds: roi.Bounds})
	}
	var probes sync.WaitGroup
	for _, plan := range plans {
		probes.Add(1)
		go func() {
			defer probes.Done()
			plan.crop = detect.CropImage(img, plan.bounds)
			plan.off = plan.bounds.Intersect(img.Bounds()).Min.Sub(b.Min)
			if tr != nil {
				plan.tr = tr.slot(tr.level)
			}
		}()
	}
	probes.Wait()
	for _, plan := range plans {
		tr.merge(plan.tr)
	}
	// One route per region: no whole-frame read ran on a crop yet, and nothing
	// presents the crop at another orientation.
	return runRouteSlots(quit, tr, f, len(plans),
		func(index int, slotQuit func() bool, slotTr *routeTrace) routeSlotResult {
			plan := plans[index]
			var rf finding
			detail := slotTr.beginAttempt(plan.index)
			data, stage, _ := decodeRouteFindingCapabilities(
				func() image.Image { return plan.crop },
				slotQuit,
				&rf,
				detail,
				capabilities,
			)
			slotTr.finishAttempt(routeAttempt{kind: "roi", roi: plan.index, stage: stage, side: rf.side, deg: attemptDeg(&rf)}, detail, messageTransmission(data))
			return routeSlotResult{
				data: data, stage: stage, rf: rf,
				off: plan.off,
			}
		})
}

// DecodeImage attempts one full read of img as given: binarize, locate and decode
// the primary symbol, then its docked secondaries, then assemble the message. It
// runs the entire session on one image so the primary, the alignment-pattern
// fallback and the secondaries share a single coherent coordinate frame. evidence
// reports whether the finder search saw any finder structure at all, so Decode can
// skip the region search outright on blank or near-uniform input.
func DecodeImage(img image.Image) (data []byte, ok, evidence bool) {
	return decodeBitmap(core.BitmapFromImage(img), nil)
}

// decodeBitmap is DecodeImage on an already-converted bitmap, so the rotation
// rungs can resample straight into decoder layout without an image in between.
// A non-nil quit is handed to the finder search, which polls it between its
// binarization passes and abandons the remaining retries once it reports true.
func decodeBitmap(bm *core.Bitmap, quit func() bool) (data []byte, ok, evidence bool) {
	data, stage, evidence := decodeBitmapFinding(bm, quit, nil)
	return data, stage == readDecoded, evidence
}

// decodeBitmapFinding is decodeBitmap publishing the primary locate geometry
// into f (nil to skip) and reporting the furthest stage the attempt reached
// (readDecoded on success). The quad is recorded in bm's own coordinates; the
// caller converts it to image coordinates when bm is a rotated or cropped
// canvas (finding.toImage).
func decodeBitmapFinding(bm *core.Bitmap, quit func() bool, f *finding) (data []byte, stage readStage, evidence bool) {
	return decodeBitmapFindingTraced(bm, quit, f, nil)
}

func decodeBitmapFindingTraced(bm *core.Bitmap, quit func() bool, f *finding, detail *DiagnosticAttempt) (data []byte, stage readStage, evidence bool) {
	message, stage, evidence := decodeBitmapFindingTracedCapabilities(bm, quit, f, detail, compiledCapabilities())
	return messageTransmission(message), stage, evidence
}

func decodeBitmapFindingTracedOnly(bm *core.Bitmap, quit func() bool, f *finding, detail *DiagnosticAttempt, variant wire.Variant) (data []byte, stage readStage, evidence bool) {
	message, stage, evidence := decodeBitmapFindingTracedCapabilities(bm, quit, f, detail, variant.Mask())
	return messageTransmission(message), stage, evidence
}

func decodeBitmapFindingTracedCapabilities(bm *core.Bitmap, quit func() bool, f *finding, detail *DiagnosticAttempt, capabilities wire.Capabilities) (data *Message, stage readStage, evidence bool) {
	// Ports decodeJABCode/decodeJABCodeEx (NORMAL_DECODE mode) in detector.c.
	detect.BalanceRGB(bm)
	if detail != nil {
		detail.Balanced = bm
	}
	if quit != nil && quit() {
		return nil, readAborted, false
	}
	ch, ok := detect.BinarizerRGBUntil(bm, nil, quit)
	if !ok {
		return nil, readAborted, false
	}
	if detail != nil {
		detail.InitialChannels = ch
	}
	stage = readNoFinders
	d := &detect.PrimaryDetector{BM: bm, Ch: ch, Mode: detect.IntensiveDetect, Quit: quit}
	if detail != nil {
		d.Trace = &detail.DetectorTrace
	}
	wantedFinders := finderFamiliesForCapabilities(capabilities)
	foundFinders := d.LocateFinderFamilies(wantedFinders)
	return decodeLocatedDetector(d, foundFinders, f, detail, capabilities)
}

func decodeBitmapFindingGPUCapabilities(
	quit func() bool,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
	session *detect.GPUDecodeSession,
	level int,
) (data *Message, stage readStage, evidence bool, handled bool, remaining wire.Capabilities) {
	if session == nil {
		return nil, readNoFinders, false, false, capabilities
	}
	// A level that holds one of the pyramid's hypotheses releases the levels
	// waiting for its verdict on every return.
	defer func() { session.SettleHypothesis(level, data != nil && stage == readDecoded) }()
	if detail != nil {
		return decodeGPUDiagnosedLevel(quit, f, detail, capabilities, session, level)
	}
	remaining = capabilities
	wantedFinders := finderFamiliesForCapabilities(capabilities)
	priorStage := readNoFinders
	priorEvidence := false
	// secondWeighedOnDevice records that a device pass already ran the second
	// family on this level, so a level it left unjudged goes to the CPU route
	// rather than running the same search on the device again.
	secondWeighedOnDevice := false
	if capabilities&currentFamilyCapabilities != 0 {
		variants, variantCount := currentObservationVariants(capabilities)
		if variantCount > 0 {
			d, batch, release, batchErr := session.DecodeLevelCurrentBatch(
				level, variants[:variantCount], nil, detect.FinderFamilyCurrent.Mask(),
				detect.IntensiveDetect, quit,
			)
			// A batch that failed or declined gave no verdict, so the level
			// restarts on the CPU route from the host's own image. Nothing
			// comes back from the device for it.
			if batchErr != nil || d == nil {
				return nil, readNoFinders, false, false, capabilities
			}
			data, stage, evidence, decisive := decodeGPUPrimaryBatch(
				d, batch.Attempts, batch.Weighed, f, capabilities, detect.FinderFamilyCurrent,
			)
			levelCorrected := slices.ContainsFunc(batch.Attempts,
				func(attempt detect.PrimaryBatchAttempt) bool { return attempt.Result.PayloadOK })
			if levelCorrected {
				session.SettleHypothesis(level, decisive && stage == readDecoded)
			}
			if decisive && (stage == readDecoded || stage == readAborted ||
				!wantedFinders.Has(detect.FinderFamilyBSI)) {
				release()
				return data, stage, evidence, true, 0
			}
			if session.CurrentPyramidCorrected() && !levelCorrected {
				// Historical work waits for the whole current pyramid to fail.
				// LDPC success stopped it from being recorded, but a correction can
				// still fail its final parse or its docked tree, so this level
				// waits for every corrected level's verdict and goes on as if
				// nothing had corrected only when none became a message.
				release()
				if session.AwaitHypotheses() || quit != nil && quit() {
					return nil, stage, evidence, true, 0
				}
			} else if session.HistoricalPassCovers(level) {
				// The pyramid's historical pass holds this level's answer. Beside a
				// current hypothesis the historical route reads it while this level
				// goes on to its CPU searches. Without one, that answer is the
				// level's only evidence, so the level waits for it. A family the
				// pass neither judged nor found anything in falls to the level's
				// own locate below, once every level the pass did return attempts
				// for has failed to read them.
				if len(batch.Attempts) != 0 || session.CurrentPyramidBatchHasWork() {
					release()
					return nil, stage, evidence, true, 0
				}
				historical, historicalRelease, err := session.TakeHistoricalLevel(level)
				secondWeighedOnDevice = true
				if err == nil {
					release()
					d, release, batch.Second = historical.Detector, historicalRelease, historical.Second
					if !batch.Second.Weighed && len(batch.Second.Attempts) == 0 {
						release()
						if session.AwaitHypotheses() || quit != nil && quit() {
							return nil, stage, evidence, true, 0
						}
					}
				}
			} else if len(batch.Attempts) == 0 && session.CurrentPyramidBatchHasWork() {
				release()
				return nil, stage, evidence, true, 0
			}
			// The stage and evidence the batch reached are this level's, decisive
			// or not: narrowing takes the family away from the level's own
			// locate, so nothing else will report them.
			priorStage, priorEvidence = stage, evidence
			// The second family is the historical pass's answer, which a level
			// takes only where the current pyramid corrected nothing. A level it
			// did not weigh keeps the ordinary fallback below.
			if bsiData, bsiStage, bsiEvidence, tried := decodeGPUSecondFamilyBatch(
				d, batch, wantedFinders, f, capabilities,
			); tried {
				priorEvidence = priorEvidence || bsiEvidence
				if bsiData != nil {
					release()
					return bsiData, bsiStage, priorEvidence, true, 0
				}
				if bsiStage != readNoFinders {
					priorStage = bsiStage
				}
			}
			release()
			var host bool
			wantedFinders, remaining, host = levelLocateAfterBatch(
				wantedFinders, capabilities, batch,
			)
			if host {
				return nil, priorStage, priorEvidence, false, remaining
			}
			if quit != nil && quit() {
				return nil, readAborted, priorEvidence, true, 0
			}
		}
	}
	if wantedFinders == 0 {
		return nil, priorStage, priorEvidence, true, 0
	}
	if secondWeighedOnDevice {
		return nil, priorStage, priorEvidence, false, remaining
	}
	data, stage, evidence, weighed := decodeGPUSecondFamilyLevel(session, level, quit, f, capabilities)
	stage = max(stage, priorStage)
	evidence = evidence || priorEvidence
	if !weighed {
		return nil, stage, evidence, false, remaining
	}
	return data, stage, evidence, true, 0
}

// decodeGPUSecondFamilyLevel weighs the second family on a level no device
// pass has run it on, in that family's own resident batch. weighed is false
// where the device gave no verdict, an error or a family the batch did not
// judge, and the level then reads that family on the CPU route.
func decodeGPUSecondFamilyLevel(
	session *detect.GPUDecodeSession,
	level int,
	quit func() bool,
	f *finding,
	capabilities wire.Capabilities,
) (data *Message, stage readStage, evidence bool, weighed bool) {
	historical, count := historicalObservationVariants(capabilities)
	wanted := detect.FinderFamilyBSI.Mask()
	d, batch, release, err := session.DecodeLevelCurrentBatch(
		level, nil, historical[:count], wanted, detect.IntensiveDetect, quit,
	)
	if err != nil || d == nil {
		return nil, readNoFinders, false, false
	}
	defer release()
	return decodeGPUSecondFamilyBatch(d, batch, wanted, f, capabilities)
}

// decodeGPUDiagnosedLevel is the diagnostic read of one level on the batched
// device route. It runs the ordinary read's batch with both finder families
// at once, as one locate covers both on the host, and records each pass the
// batch weighed with its images, and the finder and grid overlays the device
// draws over its own frame. A family the device leaves unjudged hands the
// level to the CPU route, whose host trace then describes the attempt.
func decodeGPUDiagnosedLevel(
	quit func() bool,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
	session *detect.GPUDecodeSession,
	level int,
) (data *Message, stage readStage, evidence bool, handled bool, remaining wire.Capabilities) {
	variants, variantCount := currentObservationVariants(capabilities)
	historical, historicalCount := historicalObservationVariants(capabilities)
	families := finderFamiliesForCapabilities(capabilities)
	if variantCount == 0 {
		families &^= detect.FinderFamilyCurrent.Mask()
	}
	if historicalCount == 0 {
		families &^= detect.FinderFamilyBSI.Mask()
	}
	if families == 0 {
		return nil, readNoFinders, false, false, capabilities
	}
	// The batch's first input is also the attempt's balanced image.
	images := detect.BatchImages{
		Inputs:     detail.wants("input") || detail.wants("balanced"),
		Thresholds: detail.wants("threshold_masks"),
		// The secondary's report line needs none of its grids; its images do.
		Secondaries: slices.ContainsFunc([]string{
			"metadata_sampled", "sampled", "palette", "classified", "sampled_vs_classified",
		}, detail.wants),
		Pictures: detail.pictures,
	}
	d, batch, diagnostics, release, err := session.DecodeLevelBatchDiagnosed(
		level, variants[:variantCount], historical[:historicalCount], families,
		detect.IntensiveDetect, quit, images,
	)
	if err != nil || d == nil {
		return nil, readNoFinders, false, false, capabilities
	}
	defer release()
	stage = readNoFinders
	if families.Has(detect.FinderFamilyCurrent) {
		data, stage, evidence, _ = decodeGPUPrimaryBatchTraced(
			d, batch.Attempts, batch.Weighed, f, capabilities, detect.FinderFamilyCurrent, detail,
		)
		if data == nil && !batch.Weighed {
			remaining |= capabilities & currentFamilyCapabilities
		}
	}
	if data == nil && families.Has(detect.FinderFamilyBSI) {
		bsiData, bsiStage, bsiEvidence, tried := decodeGPUSecondFamilyBatch(
			d, batch, families, f, capabilities,
		)
		evidence = evidence || bsiEvidence
		switch {
		case bsiData != nil:
			data, stage = bsiData, bsiStage
			var published *detect.BatchGridKey
			if f != nil {
				published = &f.attempt
			}
			traceHistoricalSecondaries(detail, batch.Second.Attempts, diagnostics, published, capabilities)
		case tried:
			stage = max(stage, bsiStage)
			traceHistoricalSecondaries(detail, batch.Second.Attempts, diagnostics, nil, capabilities)
		default:
			remaining |= capabilities & (wire.BSI.Mask() | wire.PreV2C.Mask())
		}
	}
	if data == nil && remaining != 0 {
		*detail = DiagnosticAttempt{Route: detail.Route, wantImage: detail.wantImage, pictures: detail.pictures}
		return nil, stage, evidence, false, remaining
	}
	recordBatchDiagnostics(d, detail, batch, diagnostics, families, f, capabilities)
	return data, stage, evidence, true, 0
}

// recordBatchDiagnostics fills detail from a diagnosed batch: the passes it
// weighed with the images the diagnostic writes, the quad it sampled with the
// module grid the device sampled there, and the finder and grid overlays it
// writes, drawn on the device over the frame it holds.
func recordBatchDiagnostics(
	d *detect.PrimaryDetector,
	detail *DiagnosticAttempt,
	batch detect.PrimaryBatch,
	diagnostics detect.BatchDiagnostics,
	families detect.FinderFamilySet,
	f *finding,
	capabilities wire.Capabilities,
) {
	detail.Batched = true
	detail.DetectorTrace.RejectCounts = diagnostics.RejectCounts
	detail.DetectorTrace.Rejections = diagnostics.Rejections
	passes := diagnostics.Passes
	for _, pass := range passes {
		detail.Detector.Passes = append(detail.Detector.Passes, pass.Stats)
		var input, thresholds image.Image
		if pass.Input != nil {
			input = pass.Input
		}
		if pass.Thresholds != nil {
			thresholds = pass.Thresholds
		}
		detail.PassInputs = append(detail.PassInputs, input)
		detail.PassThresholds = append(detail.PassThresholds, thresholds)
		detail.DetectorTrace.FinderPasses = append(detail.DetectorTrace.FinderPasses, pass.Trace)
	}
	active, sampled := d.ActiveFinderFamily()
	if sampled && len(d.FPs) >= 4 {
		detail.Finders = append([]detect.FinderPattern(nil), d.FPs[:4]...)
		detail.FindersFamily = active
	}
	detail.PrintDetected = d.PrintDetected()
	frame := image.Rect(0, 0, d.BM.Width, d.BM.Height)
	// An overlay the diagnostic does not write is recorded without an image, so
	// the report still numbers it as a full run does.
	drawOverlay := func(name, stage string, paint func(*overlay.Segments)) {
		if detail.Overlays == nil {
			detail.Overlays = make(map[string]image.Image)
		}
		if !detail.wants(stage) {
			detail.Overlays[name] = nil
			return
		}
		segments := &overlay.Segments{Frame: frame}
		paint(segments)
		img, err := d.DrawOverlay(segments.List)
		if err != nil {
			delete(detail.Overlays, name)
			return
		}
		detail.Overlays[name] = img
	}
	finalOf := func(family detect.FinderFamily) []detect.FinderPattern {
		if !sampled || active != family {
			return nil
		}
		return detail.Finders
	}
	drawFinders := func(name string, family detect.FinderFamily, quad []detect.FinderPattern) {
		drawOverlay(name, "finders", func(s *overlay.Segments) {
			find := overlay.Finders{Quad: quad, Final: finalOf(family)}
			for i := len(passes) - 1; i >= 0; i-- {
				pass := passes[i]
				stats, ran := pass.Stats.FinderFamilyPassStats, pass.Trace.Families.Has(family)
				if family == detect.FinderFamilyBSI {
					stats, ran = pass.Stats.BSIFamilyStats()
				}
				if ran {
					find.Quad = pass.Trace.Finders[family]
					find.Stats, find.Cands = stats.Scans, stats.Candidates
					for _, scan := range pass.Trace.Scans {
						if scan.Family == family {
							find.Scans = append(find.Scans, scan)
						}
					}
					break
				}
			}
			overlay.DrawFinders(s, find)
		})
	}
	if families.Has(detect.FinderFamilyCurrent) {
		var quad []detect.FinderPattern
		if len(batch.Attempts) > 0 {
			quad = batch.Attempts[0].Patterns[:]
		}
		drawFinders("finders", detect.FinderFamilyCurrent, quad)
	}
	if families.Has(detect.FinderFamilyBSI) {
		var quad []detect.FinderPattern
		if batch.Second.Have {
			quad = batch.Second.Patterns[:]
		}
		drawFinders("bsi_finders", detect.FinderFamilyBSI, quad)
	}
	for i, secondary := range detail.Secondaries {
		if !secondary.HasTransform {
			continue
		}
		drawOverlay(SecondaryOverlayName(i, "finders"), "finders", func(s *overlay.Segments) {
			overlay.DrawFinders(s, overlay.Finders{Cands: secondary.Patterns, Quad: secondary.Patterns})
		})
		drawOverlay(SecondaryOverlayName(i, "grid"), "grid", func(s *overlay.Segments) {
			overlay.DrawGrid(s, secondary.Transform, secondary.Side)
		})
	}
	if f != nil && f.located {
		detail.Transform = core.PerspectiveTransform(f.quad[0], f.quad[1], f.quad[2], f.quad[3], f.side)
		detail.HasTransform = true
		drawOverlay("grid", "grid", func(s *overlay.Segments) {
			overlay.DrawGrid(s, detail.Transform, f.side)
		})
		attempts := batch.Attempts
		if f.family == detect.FinderFamilyBSI {
			attempts = batch.Second.Attempts
		}
		if recordBatchSample(detail, attempts, diagnostics, f, capabilities) {
			drawOverlay("channel_offsets", "channel_offsets", func(s *overlay.Segments) {
				overlay.DrawChannelOffsets(s, detail.Transform, f.side, detail.ChannelOffsets)
			})
		}
		for i, alignment := range detail.Alignments {
			if alignment.HasMarks() {
				drawOverlay(AlignmentImageName(i), "alignment", func(s *overlay.Segments) {
					overlay.DrawAlignment(s, alignment)
				})
			}
		}
	}
}

// SecondaryOverlayName identifies a docked symbol's finished image.
func SecondaryOverlayName(index int, stage string) string {
	return fmt.Sprintf("secondary%02d_%s", index+1, stage)
}

// AlignmentImageName names an attempt's index-th alignment image, the stage
// its overlay is written under: the first is plain, later ones are numbered.
func AlignmentImageName(index int) string {
	if index == 0 {
		return "alignment"
	}
	return fmt.Sprintf("alignment%02d", index+1)
}

// recordBatchSample reports the attempt the read published, among its family's
// attempts, as a host attempt reports its sample: its side and weakest corner,
// and the module grid the device sampled at its quad with the channel offsets
// it sampled with. For the current family it adds the host's traced
// interpretation of that grid under each current variant in turn, the walk
// the staged route made of the same device sample. A variant whose direct
// sample does not decode reports the alignment search the device ran for it
// and walks its resample, as the staged route's fallback did. The walk ends at
// the published message's slot, or covers every variant if the batch found
// only geometry. It reports whether the channel offsets were measured.
func recordBatchSample(
	detail *DiagnosticAttempt,
	attempts []detect.PrimaryBatchAttempt,
	diagnostics detect.BatchDiagnostics,
	f *finding,
	capabilities wire.Capabilities,
) (offsets bool) {
	if !f.batched {
		return false
	}
	find := func(key detect.BatchGridKey) int {
		return slices.IndexFunc(attempts, func(attempt detect.PrimaryBatchAttempt) bool {
			return attempt.GridKey() == key
		})
	}
	index := find(f.attempt)
	if index < 0 {
		return false
	}
	published := attempts[index]
	detail.Side = published.Side
	detail.FinderCorner = published.Corner
	// Every variant of a geometry reads the same direct sample, so the
	// published attempt's direct partner names it either way.
	directKey := published.GridKey()
	directKey.AlignmentRetry = false
	if published.PrintDetected {
		detail.ChannelOffsets, offsets = diagnostics.ChannelOffsets[directKey]
	}
	partner := find(directKey)
	if partner < 0 {
		return offsets
	}
	grid := diagnostics.Grids[directKey]
	if grid == nil {
		return offsets
	}
	detail.Sampled = grid
	// The staged route read the historical families' modules without a trace,
	// so their report ends at the sample.
	if published.Family != detect.FinderFamilyCurrent {
		return offsets
	}
	base := core.DecodedSymbol{SideSize: attempts[partner].Side}
	for i, pattern := range published.Patterns {
		base.PatternPositions[i] = pattern.Center
		base.ModuleSize += pattern.ModuleSize / 4
	}
	host := &detect.PrimaryDetector{}
	variants, count := currentObservationVariants(capabilities)
	for _, variant := range variants[:count] {
		direct := slices.IndexFunc(attempts, func(attempt detect.PrimaryBatchAttempt) bool {
			return attempt.Geometry == published.Geometry && attempt.Variant == variant && !attempt.AlignmentRetry
		})
		if direct < 0 {
			continue
		}
		traceStart := primaryTraceCount(detail)
		symbol := base
		symbol.WireVariant = variant
		decoded := decodePrimaryAttempt(host, grid, &symbol, detail, nil) == core.Success
		slot := attempts[direct].Slot
		winner := f.payload != nil && slot == published.Slot
		publishedRetry := winner && published.AlignmentRetry
		if !decoded || publishedRetry {
			walkBatchAlignment(host, detail, &symbol, attempts, diagnostics, slot, publishedRetry)
		}
		normalizeCurrentVariant(&symbol, detail, capabilities, traceStart)
		if winner {
			return offsets
		}
	}
	return offsets
}

// walkBatchAlignment reports the alignment search the device ran beside the
// direct attempt in slot, once the host's walk of that attempt's sample has
// failed with its side version read, and walks the resample where the search
// produced one. The resample the read published is reported whatever the
// host read.
func walkBatchAlignment(
	host *detect.PrimaryDetector,
	detail *DiagnosticAttempt,
	symbol *core.DecodedSymbol,
	attempts []detect.PrimaryBatchAttempt,
	diagnostics detect.BatchDiagnostics,
	slot int,
	published bool,
) {
	sv := symbol.Meta.SideVersion
	read := sv.X >= 1 && sv.X <= spec.MaxSideVersion && sv.Y >= 1 && sv.Y <= spec.MaxSideVersion
	if !read && !published {
		return
	}
	key := detect.BatchGridKey{Family: detect.FinderFamilyCurrent, Slot: slot, AlignmentRetry: true}
	searched := diagnostics.Alignments[key]
	if searched == nil {
		return
	}
	trace := *searched
	retry := slices.IndexFunc(attempts, func(attempt detect.PrimaryBatchAttempt) bool {
		return attempt.GridKey() == key
	})
	if retry >= 0 {
		trace.Matrix = diagnostics.Grids[key]
	}
	// The device says only that it prepared no grid; the metadata the host
	// read from the same sample says why, where the host search would have.
	if trace.Grid == (image.Point{}) && read {
		switch {
		case sv.X < tables.FirstAlignmentVersion && sv.Y < tables.FirstAlignmentVersion:
			trace.Reason = "side version has no alignment grid"
		case symbol.Meta.DefaultMode:
			trace.Reason = "default-mode side confirmation failed"
		}
	}
	detail.Alignments = append(detail.Alignments, &trace)
	if trace.Matrix == nil {
		return
	}
	side := attempts[retry].Side
	symbol.SideSize = side
	symbol.Meta.SideVersion = image.Pt(spec.SizeToVersion(side.X), spec.SizeToVersion(side.Y))
	decodePrimaryAttempt(host, trace.Matrix, symbol, detail, nil)
}

type gpuPrimaryMessageCandidate struct {
	message     *Message
	attempt     detect.PrimaryBatchAttempt
	evidence    core.PrimaryEvidence
	secondaries []DiagnosticSecondary
}

// decodeGPUPrimaryBatch reads one family's attempts out of a resident batch.
// weighed is that family's verdict flag: an empty batch says "no finders" only
// where the batch weighed the whole retry graph, since one that skipped a pass
// or a colour mode it cannot interpret has not looked, and the level must
// still read the family elsewhere.
func decodeGPUPrimaryBatch(
	d *detect.PrimaryDetector,
	attempts []detect.PrimaryBatchAttempt,
	weighed bool,
	f *finding,
	capabilities wire.Capabilities,
	family detect.FinderFamily,
) (*Message, readStage, bool, bool) {
	return decodeGPUPrimaryBatchTraced(d, attempts, weighed, f, capabilities, family, nil)
}

func decodeGPUPrimaryBatchTraced(
	d *detect.PrimaryDetector,
	attempts []detect.PrimaryBatchAttempt,
	weighed bool,
	f *finding,
	capabilities wire.Capabilities,
	family detect.FinderFamily,
	detail *DiagnosticAttempt,
) (data *Message, stage readStage, evidence bool, decisive bool) {
	if d == nil || d.Quitting() {
		return nil, readAborted, false, true
	}
	stage = readNoFinders
	if len(attempts) == 0 {
		return nil, stage, false, weighed
	}
	stage = readSampled
	evidence = true
	// The prepared pyramid transfers only the device-selected attempt. It can
	// be an alignment retry without its failed direct partner; LDPC success is
	// the admission contract, so parse that result directly.
	if len(attempts) == 1 && attempts[0].Result.PayloadOK {
		candidate, ok := decodeGPUPrimaryMessageAttemptTraced(d, attempts[0], capabilities, detail != nil)
		if ok {
			d.PublishPrimaryBatchAttempt(candidate.attempt, family)
			if f != nil {
				f.locateFromBatch(candidate.attempt, family)
				f.payload = cloneMessage(candidate.message)
			}
			if detail != nil {
				detail.Secondaries = candidate.secondaries
			}
			return candidate.message, readDecoded, evidence, true
		}
		if detail != nil && attempts[0].AlignmentRetry {
			detail.Secondaries = candidate.secondaries
		}
	}
	candidates := make([]gpuPrimaryMessageCandidate, 0, len(attempts))
	alignment := make(map[int]detect.PrimaryBatchAttempt, len(attempts)/2)
	for _, attempt := range attempts {
		if attempt.AlignmentRetry {
			alignment[attempt.Slot] = attempt
		}
	}
	for _, attempt := range attempts {
		if attempt.AlignmentRetry {
			continue
		}
		if d.Quitting() {
			return nil, readAborted, evidence, true
		}
		candidate, ok := decodeGPUPrimaryMessageAttemptTraced(d, attempt, capabilities, detail != nil)
		if detail != nil {
			detail.Secondaries = append(detail.Secondaries, candidate.secondaries...)
		}
		if ok {
			candidates = append(candidates, candidate)
			continue
		}
		if retry, have := alignment[attempt.Slot]; have {
			if candidate, ok = decodeGPUPrimaryMessageAttemptTraced(d, retry, capabilities, detail != nil); ok {
				candidates = append(candidates, candidate)
			}
			if detail != nil {
				detail.Secondaries = append(detail.Secondaries, candidate.secondaries...)
			}
		}
	}
	// A batch that located and sampled but produced no complete message is not
	// an answer. It used to be treated as one where the device had run the
	// payload chain, which suppressed this level's own locate on the strength of
	// a failure; a multi-symbol code the ladder decodes was lost that way as soon
	// as the batch's geometry started working. Only a complete message ends the
	// level's search.
	if len(candidates) == 0 {
		// The batch located and sampled a quad it could not turn into a
		// message. That geometry is the seeded and region routes' seed, and it
		// is already in the result batch, so publishing it here costs no
		// transfer and is the evidence the level's own locate used to leave.
		publishBatchGeometry(f, attempts, family)
		return nil, stage, evidence, false
	}
	winner, ambiguous := selectGPUPrimaryMessage(candidates)
	if ambiguous {
		return nil, readSampled, evidence, true
	}
	selected := candidates[winner]
	d.PublishPrimaryBatchAttempt(selected.attempt, family)
	if f != nil {
		f.locateFromBatch(selected.attempt, family)
		f.payload = cloneMessage(selected.message)
	}
	if detail != nil {
		detail.Secondaries = selected.secondaries
	}
	return selected.message, readDecoded, evidence, true
}

// publishBatchGeometry records the first located quad of a batch that produced
// no message, so a level whose family the batch has taken still seeds the
// routes that read a finding.
func publishBatchGeometry(
	f *finding,
	attempts []detect.PrimaryBatchAttempt,
	family detect.FinderFamily,
) {
	if f == nil || f.located {
		return
	}
	for _, attempt := range attempts {
		if attempt.AlignmentRetry || attempt.Side.X <= 0 || attempt.Side.Y <= 0 {
			continue
		}
		f.locateFromBatch(attempt, family)
		return
	}
}

// decodeGPUPrimaryMessageAttempt interprets one batch attempt's device result
// into a complete message, reporting whether it produced one. Whether the
// device answered at all used to be reported beside that and is not: only a
// complete message ends a level's search, so a decline and an answered failure
// lead to the same place.
func decodeGPUPrimaryMessageAttempt(
	d *detect.PrimaryDetector,
	attempt detect.PrimaryBatchAttempt,
	capabilities wire.Capabilities,
) (gpuPrimaryMessageCandidate, bool) {
	return decodeGPUPrimaryMessageAttemptTraced(d, attempt, capabilities, false)
}

func decodeGPUPrimaryMessageAttemptTraced(
	d *detect.PrimaryDetector,
	attempt detect.PrimaryBatchAttempt,
	capabilities wire.Capabilities,
	traceSecondaries bool,
) (gpuPrimaryMessageCandidate, bool) {
	symbol, ok := batchAttemptSymbol(attempt, capabilities)
	if !ok {
		return gpuPrimaryMessageCandidate{}, false
	}
	if attempt.Result.SecondariesComplete {
		message, ok := decodeResidentSymbols(symbol, attempt.Result.Secondaries)
		if !ok {
			return gpuPrimaryMessageCandidate{}, false
		}
		return gpuPrimaryMessageCandidate{
			message:  cloneMessage(message),
			attempt:  attempt,
			evidence: attempt.Result.Evidence,
		}, true
	}
	if attempt.Variant == wire.BSI || attempt.Variant == wire.PreV2C {
		return gpuPrimaryMessageCandidate{}, false
	}
	symbols := make([]core.DecodedSymbol, maxSymbolNumber)
	symbols[0] = symbol
	// Locating a secondary walks the masks, so the deferred channels have to
	// be materialized here too, not just the balanced image.
	if symbol.Meta.DockedPosition != 0 && (!d.EnsureBalanced() || !d.EnsureChannels()) {
		return gpuPrimaryMessageCandidate{}, false
	}
	var detail *DiagnosticAttempt
	if traceSecondaries && symbol.Meta.DockedPosition != 0 {
		detail = &DiagnosticAttempt{}
	}
	message, ok := decodeSymbolsTraced(d.Balanced, d.Ch, symbols, 1, detail)
	var secondaries []DiagnosticSecondary
	if detail != nil {
		secondaries = detail.Secondaries
	}
	if !ok {
		return gpuPrimaryMessageCandidate{secondaries: secondaries}, false
	}
	return gpuPrimaryMessageCandidate{
		message:     cloneMessage(message),
		attempt:     attempt,
		evidence:    attempt.Result.Evidence,
		secondaries: secondaries,
	}, true
}

// batchAttemptSymbol is the primary symbol a batch attempt decoded, built from
// the device's result alone, or false where the device decoded none.
func batchAttemptSymbol(
	attempt detect.PrimaryBatchAttempt,
	capabilities wire.Capabilities,
) (core.DecodedSymbol, bool) {
	matrix := &core.Bitmap{Width: attempt.Side.X, Height: attempt.Side.Y, Channels: 1}
	symbol := core.DecodedSymbol{
		WireVariant: attempt.Variant,
		Index:       0,
		HostIndex:   0,
		SideSize:    attempt.Side,
	}
	for i, pattern := range attempt.Patterns {
		symbol.PatternPositions[i] = pattern.Center
		symbol.ModuleSize += pattern.ModuleSize / 4
	}
	if ret, handled := decode.DecodePrimaryResult(attempt.Result, matrix, &symbol); !handled ||
		ret != core.Success {
		return symbol, false
	}
	normalizeCurrentVariant(&symbol, nil, capabilities, 0)
	return symbol, true
}

// decodeResidentSymbols accepts only the breadth-first order the device queue
// can prove from each host's dock mask. It performs the temporary final message
// interpretation, but never asks for pixels, masks or a sampled module grid.
func decodeResidentSymbols(
	primary core.DecodedSymbol,
	secondaries []core.DecodedSymbol,
) (*Message, bool) {
	if len(secondaries) >= maxSymbolNumber {
		return nil, false
	}
	symbols := make([]core.DecodedSymbol, 1, 1+len(secondaries))
	symbols[0] = primary
	next := 1
	for host := 0; host < len(symbols); host++ {
		docked := symbols[host].Meta.DockedPosition
		for position, mask := range [...]int{0x08, 0x04, 0x02, 0x01} {
			if docked&mask == 0 {
				continue
			}
			if next > len(secondaries) {
				return nil, false
			}
			secondary := secondaries[next-1]
			// HostPosition is the secondary's own side facing its host, which
			// is opposite the side the host docks it on: top and bottom,
			// left and right.
			if secondary.Index != next || secondary.HostIndex != host ||
				secondary.HostPosition != position^1 ||
				secondary.WireVariant != primary.WireVariant ||
				!spec.ValidSideSize(secondary.SideSize.X) ||
				!spec.ValidSideSize(secondary.SideSize.Y) || len(secondary.Data) == 0 {
				return nil, false
			}
			symbols = append(symbols, secondary)
			next++
		}
	}
	if next != len(secondaries)+1 {
		return nil, false
	}
	bits := append([]byte(nil), primary.Data...)
	for _, secondary := range secondaries {
		bits = append(bits, secondary.Data...)
	}
	message, ok := decode.DecodeMessageVariant(bits, primary.WireVariant)
	if !ok {
		return nil, false
	}
	message.Symbols = symbolInfos(symbols)
	return &message, true
}

// selectGPUPrimaryMessage accepts parse order only when every complete message
// agrees. A disagreement needs one attempt whose physical and correction
// evidence strictly dominates every attempt carrying another message.
func selectGPUPrimaryMessage(candidates []gpuPrimaryMessageCandidate) (winner int, ambiguous bool) {
	if len(candidates) < 2 {
		return 0, false
	}
	allSame := true
	for i := 1; i < len(candidates); i++ {
		allSame = allSame && equalMessages(candidates[0].message, candidates[i].message)
	}
	if allSame {
		return 0, false
	}
	winner = -1
	for i := range candidates {
		dominates := true
		for j := range candidates {
			if i == j || equalMessages(candidates[i].message, candidates[j].message) {
				continue
			}
			if !candidates[i].evidence.Dominates(candidates[j].evidence) {
				dominates = false
				break
			}
		}
		if !dominates {
			continue
		}
		if winner >= 0 && !equalMessages(candidates[winner].message, candidates[i].message) {
			return -1, true
		}
		if winner < 0 {
			winner = i
		}
	}
	if winner < 0 {
		return -1, true
	}
	return winner, false
}

func decodeGPUDetectorCapabilities(
	d *detect.PrimaryDetector,
	foundFinders detect.FinderFamilySet,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
) (data *Message, stage readStage, evidence bool) {
	if detail != nil {
		detail.Balanced = d.BM
		if len(detail.DetectorTrace.PassChannels) > 0 {
			detail.InitialChannels = detail.DetectorTrace.PassChannels[0]
		}
	}
	return decodeLocatedDetector(d, foundFinders, f, detail, capabilities)
}

// decodeRouteFindingCapabilities reads one region crop on the CPU. There is no
// device path here any more: the resident route canvas existed to rotate a
// level, and a crop that is never rotated is just pixels the CPU already has.
func decodeRouteFindingCapabilities(
	cpuImage func() image.Image,
	quit func() bool,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
) (data *Message, stage readStage, evidence bool) {
	release, ok := acquireCPURouteBody(quit)
	if !ok {
		return nil, readAborted, false
	}
	defer release()
	return decodeBitmapFindingTracedCapabilities(
		core.BitmapFromImage(cpuImage()),
		quit,
		f,
		detail,
		capabilities,
	)
}

func decodePyramidLevelFindingCapabilities(
	img func() image.Image,
	quit func() bool,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
	session *detect.GPUDecodeSession,
	level int,
) (data *Message, stage readStage, evidence bool) {
	data, stage, evidence, handled, remaining := decodeBitmapFindingGPUCapabilities(
		quit,
		f,
		detail,
		capabilities,
		session,
		level,
	)
	if handled {
		return data, stage, evidence
	}
	if remaining != 0 {
		release, ok := acquireCPURouteBody(quit)
		if !ok {
			return nil, readAborted, evidence
		}
		defer release()
		cpuData, cpuStage, cpuEvidence := decodeBitmapFindingTracedCapabilities(
			core.BitmapFromImage(img()), quit, f, detail, remaining,
		)
		if stage > cpuStage {
			cpuStage = stage
		}
		return cpuData, cpuStage, evidence || cpuEvidence
	}
	return nil, stage, evidence
}

func finderFamiliesForCapabilities(capabilities wire.Capabilities) detect.FinderFamilySet {
	wanted := detect.FinderFamilySet(0)
	if capabilities&currentFamilyCapabilities != 0 {
		wanted |= detect.FinderFamilyCurrent.Mask()
	}
	if capabilities.Has(wire.BSI) || capabilities.Has(wire.PreV2C) {
		wanted |= detect.FinderFamilyBSI.Mask()
	}
	return wanted
}

// narrowAfterCurrentBatch reports the finder families and wire capabilities a
// level's own locate still has to cover once a decisive current-family batch
// has run, from the number of attempts that batch returned.
//
// It drops the current family, which the batch has weighed across the whole
// prepared-pass retry graph, leaving the level's own locate the families the
// batch does not cover.
func narrowAfterCurrentBatch(
	wanted detect.FinderFamilySet,
	capabilities wire.Capabilities,
) (detect.FinderFamilySet, wire.Capabilities) {
	return wanted & detect.FinderFamilyBSI.Mask(),
		capabilities & (wire.BSI.Mask() | wire.PreV2C.Mask())
}

// levelLocateAfterBatch decides what a level does once its resident batch has
// run: which families it still has to weigh, the capabilities those families
// read, and whether the whole level goes to the CPU route instead.
//
// **A batch that did not weigh the whole retry graph sends the level to the
// CPU route**, since the device gave the current family no verdict there.
// **The two families carry separate verdicts.** batch.Weighed covers the
// current family's graph and says nothing about the second's, so the second is
// settled only where the batch weighed that family itself. A decline there is
// incomplete evidence - an invalid or deferred assembly, a dropped fold or pool
// record - and treating it as "no finder" would suppress a decoder family this
// build compiles in.
func levelLocateAfterBatch(
	wanted detect.FinderFamilySet,
	capabilities wire.Capabilities,
	batch detect.PrimaryBatch,
) (families detect.FinderFamilySet, remaining wire.Capabilities, host bool) {
	if !batch.Weighed {
		return 0, capabilities, true
	}
	families, remaining = narrowAfterCurrentBatch(wanted, capabilities)
	if batch.Second.Weighed {
		families = 0
	}
	return families, remaining, false
}

// decodeGPUSecondFamilyBatch reads the second family out of the same batch the
// current one came from, on that family's own verdict. It reports tried false
// where this build has no second family, the read does not want it, or the
// batch did not weigh it - the last of which leaves the family to the level's
// own locate rather than answering for it.
func decodeGPUSecondFamilyBatch(
	d *detect.PrimaryDetector,
	batch detect.PrimaryBatch,
	wanted detect.FinderFamilySet,
	f *finding,
	capabilities wire.Capabilities,
) (data *Message, stage readStage, evidence bool, tried bool) {
	phaseprobe.Markf("level.second_family",
		"wanted=%t weighed=%t have=%t consistent=%t admitted=%#x declined=%#x missing=%d",
		wanted.Has(detect.FinderFamilyBSI), batch.Second.Weighed, batch.Second.Have,
		batch.Second.Consistent, batch.Second.Admitted, batch.Second.Declined,
		batch.Second.Missing)
	if !batch.Second.Weighed || !wanted.Has(detect.FinderFamilyBSI) {
		return nil, readNoFinders, false, false
	}
	_, remaining := narrowAfterCurrentBatch(wanted, capabilities)
	if remaining == 0 {
		return nil, readNoFinders, false, false
	}
	if !batch.Second.Have {
		return nil, readNoFinders, false, true
	}
	if !d.AdoptSecondFamilyBatch(batch.Second) {
		return nil, readSampled, true, true
	}
	data, stage, evidence, _ = decodeGPUPrimaryBatch(
		d,
		batch.Second.Attempts,
		batch.Second.Weighed,
		f,
		remaining,
		detect.FinderFamilyBSI,
	)
	if len(batch.Second.Attempts) == 0 {
		stage = readSampled
		evidence = true
	}
	phaseprobe.Markf("level.second_family.read",
		"decoded=%t stage=%d evidence=%t", data != nil, stage, evidence)
	return data, stage, evidence, true
}

type currentFinderHypothesisResult struct {
	data     *Message
	stage    readStage
	finding  finding
	patterns [4]detect.FinderPattern
	corner   detect.CornerSource
	detail   *DiagnosticAttempt
}

func newCurrentFinderHypothesisDetail(base *DiagnosticAttempt) *DiagnosticAttempt {
	if base == nil {
		return nil
	}
	result := *base
	result.FinalChannels = [3]*core.Bitmap{}
	result.Finders = nil
	result.PrintDetected = false
	result.Side = image.Point{}
	result.Transform = core.Perspective{}
	result.HasTransform = false
	result.ChannelOffsets = [3]core.PointF{}
	result.Sampled = nil
	result.Primary = nil
	result.Alignments = nil
	result.Secondaries = nil
	result.Payload = nil
	result.FinderHypotheses = 0
	result.AmbiguousFinders = false
	return &result
}

func decodeCurrentFinderHypothesis(
	d *detect.PrimaryDetector,
	corner detect.CornerSource,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
) currentFinderHypothesisResult {
	result := currentFinderHypothesisResult{
		stage:  readNoFinders,
		corner: corner,
		detail: newCurrentFinderHypothesisDetail(detail),
	}
	if result.detail != nil {
		result.detail.FinderCorner = corner
	}
	base := core.DecodedSymbol{}
	matrix, currentStage := sampleLocatedPrimaryTraced(
		d,
		detect.FinderFamilyCurrent,
		&base,
		&result.finding,
		result.detail,
	)
	result.stage = currentStage
	if currentStage != readSampled || d.Quitting() {
		finishCurrentFinderHypothesisDetail(d, result.detail)
		return result
	}

	variants, variantCount := currentObservationVariants(capabilities)
	var moduleEvidence decode.ModuleEvidenceCache
	var moduleEvidenceCache *decode.ModuleEvidenceCache
	var alignmentSamples alignmentSampleCache
	var alignmentCache *alignmentSampleCache
	if shareCurrentFamilyEvidence && variantCount > 1 {
		moduleEvidenceCache = &moduleEvidence
		alignmentCache = &alignmentSamples
	}
	for _, variant := range variants[:variantCount] {
		if d.Quitting() {
			break
		}
		traceStart := primaryTraceCount(result.detail)
		symbol := base
		symbol.WireVariant = variant
		variantStage := decodePrimaryMatrixTraced(
			d,
			matrix,
			&symbol,
			result.detail,
			moduleEvidenceCache,
			alignmentCache,
		)
		normalizeCurrentVariant(&symbol, result.detail, capabilities, traceStart)
		if variantStage != readDecoded {
			continue
		}
		symbols := make([]core.DecodedSymbol, maxSymbolNumber)
		symbols[0] = symbol
		// The docked walk locates each secondary in the frame, so it needs the
		// balanced pixels; a code with nothing docked is already fully decoded
		// from its own module grid and must not pay for them.
		if symbol.Meta.DockedPosition != 0 && !d.EnsureBalanced() {
			continue
		}
		data, ok := decodeSymbolsTraced(d.Balanced, d.Ch, symbols, 1, result.detail)
		if !ok {
			continue
		}
		result.data = data
		result.stage = readDecoded
		result.finding.payload = cloneMessage(data)
		break
	}
	finishCurrentFinderHypothesisDetail(d, result.detail)
	return result
}

func finishCurrentFinderHypothesisDetail(d *detect.PrimaryDetector, detail *DiagnosticAttempt) {
	if detail == nil {
		return
	}
	detail.FinalChannels = d.Ch
	detail.Detector = d.Stats
	if len(d.FPs) >= 4 {
		detail.Finders = append([]detect.FinderPattern(nil), d.FPs[:4]...)
		detail.FindersFamily, _ = d.ActiveFinderFamily()
	}
	detail.PrintDetected = d.PrintDetected()
}

// mergeDecodedFinderHypothesis retains the first successful geometry while all
// later successes agree on the full interpreted message. A disagreement is not
// ranked by geometry: hard correction has no payload integrity check, so neither
// result is safe to publish.
func mergeDecodedFinderHypothesis(winner *currentFinderHypothesisResult, candidate currentFinderHypothesisResult) bool {
	if winner.data == nil {
		*winner = candidate
		winner.data = cloneMessage(candidate.data)
		return true
	}
	return equalMessages(winner.data, candidate.data)
}

func commitCurrentFinderHypothesis(
	d *detect.PrimaryDetector,
	f *finding,
	detail *DiagnosticAttempt,
	result currentFinderHypothesisResult,
) {
	if len(d.FPs) >= 4 {
		copy(d.FPs[:4], result.patterns[:])
	}
	if f != nil {
		*f = result.finding
	}
	if detail != nil && result.detail != nil {
		*detail = *result.detail
	}
}

// decodeLocatedDetector interprets an already-located detector: it samples the
// primary symbol, then corrects and interprets the payload for each enabled
// wire variant.
//
// It polls the detector's quit hook only after sampling, never before it. A
// cancelled route still publishes the geometry it located into f, which is what
// the coarsest level feeds to the seeded route; aborting during the locate
// would withhold that seed and hand the read to a lower-priority route. After
// sampling the seed is already published and everything remaining is payload
// work whose result a lost route cannot use.
func decodeLocatedDetector(
	d *detect.PrimaryDetector,
	foundFinders detect.FinderFamilySet,
	f *finding,
	detail *DiagnosticAttempt,
	capabilities wire.Capabilities,
) (data *Message, stage readStage, evidence bool) {
	stage = readNoFinders
	evidence = finderEvidence(d)
	wantHistorical := capabilities.Has(wire.BSI) || capabilities.Has(wire.PreV2C)

	if capabilities&currentFamilyCapabilities != 0 && foundFinders.Has(detect.FinderFamilyCurrent) {
		d.SelectFinderFamily(detect.FinderFamilyCurrent)
		hypotheses := d.FinderQuadHypotheses(detect.FinderFamilyCurrent)
		var winner, best currentFinderHypothesisResult
		haveWinner, haveBest, ambiguous := false, false, false
		tried := 0
		for _, hypothesis := range hypotheses {
			if len(d.FPs) < 4 {
				break
			}
			copy(d.FPs[:4], hypothesis.Patterns[:])
			result := decodeCurrentFinderHypothesis(d, hypothesis.Corner, detail, capabilities)
			tried++
			copy(result.patterns[:], d.FPs[:4])
			if result.stage > stage {
				stage = result.stage
			}
			if !haveBest || result.stage > best.stage {
				best, haveBest = result, true
			}
			if result.stage == readDecoded {
				if !mergeDecodedFinderHypothesis(&winner, result) {
					ambiguous = true
					break
				}
				haveWinner = true
			}
			if d.Quitting() {
				break
			}
		}
		if ambiguous {
			winner.stage = readSampled
			winner.data = nil
			winner.finding.payload = nil
			if winner.detail != nil {
				winner.detail.AmbiguousFinders = true
				winner.detail.FinderHypotheses = tried
			}
			commitCurrentFinderHypothesis(d, f, detail, winner)
			return nil, readSampled, evidence
		}
		if haveWinner {
			if winner.detail != nil {
				winner.detail.FinderHypotheses = tried
			}
			commitCurrentFinderHypothesis(d, f, detail, winner)
			return winner.data, readDecoded, evidence
		}
		if haveBest {
			if best.detail != nil {
				best.detail.FinderHypotheses = tried
			}
			commitCurrentFinderHypothesis(d, f, detail, best)
		}
	}

	if wantHistorical && foundFinders.Has(detect.FinderFamilyBSI) && !d.Quitting() {
		historicalData, historicalStage, historicalEvidence := decodeHistoricalLocated(d, f, detail, capabilities)
		evidence = evidence || historicalEvidence
		if historicalStage == readDecoded {
			return historicalData, readDecoded, evidence
		}
		if historicalStage > stage {
			stage = historicalStage
		}
	}
	if detail != nil {
		detail.FinalChannels = d.Ch
		detail.Detector = d.Stats
		if len(d.FPs) >= 4 {
			detail.Finders = append([]detect.FinderPattern(nil), d.FPs[:4]...)
			detail.FindersFamily, _ = d.ActiveFinderFamily()
		}
		detail.PrintDetected = d.PrintDetected()
	}
	return nil, stage, evidence
}

// normalizeCurrentVariant gives a low-color observation made under the
// permissive ISO high-color representative its stricter ISO identity when ISO
// is enabled. Both variants use identical physical, palette, PRNG, interleave,
// LDPC and message rules for four and eight colors, so no decode work is
// repeated merely to choose that identity.
func normalizeCurrentVariant(symbol *core.DecodedSymbol, detail *DiagnosticAttempt, capabilities wire.Capabilities, traceStart int) {
	if symbol.WireVariant != wire.ISOHighColor || !capabilities.Has(wire.ISO23634) {
		return
	}
	if symbol.Meta.NC <= 2 {
		symbol.WireVariant = wire.ISO23634
	}
	if detail == nil {
		return
	}
	for i := traceStart; i < len(detail.Primary); i++ {
		if detail.Primary[i].Symbol.WireVariant == wire.ISOHighColor && detail.Primary[i].Symbol.Meta.NC <= 2 {
			detail.Primary[i].Symbol.WireVariant = wire.ISO23634
		}
	}
}

func primaryTraceCount(detail *DiagnosticAttempt) int {
	if detail == nil {
		return 0
	}
	return len(detail.Primary)
}

// finderEvidence reports whether the whole-frame finder search saw any finder structure at
// all - the cheap uniform bailout that lets Decode skip the region search on blank or
// near-uniform input. It gates on raw run-length hits (the n-1-1-1-m seed scan), which
// are rotation-robust: a code produces hundreds at every angle (the rotation gating
// measurement) even when the cross-check survivors collapse, whereas a blank image
// produces almost none. It deliberately does not try to judge orientation - that is the
// coarse search's job; a structured non-code image clears this gate and is then rejected
// by the coarse search finding no orientation with aligned finders.
func finderEvidence(d *detect.PrimaryDetector) bool {
	const minRawHits = 100
	for _, p := range d.Stats.Passes {
		bsi, _ := p.BSIFamilyStats()
		if p.RawHits >= minRawHits || bsi.RawHits >= minRawHits {
			return true
		}
		// A raw-hit count is the host walk's own measure of structure, and a
		// device fold never walks: it selects on the device and publishes the
		// selection, leaving that counter at zero however much it saw. A
		// selected finder pattern survived the cross-check, which is stronger
		// evidence than any number of raw hits, so a published selection counts
		// on its own. Without this a device-located read reports no evidence and
		// Decode skips the region search that the same image gets on the host.
		if selectedFinder(p.Selected) || selectedFinder(bsi.Selected) {
			return true
		}
	}
	return false
}

// selectedFinder reports whether a pass published any finder pattern.
func selectedFinder(selected [4]int) bool {
	for _, found := range selected {
		if found > 0 {
			return true
		}
	}
	return false
}

// observePrimary locates the primary symbol's finder patterns, rectifies and
// samples the symbol, and interprets its metadata - everything up to but
// excluding payload correction. It reports the furthest stage reached:
// readNoFinders, readNoSideSize or readNoSample when the respective step
// failed, readSampled once a matrix was sampled. On readSampled the returned
// observation is non-nil when the metadata interpreted cleanly and nil when
// it did not (symbol.Meta then holds the partial interpretation - the
// alignment-pattern fallback may still use a plausible side version from
// it). A successful locate is published into f (nil to skip) even when a
// later step fails - that geometry is what another pyramid level can resume
// from.
func observePrimary(d *detect.PrimaryDetector, symbol *core.DecodedSymbol, f *finding) (*decode.PrimaryObservation, readStage) {
	return observePrimaryTraced(d, symbol, f, nil)
}

func observePrimaryTraced(d *detect.PrimaryDetector, symbol *core.DecodedSymbol, f *finding, detail *DiagnosticAttempt) (*decode.PrimaryObservation, readStage) {
	matrix, stage := samplePrimaryTraced(d, symbol, f, detail)
	if stage != readSampled {
		return nil, stage
	}
	obs, _ := observePrimaryMatrix(d, matrix, symbol, detail)
	return obs, readSampled
}

// samplePrimaryTraced performs the variant-independent current-family work:
// finder location, perspective construction and one module-grid sample. Wire
// metadata and payload interpretation happen after this boundary, so an
// additive variant mask never repeats image preparation or finder detection.
func samplePrimaryTraced(d *detect.PrimaryDetector, symbol *core.DecodedSymbol, f *finding, detail *DiagnosticAttempt) (*core.Bitmap, readStage) {
	// Ports the detection phase of detectMaster in detector.c.
	if !d.LocateFinders() {
		// Greedy per-type selection located no quad on any pass, but the
		// cross-pass candidate union may still hold a consistent quad (or a
		// consistent triple to complete) - the module-scale-floor case where no
		// single pass survives enough finders to locate. Try the geometric
		// consensus before giving up; a wrong grid it assembles is caught by the
		// palette-coherence admission gate.
		if !d.SelectConsensusQuad() {
			return nil, readNoFinders
		}
	}
	return sampleLocatedPrimaryTraced(d, detect.FinderFamilyCurrent, symbol, f, detail)
}

// sampleLocatedPrimaryTraced performs geometry and sampling from the active
// finder result of an already completed integrated traversal. Family records
// which physical signature owns that geometry; it does not select another
// detector route.
func sampleLocatedPrimaryTraced(d *detect.PrimaryDetector, family detect.FinderFamily, symbol *core.DecodedSymbol, f *finding, detail *DiagnosticAttempt) (*core.Bitmap, readStage) {
	fps := d.FPs

	sideSize := d.SideSize(fps)
	// Per-type finder selection scores each type's best by foundCount with no
	// cross-type geometry, so a noisy capture can let a spurious small-scale
	// cluster win one type and leave the chosen four disagreeing on module scale
	// or not forming a symbol quad (the observed field class A). That surfaces
	// either as an invalid side size or as a plausible-but-wrong side whose
	// degenerate quad samples off the grid, so both route to a geometric
	// consensus over the cross-pass candidate union: first the full
	// four-candidate search, then, when one type has no consistent candidate at
	// all, a consistent-triple search that interpolates the missing corner.
	// Either result is adopted only
	// when it passes the scale-agreement and perspective gates itself, so an
	// already-consistent selection is left untouched and a good quad is never
	// traded for a worse one.
	if sideSize.X == -1 || sideSize.Y == -1 || !detect.ConsistentFinderQuad(fps) {
		if quad, ok := d.SelectFinderQuadByGeometry(); ok {
			copy(fps, quad[:])
			sideSize = d.SideSize(fps)
		} else if quad, ok := d.SelectFinderQuadByInterpolatedTriple(); ok {
			copy(fps, quad[:])
			sideSize = d.SideSize(fps)
		}
	}
	if detail != nil {
		detail.Side = sideSize
	}
	if sideSize.X == -1 || sideSize.Y == -1 {
		return nil, readNoSideSize
	}
	if f != nil {
		for i := range 4 {
			f.quad[i] = fps[i].Center
			f.sizes[i] = fps[i].ModuleSize
		}
		f.side = sideSize
		f.family = family
		f.deg = d.PublishedScanDegrees()
		f.located = true
	}

	pt := core.PerspectiveTransform(fps[0].Center, fps[1].Center, fps[2].Center, fps[3].Center, sideSize)
	if detail != nil {
		detail.Transform = pt
		detail.HasTransform = true
	}
	// A print-level detection samples each channel where its colorant plane
	// actually landed: misregistered planes displace every channel's content
	// from the finder grid, and the offset search recovers the displacement.
	var offsets [3]core.PointF
	if d.PrintDetected() {
		// The search scores whole candidate grids over the frame, so it runs
		// where the pixels are: on the device that is the resident balanced
		// image, and only the score table crosses. A host detector still reads
		// its own bitmap, which is what the ordinary route always did.
		offsets = d.ChannelOffsets(pt, sideSize)
		if detail != nil {
			detail.ChannelOffsets = offsets
		}
	}
	matrix := d.SampleGrid(pt, sideSize, offsets)
	if matrix == nil {
		return nil, readNoSample
	}
	if detail != nil {
		// The diagnostics draw the sample, so recording one is itself a reason
		// to bring a resident grid across.
		d.MaterializeGrid(matrix, core.GridReasonDiagnosticSample)
		detail.Sampled = matrix
	}

	symbol.Index = 0
	symbol.HostIndex = 0
	symbol.SideSize = sideSize
	symbol.ModuleSize = (fps[0].ModuleSize + fps[1].ModuleSize + fps[2].ModuleSize + fps[3].ModuleSize) / 4.0
	for i := range 4 {
		symbol.PatternPositions[i] = fps[i].Center
	}

	return matrix, readSampled
}

// observePrimaryMatrix interprets a sampled matrix's metadata, on the device
// when the detector holds a walker that owns this sample and on the host
// otherwise. A device that declines answers nothing, so the host walk that
// follows sees exactly the inputs it always saw - including the modules, which
// is why the decline is where a resident grid is materialized.
func observePrimaryMatrix(
	d *detect.PrimaryDetector,
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
	detail *DiagnosticAttempt,
) (*decode.PrimaryObservation, int) {
	var trace *decode.PrimaryTrace
	if detail != nil {
		detail.Primary = append(detail.Primary, decode.PrimaryTrace{})
		trace = &detail.Primary[len(detail.Primary)-1]
	}
	if device := d.MetadataDevice(); device != nil {
		if obs, ret, handled := decode.ObservePrimaryOnDevice(device, matrix, symbol, trace); handled {
			obs.UseGrid(d.GridDevice())
			return obs, ret
		}
	}
	if !d.MaterializeGrid(matrix, core.GridReasonMetadataDecline) {
		return nil, core.Failure
	}
	var obs *decode.PrimaryObservation
	var ret int
	if trace == nil {
		obs, ret = decode.ObservePrimary(matrix, symbol)
	} else {
		obs, ret = decode.ObservePrimaryTraced(matrix, symbol, trace)
	}
	obs.UseGrid(d.GridDevice())
	return obs, ret
}

func admitPrimary(obs *decode.PrimaryObservation, detail *DiagnosticAttempt) bool {
	if obs == nil {
		return false
	}
	admitted := obs.AdmitPayloadCorrection()
	if detail != nil && len(detail.Primary) > 0 {
		detail.Primary[len(detail.Primary)-1].AdmissionChecked = true
		detail.Primary[len(detail.Primary)-1].Admitted = admitted
	}
	return admitted
}

// detectPrimary runs a full primary read: the observation (locate, sample,
// metadata), payload correction on it, and the alignment-pattern fallback
// when the finder-pattern read fails. It reports the furthest stage reached
// (readDecoded on success).
func detectPrimary(d *detect.PrimaryDetector, symbol *core.DecodedSymbol, f *finding) readStage {
	return detectPrimaryTraced(d, symbol, f, nil)
}

func detectPrimaryTraced(d *detect.PrimaryDetector, symbol *core.DecodedSymbol, f *finding, detail *DiagnosticAttempt) readStage {
	// Ports detectMaster in detector.c.
	matrix, stage := samplePrimaryTraced(d, symbol, f, detail)
	if stage != readSampled {
		return stage
	}
	return decodePrimaryMatrixTraced(d, matrix, symbol, detail, nil, nil)
}

// decodePrimaryMatrixTraced interprets one shared current-family sample under
// exactly one wire variant, including its variant-specific alignment fallback.
func decodePrimaryMatrixTraced(d *detect.PrimaryDetector, matrix *core.Bitmap, symbol *core.DecodedSymbol, detail *DiagnosticAttempt, moduleCache *decode.ModuleEvidenceCache, alignmentCache *alignmentSampleCache) readStage {
	if decodePrimaryAttempt(d, matrix, symbol, detail, moduleCache) == core.Success {
		return readDecoded
	}

	// if decoding using only finder patterns failed, try decoding using alignment patterns
	sv := symbol.Meta.SideVersion
	if sv.X < 1 || sv.X > 32 || sv.Y < 1 || sv.Y > 32 {
		// The metadata was not fully read (the observation failed before the
		// version was known), so the alignment-pattern geometry would be derived
		// from an unset version and the resample would read out of bounds. Give
		// up instead.
		return readSampled
	}
	symbol.SideSize = image.Pt(spec.VersionToSize(sv.X), spec.VersionToSize(sv.Y))
	// Both halves stay on whichever side the detector lives: the grid is located
	// against the masks where they already are, and each block's colour sampling
	// goes back to wherever the balanced pixels live. A device detector
	// therefore resamples without moving either.
	apMatrix := samplePrimaryByAlignment(
		func(symbol *core.DecodedSymbol, fps []detect.FinderPattern, trace *detect.AlignmentTrace) *core.Bitmap {
			return d.SampleByAlignment(d.SampleBlocks, symbol, fps, trace)
		},
		d.MaterializeGrid, symbol, d.FPs, detail, alignmentCache,
	)
	if apMatrix == nil {
		return readSampled
	}
	if decodePrimaryAttempt(d, apMatrix, symbol, detail, moduleCache) == core.Success {
		return readDecoded
	}
	return readSampled
}

func decodePrimaryAttempt(
	d *detect.PrimaryDetector,
	matrix *core.Bitmap,
	symbol *core.DecodedSymbol,
	detail *DiagnosticAttempt,
	moduleCache *decode.ModuleEvidenceCache,
) int {
	if detail == nil {
		if device := d.PrimaryDevice(); device != nil {
			if ret, handled := decode.DecodePrimaryOnDevice(device, matrix, symbol); handled {
				return ret
			}
		}
	}
	obs, ret := observePrimaryMatrix(d, matrix, symbol, detail)
	if ret != core.Success || obs == nil {
		return core.Failure
	}
	obs.UseDevice(d.PayloadDevice())
	if admitPrimary(obs, detail) {
		return correctPrimaryPayload(obs, moduleCache)
	}
	return core.Failure
}

func correctPrimaryPayload(obs *decode.PrimaryObservation, cache *decode.ModuleEvidenceCache) int {
	res := core.Failure
	if cache != nil {
		res = obs.CorrectPayloadWithCache(cache)
	} else {
		res = obs.CorrectPayload()
	}
	if res == core.Success {
		return res
	}
	return obs.CorrectPayloadMergedPalette()
}
