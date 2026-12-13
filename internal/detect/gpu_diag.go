//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/bits"
	"slices"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/spec"
)

// gpuOverlaySegmentWords is one OverlaySegment as the overlay shaders read it:
// both end points, the thickness and the packed colour.
const gpuOverlaySegmentWords = 6

// gpuOverlayMarkWorkgroup is diag_overlay_mark.wgsl's workgroup width.
const gpuOverlayMarkWorkgroup = 64

// DrawOverlay paints segments over the prepared image of the pass the route
// last balanced and returns the finished image, for `--diag` to write. The
// frame never leaves the device to be drawn on; only the painted image comes
// back, reduced there to DiagPictureMaxSide, and not at all where pictures
// already holds it.
func (resident *gpuResidentBinarizer) DrawOverlay(
	width, height int,
	segments []OverlaySegment,
	pictures *DiagPictures,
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
	out, err := recordDiagPicture(
		resident.device, resident.kernels, recorder, painted, width, height, false, pictures, "download.diag_overlay",
	)
	if err != nil {
		return nil, err
	}
	defer out.release()
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: draw GPU overlay: %w", err)
	}
	return out.finish()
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
// Beside a direct grid it keeps the sampler control, which holds the channel
// offsets the sample used, and beside a resample the alignment search that
// placed its blocks. The historical family's geometries are kept as the
// current family's direct samples are.
//
// The historical family's docked-secondary queue samples every secondary into
// the same working grid, so the capture keeps a record of each secondary the
// queue starts, with the grids it sampled for it.
//
// A retry the device's schedule skips dispatches nothing and leaves in place
// the filter output and masks the pass would have replaced, so the capture
// keeps each pass's preparation word as the schedule wrote it.
type gpuPassCapture struct {
	device        *vulki.Device
	kernels       *gpuDecodeKernels
	images        BatchImages
	width, height int
	prepared      *vulki.Buffer
	inputs        [maxFinderPreparedPasses]*vulki.Buffer
	masks         [maxFinderPreparedPasses]*vulki.Buffer
	finderStats   [maxFinderPreparedPasses]*vulki.Buffer
	finderLists   [maxFinderPreparedPasses]*vulki.Buffer
	rejects       *vulki.Buffer
	rejectKernel  *vulki.Kernel
	rejectBinding *vulki.BindingSet
	direct        [gpuFinderDecisionMaxAlts + 1]*vulki.Buffer
	aligned       [gpuPrimaryResultDirectSlots]*vulki.Buffer
	historical    [gpuFinderDecisionMaxAlts + 1]*vulki.Buffer

	secondaries       *vulki.Buffer
	secondaryKernel   *vulki.Kernel
	secondaryBindings *vulki.BindingSet
}

const (
	gpuDiagRejectCount       = int(FinderStageCount)
	gpuDiagRejectPass        = gpuDiagRejectCount + 1
	gpuDiagRejectAngle       = gpuDiagRejectPass + 1
	gpuDiagRejectPrepared    = gpuDiagRejectAngle + 1
	gpuDiagRejectSelect      = gpuDiagRejectPrepared + 1
	gpuDiagRejectHeader      = gpuDiagRejectSelect + 1
	gpuDiagRejectScore       = gpuDiagRejectHeader + maxRejectionSamples
	gpuDiagRejectIndex       = gpuDiagRejectScore + maxRejectionSamples
	gpuDiagRejectSampleBase  = gpuDiagRejectIndex + maxRejectionSamples
	gpuDiagRejectSampleWords = 17 // 16 walk words and its canonical slot
	gpuDiagRejectLinks       = gpuDiagRejectSampleBase + maxRejectionSamples*gpuDiagRejectSampleWords
)

func (capture *gpuPassCapture) prepareFinderRejections(
	recorder *vulki.Recorder, binarizer *gpuBinarizer, lane *gpuFinderLane,
	pass int, degrees float64,
) error {
	if capture.rejectBinding == nil {
		kernel, err := capture.kernels.diagnosticFinderChainDirectional()
		if err != nil {
			return err
		}
		capacity := gpuFinderDirectionalCapacity(capture.width, capture.height)
		capture.rejects, err = capture.device.NewBuffer(uint64(gpuDiagRejectLinks+capacity) * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU finder rejection records: %w", err)
		}
		capture.rejectKernel = kernel
		bindings := append(lane.directionalBindings(binarizer), vulki.BindBuffer(8, capture.rejects))
		capture.rejectBinding, err = kernel.NewBindings(bindings...)
		if err != nil {
			return fmt.Errorf("jabcode: bind GPU finder rejection records: %w", err)
		}
		if err := recorder.Fill(capture.rejects, 0, uint64(gpuDiagRejectSampleBase)*4, 0); err != nil {
			return fmt.Errorf("jabcode: reset GPU finder rejection records: %w", err)
		}
	}
	if err := recorder.Fill(capture.rejects, uint64(gpuDiagRejectSelect*4), 4, 0); err != nil {
		return err
	}
	if err := recorder.Fill(capture.rejects, uint64(gpuDiagRejectPass*4), 4, uint32(pass)); err != nil {
		return fmt.Errorf("jabcode: label GPU finder rejection pass: %w", err)
	}
	if err := recorder.Fill(capture.rejects, uint64(gpuDiagRejectAngle*4), 4, uint32(degrees)); err != nil {
		return fmt.Errorf("jabcode: label GPU finder rejection direction: %w", err)
	}
	// record has kept whether the pass was prepared before any of its lanes run.
	if err := recorder.Copy(capture.rejects, uint64(gpuDiagRejectPrepared*4), capture.prepared, uint64(pass*4), 4); err != nil {
		return fmt.Errorf("jabcode: label GPU finder rejection preparation: %w", err)
	}
	return recorder.Barrier(capture.rejects)
}

func (capture *gpuPassCapture) readFinderRejections(diag *BatchDiagnostics, passes uint32) error {
	if capture.rejects == nil {
		return nil
	}
	var data [gpuDiagRejectHeader * 4]byte
	phaseprobe.Count("download.diag_finder_rejections", len(data))
	if err := capture.rejects.DownloadAt(0, data[:]); err != nil {
		return fmt.Errorf("jabcode: download GPU finder rejection counters: %w", err)
	}
	for stage := range diag.RejectCounts {
		diag.RejectCounts[stage] = int(binary.LittleEndian.Uint32(data[stage*4:]))
	}
	count := binary.LittleEndian.Uint32(data[gpuDiagRejectCount*4:])
	if count > maxRejectionSamples {
		return fmt.Errorf("jabcode: invalid GPU finder rejection sample count %d", count)
	}
	if count == 0 {
		return nil
	}
	records := make([]byte, int(count)*gpuDiagRejectSampleWords*4)
	phaseprobe.Count("download.diag_finder_rejections", len(records))
	if err := capture.rejects.DownloadAt(uint64(gpuDiagRejectSampleBase*4), records); err != nil {
		return fmt.Errorf("jabcode: download GPU finder rejection samples: %w", err)
	}
	// Only occupied slots cross the bus. Their packed offsets were assigned
	// concurrently, so visit the records in slot order for a repeatable report.
	var offsets [maxRejectionSamples]int
	for at := 0; at < len(records); at += gpuDiagRejectSampleWords * 4 {
		slot := binary.LittleEndian.Uint32(records[at+(gpuDiagRejectSampleWords-1)*4:])
		if slot >= maxRejectionSamples || offsets[slot] != 0 {
			return fmt.Errorf("jabcode: invalid GPU finder rejection slot %d", slot)
		}
		offsets[slot] = at + 1
	}
	for _, offset := range offsets {
		if offset == 0 {
			continue
		}
		record := records[offset-1:]
		word := func(field int) int { return int(int32(binary.LittleEndian.Uint32(record[field*4:]))) }
		pass := word(1)
		if pass < 0 || pass >= maxFinderPreparedPasses || passes&(1<<pass) == 0 {
			return fmt.Errorf("jabcode: GPU finder rejection names unrecorded pass %d", pass)
		}
		r := FinderRejection{
			Stage: FinderStage(word(0)), Pass: bits.OnesCount32(passes & ((1 << pass) - 1)),
			Typ: word(2), Channel: word(3),
			BaseDeg: float64(word(4)), WalkDeg: float64(word(5)),
			Centre: core.Pt(foldFloat(record, 6), foldFloat(record, 7)),
			Module: foldFloat(record, 8), Confirms: word(9), Reason: WalkReject(word(10)),
		}
		for i := range r.Runs {
			r.Runs[i] = word(11 + i)
		}
		diag.Rejections = append(diag.Rejections, r)
	}
	return nil
}

const (
	gpuDiagFinderRowBytes  = gpuRowSummaryWords * 4
	gpuDiagFinderDirBytes  = gpuFinderDirectionalBatchMax * gpuFinderDirectionalSummaryBytes
	gpuDiagFinderFoldBase  = gpuDiagFinderRowBytes + gpuDiagFinderDirBytes
	gpuDiagFinderFolds     = 1 + gpuFinderDirectionalBatchMax
	gpuDiagFinderSelection = 4 + gpuFinderFoldRecordWords*4
	gpuDiagFinderCorner    = gpuDiagFinderSelection + gpuFinderSelectWords*4
	gpuDiagFinderFoldBytes = gpuDiagFinderCorner + gpuFinderCornerWords*4
	gpuDiagFinderDecision  = gpuDiagFinderFoldBase + gpuDiagFinderFolds*gpuDiagFinderFoldBytes
	gpuDiagFinderLaneBytes = gpuDiagFinderDecision + gpuFinderDecisionWords*4
	gpuDiagFinderListBytes = maxFinderPatterns * gpuFinderFoldPatternWords * 4
)

func (capture *gpuPassCapture) startFinderStats(pass int) error {
	record, err := capture.device.NewBuffer(uint64(finderFamilyCount) * gpuDiagFinderLaneBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder diagnostics: %w", err)
	}
	capture.finderStats[pass] = record
	lists, err := capture.device.NewBuffer(uint64(finderFamilyCount) * gpuDiagFinderFolds * gpuDiagFinderListBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate GPU finder candidates: %w", err)
	}
	capture.finderLists[pass] = lists
	return nil
}

// recordFinderStats preserves the already reduced row and direction counters
// before the next prepared pass overwrites the family summaries.
func (capture *gpuPassCapture) recordFinderStats(
	recorder *vulki.Recorder, pass int, rows *vulki.Buffer, lanes []*gpuFinderLane,
) error {
	record := capture.finderStats[pass]
	sources := []*vulki.Buffer{record, rows}
	for _, lane := range lanes {
		offset := uint64(lane.slot * gpuDiagFinderLaneBytes)
		rowOffset := uint64(lane.family.channel * gpuDiagFinderRowBytes)
		if err := recorder.Copy(record, offset, rows, rowOffset, gpuDiagFinderRowBytes); err != nil {
			return fmt.Errorf("jabcode: preserve GPU row finder counters: %w", err)
		}
		if err := recorder.Copy(
			record, offset+gpuDiagFinderRowBytes, lane.batchSummary, 0, gpuDiagFinderDirBytes,
		); err != nil {
			return fmt.Errorf("jabcode: preserve GPU directional finder counters: %w", err)
		}
		sources = append(sources, lane.batchSummary)
		if err := recorder.Copy(record, offset+gpuDiagFinderDecision, lane.decision, 0, gpuFinderDecisionWords*4); err != nil {
			return fmt.Errorf("jabcode: preserve GPU finder decision: %w", err)
		}
		sources = append(sources, lane.decision)
	}
	return recorder.Barrier(sources...)
}

// recordFinderScan copies the fold result and the dispatch gate before
// the decision updates that gate. An idle fold still holds its prior result.
func (capture *gpuPassCapture) recordFinderScan(
	recorder *vulki.Recorder, pass, fold int, lanes []*gpuFinderLane, gates []*vulki.Buffer,
) error {
	record := capture.finderStats[pass]
	lists := capture.finderLists[pass]
	sources := []*vulki.Buffer{record, lists}
	for i, lane := range lanes {
		offset := uint64(lane.slot*gpuDiagFinderLaneBytes + gpuDiagFinderFoldBase + fold*gpuDiagFinderFoldBytes)
		if gate := gates[i]; gate == nil {
			if err := recorder.Fill(record, offset, 4, 1); err != nil {
				return fmt.Errorf("jabcode: preserve GPU finder dispatch flag: %w", err)
			}
		} else {
			if err := recorder.Copy(record, offset, gate, 0, 4); err != nil {
				return fmt.Errorf("jabcode: preserve GPU finder dispatch gate: %w", err)
			}
			sources = append(sources, gate)
		}
		for _, section := range []struct {
			dst   uint64
			src   *vulki.Buffer
			bytes uint64
		}{
			{offset + 4, lane.foldRecord, gpuFinderFoldRecordWords * 4},
			{offset + gpuDiagFinderSelection, lane.foldSelection, gpuFinderSelectWords * 4},
			{offset + gpuDiagFinderCorner, lane.cornerRecord, gpuFinderCornerWords * 4},
		} {
			if err := recorder.Copy(record, section.dst, section.src, 0, section.bytes); err != nil {
				return fmt.Errorf("jabcode: preserve GPU finder scan: %w", err)
			}
			sources = append(sources, section.src)
		}
		listOffset := uint64(lane.slot*gpuDiagFinderFolds+fold) * gpuDiagFinderListBytes
		if err := recorder.Copy(lists, listOffset, lane.foldPatterns, 0, gpuDiagFinderListBytes); err != nil {
			return fmt.Errorf("jabcode: preserve GPU finder candidates: %w", err)
		}
		sources = append(sources, lane.foldPatterns)
	}
	return recorder.Barrier(sources...)
}

func (capture *gpuPassCapture) readFinderPass(
	pass int, families FinderFamilySet,
) (result BatchPass, err error) {
	record := capture.finderStats[pass]
	if record == nil {
		return result, fmt.Errorf("jabcode: GPU finder diagnostics missing pass %d", pass)
	}
	stats, trace := &result.Stats, &result.Trace
	stats.Label = finderPreparedPassLabel(pass)
	trace.Families = families
	for family := range finderFamilyCount {
		if !families.Has(family) {
			continue
		}
		var data [gpuDiagFinderLaneBytes]byte
		phaseprobe.Count("download.diag_finder_summaries", len(data))
		if err := record.DownloadAt(uint64(family)*gpuDiagFinderLaneBytes, data[:]); err != nil {
			return result, fmt.Errorf("jabcode: download GPU finder counters: %w", err)
		}
		if family == FinderFamilyBSI {
			stats.startBSIFamily()
		}
		got := stats.familyStats(family)
		add := func(block []byte) {
			// Row and directional summary counters occupy the same words.
			word := func(index int) int { return int(binary.LittleEndian.Uint32(block[index*4:])) }
			got.RawHits += word(gpuRowSummaryRawHits)
			got.BranchBlue += word(gpuRowSummaryBranchBlue)
			got.BranchRed += word(gpuRowSummaryBranchRed)
			got.RedColor += word(gpuRowSummaryRedColor)
			got.RedClassified += word(gpuRowSummaryRedClassified)
		}
		add(data[:gpuDiagFinderRowBytes])
		for slot := range gpuFinderDirectionalBatchMax {
			add(data[gpuDiagFinderRowBytes+slot*gpuFinderDirectionalSummaryBytes:])
		}
		if err := capture.readFinderScans(pass, family, data[:], got, trace); err != nil {
			return result, err
		}
	}
	return result, nil
}

func (capture *gpuPassCapture) readFinderScans(
	pass int, family FinderFamily, data []byte, stats *FinderFamilyPassStats, trace *FinderPassTrace,
) error {
	word := func(block []byte, i int) uint32 { return binary.LittleEndian.Uint32(block[i*4:]) }
	decision := data[gpuDiagFinderDecision:]
	// A consistent scan always replaces the retained decision and stops that
	// family, so no other scan in the pass can have passed the consistency gate.
	consistent := word(decision, gpuFinderDecisionConsistent) != 0 &&
		word(decision, gpuFinderDecisionDiagnostic)&gpuFinderDiagnosticPassMask == uint32(pass)
	winningDegrees := word(decision, gpuFinderDecisionScan)
	first := 0
	// The combined row/column fold replaces the row preview.
	if word(data[gpuDiagFinderFoldBase+gpuDiagFinderFoldBytes:], 0) != 0 {
		first = 1
	}
	stats.Status = core.Failure
	winner, published, last := -1, -1, -1
	var winningRecord, lastRecord []byte
	// Without a published direction the host's current-family pass keeps the
	// last direction's candidates, even none, while its BSI-family pass keeps
	// those of the last direction that found any.
	keepsLast := func(record []byte) bool {
		return family != FinderFamilyBSI || word(record, gpuFinderFoldRecordTotal) != 0
	}
	for fold := first; fold < gpuDiagFinderFolds; fold++ {
		block := data[gpuDiagFinderFoldBase+fold*gpuDiagFinderFoldBytes:]
		if word(block, 0) == 0 {
			continue
		}
		foldRecord := block[4:gpuDiagFinderSelection]
		for typ := range stats.CrossSurvivors {
			stats.CrossSurvivors[typ] += int(word(foldRecord, gpuFinderFoldRecordCrossSurvivors+typ))
		}
		selection := parseGPUFinderSelection(block[gpuDiagFinderSelection:gpuDiagFinderCorner])
		corner := parseGPUFinderCorner(block[gpuDiagFinderCorner:gpuDiagFinderFoldBytes])
		degrees := scanDirections[max(0, fold-1)]
		scan := FinderFamilyScanStats{
			Degrees: degrees, Preprune: selection.Preprune, Preselect: selection.Preselect,
			Selected: selection.Selected, Missing: selection.Missing, Status: core.Failure,
		}
		if selection.Missing == 0 || (selection.Missing == 1 && corner.OK) {
			scan.Status = core.Success
			scan.Consistent = consistent && (uint32(degrees) == winningDegrees || fold == 1 && winningDegrees == 90)
			if selection.Missing == 1 && corner.Miss >= 0 && corner.Miss < len(selection.Patterns) {
				scan.Corner = corner.Source
				selection.Patterns[corner.Miss] = corner.Pattern
			}
			if winner < 0 || scan.Consistent {
				winner, winningRecord = fold, foldRecord
				published = len(stats.Scans)
				trace.Finders[family] = selection.Patterns[:]
			}
		}
		if keepsLast(foldRecord) {
			last, lastRecord = fold, foldRecord
		}
		trace.Scans = append(trace.Scans, FinderScanTrace{
			Family: family, Scan: len(stats.Scans), Quad: selection.Patterns[:], Pre: selection.Pre[:],
		})
		stats.Scans = append(stats.Scans, scan)
	}
	fold, foldRecord := last, lastRecord
	if winner >= 0 {
		stats.publishScan(published)
		fold, foldRecord = winner, winningRecord
	}
	if fold < 0 {
		return nil
	}
	total := word(foldRecord, gpuFinderFoldRecordTotal)
	if total > maxFinderPatterns {
		return fmt.Errorf("jabcode: GPU finder scan reported %d candidates", total)
	}
	if total == 0 {
		return nil
	}
	patterns := make([]byte, int(total)*gpuFinderFoldPatternWords*4)
	offset := (uint64(family)*gpuDiagFinderFolds + uint64(fold)) * gpuDiagFinderListBytes
	phaseprobe.Count("download.diag_finder_candidates", len(patterns))
	if err := capture.finderLists[pass].DownloadAt(offset, patterns); err != nil {
		return fmt.Errorf("jabcode: download GPU finder candidates: %w", err)
	}
	decoded, err := parseGPUFinderFold(foldRecord, patterns, nil)
	stats.Candidates = decoded.Patterns
	return err
}

// A capture's layout after its grid's words. A direct capture adds the sampler
// control. A resample adds the retry's control words, its parameters through
// the alignment-pattern positions, its cell table and its rectangle table.
const (
	gpuDiagDirectParams = gpuSampleResultWords

	gpuDiagAlignIndirect   = gpuSampleResultWords
	gpuDiagAlignParams     = gpuDiagAlignIndirect + gpuAlignIndirectWords
	gpuDiagAlignParamWords = gpuAlignParamAPPosY + gpuAlignTableStride
	gpuDiagAlignCells      = gpuDiagAlignParams + gpuDiagAlignParamWords
	gpuDiagAlignRects      = gpuDiagAlignCells + gpuAlignMaxCells*gpuAlignCellWords
	gpuDiagAlignedWords    = gpuDiagAlignRects + gpuAlignMaxRects*gpuAlignRectWords
)

// gpuCaptureRange is a resident buffer's leading words that a capture keeps
// after the grid.
type gpuCaptureRange struct {
	source *vulki.Buffer
	words  int
}

// recordDirectGrid copies geometry's direct sample and its sampler control
// aside before its alignment retries or the next geometry overwrite them.
// family names which family's geometry it is.
func (capture *gpuPassCapture) recordDirectGrid(
	recorder *vulki.Recorder,
	family FinderFamily,
	geometry int,
	resident *gpuResidentBinarizer,
) error {
	kept := capture.directOf(family)
	if geometry < 0 || geometry >= len(kept) {
		return fmt.Errorf("jabcode: GPU grid capture has no geometry %d", geometry)
	}
	return capture.recordGrid(recorder, &kept[geometry], resident.sampleResult,
		gpuCaptureRange{resident.sampleParams, gpuSampleParamWords},
	)
}

// directOf is where family's direct samples are kept.
func (capture *gpuPassCapture) directOf(family FinderFamily) *[gpuFinderDecisionMaxAlts + 1]*vulki.Buffer {
	if family == FinderFamilyBSI {
		return &capture.historical
	}
	return &capture.direct
}

// recordAlignedGrid copies the alignment retry's resample of directSlot aside,
// with the search that resampled it.
func (capture *gpuPassCapture) recordAlignedGrid(recorder *vulki.Recorder, directSlot int, resident *gpuResidentBinarizer) error {
	if directSlot < 0 || directSlot >= len(capture.aligned) {
		return fmt.Errorf("jabcode: GPU grid capture has no direct slot %d", directSlot)
	}
	return capture.recordGrid(recorder, &capture.aligned[directSlot], resident.sampleResult,
		gpuCaptureRange{resident.alignIndirect, gpuAlignIndirectWords},
		gpuCaptureRange{resident.alignParams, gpuDiagAlignParamWords},
		gpuCaptureRange{resident.alignCells, gpuAlignMaxCells * gpuAlignCellWords},
		gpuCaptureRange{resident.alignRects, gpuAlignMaxRects * gpuAlignRectWords},
	)
}

func (capture *gpuPassCapture) recordGrid(
	recorder *vulki.Recorder,
	kept **vulki.Buffer,
	sample *vulki.Buffer,
	extra ...gpuCaptureRange,
) error {
	words := gpuSampleResultWords
	sources := []*vulki.Buffer{sample}
	for _, r := range extra {
		words += r.words
		sources = append(sources, r.source)
	}
	if *kept == nil {
		buffer, err := capture.device.NewBuffer(uint64(words * 4))
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU grid capture: %w", err)
		}
		*kept = buffer
	}
	if err := recorder.Copy(*kept, 0, sample, 0, gpuSampleResultWords*4); err != nil {
		return fmt.Errorf("jabcode: capture GPU sampled grid: %w", err)
	}
	at := gpuSampleResultWords
	for _, r := range extra {
		if err := recorder.Copy(*kept, uint64(at*4), r.source, 0, uint64(r.words*4)); err != nil {
			return fmt.Errorf("jabcode: capture GPU sample record: %w", err)
		}
		at += r.words
	}
	if err := recorder.Barrier(sources...); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU grid capture: %w", err)
	}
	return nil
}

// collectBatchSamples downloads what the report needs of each listed attempt
// of both families: the grid it was read from, the alignment search beside
// each current-family direct attempt, and the channel offsets of each
// print-detected direct attempt's geometry. Direct attempts at the same
// family and geometry share one captured grid.
func collectBatchSamples(capture *gpuPassCapture, diag *BatchDiagnostics, attempts []PrimaryBatchAttempt) error {
	type geometryKey struct {
		family   FinderFamily
		geometry int
	}
	type gridKey struct {
		geometryKey
		side image.Point
	}
	directGrids := make(map[gridKey]*core.Bitmap)
	offsets := make(map[geometryKey][3]core.PointF)
	for _, attempt := range attempts {
		at := geometryKey{attempt.Family, attempt.Geometry}
		key := gridKey{at, attempt.Side}
		var grid *core.Bitmap
		if !attempt.AlignmentRetry {
			grid = directGrids[key]
		}
		if grid == nil {
			var err error
			grid, err = capture.grid(attempt)
			if err != nil {
				return err
			}
			if !attempt.AlignmentRetry {
				directGrids[key] = grid
			}
		}
		if diag.Grids == nil {
			diag.Grids = make(map[BatchGridKey]*core.Bitmap)
		}
		diag.Grids[attempt.GridKey()] = grid
		if attempt.AlignmentRetry {
			continue
		}
		// The device ran an alignment retry beside every current-family direct
		// attempt, including those whose retry resampled nothing and so is not
		// listed. A resample whose metadata failed is not listed either, yet the
		// host route walked it and wrote it, so it comes down beside its search.
		if attempt.Family == FinderFamilyCurrent {
			trace, side, err := capture.alignment(attempt.Slot)
			if err != nil {
				return err
			}
			if diag.Alignments == nil {
				diag.Alignments = make(map[BatchGridKey]*AlignmentTrace)
			}
			retry := attempt.GridKey()
			retry.AlignmentRetry = true
			diag.Alignments[retry] = trace
			listed := slices.ContainsFunc(attempts, func(other PrimaryBatchAttempt) bool {
				return other.GridKey() == retry
			})
			if !listed && side != (image.Point{}) {
				resample, err := capture.resample(attempt.Slot, side)
				if err != nil {
					return err
				}
				if resample != nil {
					diag.Grids[retry] = resample
				}
			}
		}
		if !attempt.PrintDetected {
			continue
		}
		delta, have := offsets[at]
		if !have {
			var err error
			if delta, err = capture.channelOffsets(attempt.Family, attempt.Geometry); err != nil {
				return err
			}
			offsets[at] = delta
		}
		if diag.ChannelOffsets == nil {
			diag.ChannelOffsets = make(map[BatchGridKey][3]core.PointF)
		}
		diag.ChannelOffsets[attempt.GridKey()] = delta
	}
	return nil
}

// channelOffsets downloads the per-channel displacements the direct sample of
// family's geometry was taken with, zero where the sample used none.
func (capture *gpuPassCapture) channelOffsets(family FinderFamily, geometry int) ([3]core.PointF, error) {
	var delta [3]core.PointF
	kept := capture.directOf(family)
	if geometry < 0 || geometry >= len(kept) || kept[geometry] == nil {
		return delta, fmt.Errorf("jabcode: GPU sample of geometry %d was not captured", geometry)
	}
	params := make([]byte, gpuSampleParamWords*4)
	phaseprobe.Count("download.diag_sample_params", len(params))
	if err := kept[geometry].DownloadAt(gpuDiagDirectParams*4, params); err != nil {
		return delta, fmt.Errorf("jabcode: download GPU sampler control: %w", err)
	}
	return gpuSampleChannelOffsets(params), nil
}

// gpuSampleChannelOffsets reads the channel offsets out of a sampler control
// block.
func gpuSampleChannelOffsets(params []byte) [3]core.PointF {
	var delta [3]core.PointF
	word := func(index int) uint32 { return binary.LittleEndian.Uint32(params[index*4:]) }
	if word(gpuSampleParamUseDelta) == 0 {
		return delta
	}
	for c := range delta {
		delta[c] = core.PointF{
			X: float64(math.Float32frombits(word(gpuSampleParamDelta + c*2))),
			Y: float64(math.Float32frombits(word(gpuSampleParamDelta + c*2 + 1))),
		}
	}
	return delta
}

// alignment downloads the alignment search the retry beside directSlot ran,
// as the trace the host search records of its own, without the matrix.
func (capture *gpuPassCapture) alignment(directSlot int) (*AlignmentTrace, image.Point, error) {
	if directSlot < 0 || directSlot >= len(capture.aligned) || capture.aligned[directSlot] == nil {
		return nil, image.Point{}, fmt.Errorf("jabcode: GPU alignment retry of slot %d was not captured", directSlot)
	}
	record := make([]byte, (gpuDiagAlignedWords-gpuDiagAlignIndirect)*4)
	phaseprobe.Count("download.diag_alignment", len(record))
	if err := capture.aligned[directSlot].DownloadAt(gpuDiagAlignIndirect*4, record); err != nil {
		return nil, image.Point{}, fmt.Errorf("jabcode: download GPU alignment search: %w", err)
	}
	trace := parseAlignmentRecord(record)
	if trace.Grid == (image.Point{}) {
		return trace, image.Point{}, nil
	}
	params := (gpuDiagAlignParams - gpuDiagAlignIndirect) * 4
	side := image.Pt(
		int(binary.LittleEndian.Uint32(record[params+gpuAlignParamSideX*4:])),
		int(binary.LittleEndian.Uint32(record[params+gpuAlignParamSideY*4:])),
	)
	return trace, side, nil
}

// parseAlignmentRecord turns one captured alignment search into its trace: the
// pattern grid, every cell as found or as last predicted, and the distinct
// rectangles the blocks were sampled from, widest first as the host orders
// them. A retry the device did not prepare has no grid to report.
func parseAlignmentRecord(record []byte) *AlignmentTrace {
	trace := &AlignmentTrace{Attempted: true}
	word := func(index int) uint32 { return binary.LittleEndian.Uint32(record[index*4:]) }
	const (
		params = gpuDiagAlignParams - gpuDiagAlignIndirect
		cells  = gpuDiagAlignCells - gpuDiagAlignIndirect
		rects  = gpuDiagAlignRects - gpuDiagAlignIndirect
	)
	if word(gpuAlignIndirectState) != gpuAlignStateReady {
		trace.Reason = "the device prepared no alignment grid"
		return trace
	}
	nApX, nApY := int(word(params+gpuAlignParamNAPX)), int(word(params+gpuAlignParamNAPY))
	if nApX < 2 || nApY < 2 || nApX > gpuAlignTableStride || nApY > gpuAlignTableStride {
		trace.Reason = "the device's alignment grid is out of range"
		return trace
	}
	trace.Grid = image.Pt(nApX, nApY)
	trace.Patterns = parseAlignmentCells(record[cells*4:], nApX*nApY, apx)
	trace.Expected = append([]FinderPattern(nil), trace.Patterns...)
	posX := make([]int, nApX)
	posY := make([]int, nApY)
	for at := range posX {
		posX[at] = int(word(params + gpuAlignParamAPPosX + at))
	}
	for at := range posY {
		posY[at] = int(word(params + gpuAlignParamAPPosY + at))
	}
	type selected struct {
		rect AlignmentRectangle
		area int
	}
	var chosen []selected
	for cell := range (nApX - 1) * (nApY - 1) {
		base := rects + cell*gpuAlignRectWords
		if word(base+gpuAlignRectValid) == 0 {
			continue
		}
		x0, x1, okX := alignmentRectangleSpan(int(word(base+gpuAlignRectOriginX)), int(word(base+gpuAlignRectSizeX)), posX)
		y0, y1, okY := alignmentRectangleSpan(int(word(base+gpuAlignRectOriginY)), int(word(base+gpuAlignRectSizeY)), posY)
		if !okX || !okY {
			continue
		}
		rect := AlignmentRectangle{TopLeft: image.Pt(x0, y0), BottomRight: image.Pt(x1, y1)}
		if !slices.ContainsFunc(chosen, func(s selected) bool { return s.rect == rect }) {
			chosen = append(chosen, selected{rect, int(word(base + gpuAlignRectArea))})
		}
	}
	slices.SortStableFunc(chosen, func(a, b selected) int { return b.area - a.area })
	for _, s := range chosen {
		trace.Rectangles = append(trace.Rectangles, s.rect)
	}
	return trace
}

// alignmentRectangleSpan recovers the alignment-grid cells one axis of a
// device rectangle spans from the module origin and size alignment_rects.wgsl
// wrote for it. The origin is a module before the first cell's position, or
// the symbol edge for the first cell, and the size runs to the last cell's
// position, reaching to the symbol edge at either outer cell.
func alignmentRectangleSpan(origin, size int, pos []int) (first, last int, ok bool) {
	const edge = spec.DistanceToBorder - 1
	if origin != 0 {
		first = slices.Index(pos, origin+1)
	}
	if first < 0 {
		return 0, 0, false
	}
	for last = first + 1; last < len(pos); last++ {
		span := pos[last] - pos[first] + 1
		if first == 0 {
			span += edge
		}
		if last == len(pos)-1 {
			span += edge
		}
		if span == size {
			return first, last, true
		}
	}
	return 0, 0, false
}

// grid downloads the captured sample an attempt was read from. Its words
// follow a status word and are packed in the balanced image's channel order.
func (capture *gpuPassCapture) grid(attempt PrimaryBatchAttempt) (*core.Bitmap, error) {
	var kept *vulki.Buffer
	direct := capture.directOf(attempt.Family)
	switch {
	case attempt.AlignmentRetry && attempt.Family == FinderFamilyCurrent &&
		attempt.Slot >= 0 && attempt.Slot < len(capture.aligned):
		kept = capture.aligned[attempt.Slot]
	case !attempt.AlignmentRetry && attempt.Geometry >= 0 && attempt.Geometry < len(direct):
		kept = direct[attempt.Geometry]
	}
	if kept == nil {
		return nil, fmt.Errorf("jabcode: GPU sample of attempt %+v was not captured", attempt.GridKey())
	}
	grid, _, err := downloadCapturedGrid(kept, attempt.Side)
	return grid, err
}

// resample returns the alignment retry beside directSlot's grid of side
// modules, or nil where the retry sampled no complete grid.
func (capture *gpuPassCapture) resample(directSlot int, side image.Point) (*core.Bitmap, error) {
	if directSlot < 0 || directSlot >= len(capture.aligned) || capture.aligned[directSlot] == nil {
		return nil, fmt.Errorf("jabcode: GPU alignment retry of slot %d was not captured", directSlot)
	}
	grid, sampled, err := downloadCapturedGrid(capture.aligned[directSlot], side)
	if err != nil || !sampled {
		return nil, err
	}
	return grid, nil
}

// downloadCapturedGrid reads a captured sample of side modules. Its first word
// is the sampler's verdict, cleared where any module failed.
func downloadCapturedGrid(kept *vulki.Buffer, side image.Point) (*core.Bitmap, bool, error) {
	if side.X <= 0 || side.Y <= 0 || 1+side.X*side.Y > gpuSampleResultWords {
		return nil, false, fmt.Errorf("jabcode: GPU grid capture cannot hold %dx%d modules", side.X, side.Y)
	}
	words := make([]byte, (1+side.X*side.Y)*4)
	phaseprobe.Count("download.diag_sampled_grid", len(words))
	if err := kept.DownloadAt(0, words); err != nil {
		return nil, false, fmt.Errorf("jabcode: download GPU sampled grid: %w", err)
	}
	grid := &core.Bitmap{Width: side.X, Height: side.Y, Channels: 4, Pix: words[4:]}
	return grid, binary.LittleEndian.Uint32(words) != 0, nil
}

func (capture *gpuPassCapture) inputBytes() uint64 { return uint64(capture.width * capture.height * 4) }

func (capture *gpuPassCapture) maskBytes() uint64 {
	return uint64(((capture.width*capture.height + 7) / 8) * 4)
}

// record copies aside whether the pass was prepared, from the binarizer
// parameters its retry selection wrote, and the pass's input and masks the
// capture writes, before the next pass replaces them. The first pass binarizes
// the balanced frame unconditionally.
func (capture *gpuPassCapture) record(
	recorder *vulki.Recorder,
	pass int,
	input, masks, params *vulki.Buffer,
) error {
	if pass < 0 || pass >= maxFinderPreparedPasses {
		return fmt.Errorf("jabcode: GPU pass capture has no pass %d", pass)
	}
	if capture.prepared == nil {
		buffer, err := capture.device.NewBuffer(maxFinderPreparedPasses * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU pass preparation capture: %w", err)
		}
		capture.prepared = buffer
	}
	if pass == 0 {
		if err := recorder.Fill(capture.prepared, 0, 4, 1); err != nil {
			return fmt.Errorf("jabcode: capture GPU pass preparation: %w", err)
		}
	} else if err := recorder.Copy(capture.prepared, uint64(pass*4), params, gpuBinarizerRetryActiveOffset, 4); err != nil {
		return fmt.Errorf("jabcode: capture GPU pass preparation: %w", err)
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

// preparedPasses returns the set of passes the device prepared, bit n for
// pass n.
func (capture *gpuPassCapture) preparedPasses() (uint32, error) {
	if capture.prepared == nil {
		return 0, nil
	}
	var words [maxFinderPreparedPasses * 4]byte
	phaseprobe.Count("download.diag_pass_prepared", len(words))
	if err := capture.prepared.Download(words[:]); err != nil {
		return 0, fmt.Errorf("jabcode: download GPU pass preparation: %w", err)
	}
	var prepared uint32
	for pass := range maxFinderPreparedPasses {
		if binary.LittleEndian.Uint32(words[pass*4:]) != 0 {
			prepared |= 1 << pass
		}
	}
	return prepared, nil
}

// input downloads one captured pass's input as the picture `--diag` writes.
func (capture *gpuPassCapture) input(pass int) (*image.NRGBA, error) {
	if pass < 0 || pass >= maxFinderPreparedPasses || capture.inputs[pass] == nil {
		return nil, fmt.Errorf("jabcode: GPU pass %d input was not captured", pass)
	}
	recorder, err := capture.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU pass input recorder: %w", err)
	}
	defer recorder.Close()
	input, err := recordDiagPicture(
		capture.device, capture.kernels, recorder, capture.inputs[pass], capture.width, capture.height, true,
		capture.images.Pictures, "download.diag_pass_input",
	)
	if err != nil {
		return nil, err
	}
	defer input.release()
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: prepare GPU pass input: %w", err)
	}
	return input.finish()
}

// thresholds composes one captured pass's masks into its threshold picture on
// the device, and downloads only that picture for writing.
func (capture *gpuPassCapture) thresholds(pass int) (*image.NRGBA, error) {
	if pass < 0 || pass >= maxFinderPreparedPasses || capture.masks[pass] == nil {
		return nil, fmt.Errorf("jabcode: GPU pass %d masks were not captured", pass)
	}
	return composeThresholdMasks(
		capture.device, capture.kernels, capture.masks[pass], capture.width, capture.height, capture.images.Pictures,
	)
}

// diagPictureRecording is one `--diag` picture recorded on the device: the
// picture in the form the sink writes, and, where the read holds its
// downloaded pictures, the digest that tells a repeat. finish runs once the
// recording is submitted and waited on, and release frees what it used.
type diagPictureRecording struct {
	// out is the picture the recording downloads, allocated only where no
	// digest is taken; otherwise the picture is allocated on a cache miss.
	out      *image.NRGBA
	size     image.Point
	picture  *vulki.Buffer
	digest   []byte
	pictures *DiagPictures
	label    string
	closers  []func() error
}

func (r *diagPictureRecording) release() {
	for _, c := range r.closers {
		_ = c()
	}
}

// finish returns the picture: the one the recording downloaded, the one the
// read already holds under the same digest, or else the one it downloads now.
func (r *diagPictureRecording) finish() (*image.NRGBA, error) {
	if r.pictures == nil {
		phaseprobe.Count(r.label, len(r.out.Pix))
		return r.out, nil
	}
	key := diagPictureKey{size: r.size}
	for lane := range key.digest {
		key.digest[lane] = binary.LittleEndian.Uint32(r.digest[lane*4:])
	}
	return r.pictures.get(key, func() (*image.NRGBA, error) {
		out := image.NewNRGBA(image.Rectangle{Max: r.size})
		phaseprobe.Count(r.label, len(out.Pix))
		if err := r.picture.Download(out.Pix); err != nil {
			return nil, fmt.Errorf("jabcode: download GPU diagnostic picture: %w", err)
		}
		return out, nil
	})
}

// recordDiagPicture records source's width by height RGBA picture turned into
// the image.NRGBA `--diag` writes, reduced to DiagPictureMaxSide, with alpha
// 255 where opaque. Where pictures is set, only the picture's digest is
// downloaded with the recording, and the picture itself only if pictures does
// not already hold it; label counts that download.
func recordDiagPicture(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	recorder *vulki.Recorder,
	source *vulki.Buffer,
	width, height int,
	opaque bool,
	pictures *DiagPictures,
	label string,
) (r *diagPictureRecording, err error) {
	r = &diagPictureRecording{pictures: pictures, label: label}
	defer func() {
		if err != nil {
			r.release()
		}
	}()
	newBuffer := func(size int, what string) (*vulki.Buffer, error) {
		buffer, err := device.NewBuffer(uint64(size))
		if err != nil {
			return nil, fmt.Errorf("jabcode: allocate GPU diagnostic picture %s: %w", what, err)
		}
		r.closers = append(r.closers, buffer.Close)
		return buffer, nil
	}
	// The parameters are written by the device's own fill commands, so a
	// picture crosses the bus only as itself or its digest.
	writeParams := func(buffer *vulki.Buffer, params ...uint32) error {
		fills := make([]vulki.FillRegion, len(params))
		for i, value := range params {
			fills[i] = vulki.FillRegion{Buffer: buffer, Offset: uint64(i * 4), Size: 4, Value: value}
		}
		return recorder.FillRegions(fills...)
	}
	dispatch := func(kernel *vulki.Kernel, groups vulki.Workgroups, buffers ...*vulki.Buffer) error {
		bindings, err := kernel.NewBindings(
			vulki.BindBuffer(0, buffers[0]),
			vulki.BindBuffer(1, buffers[1]),
			vulki.BindBuffer(2, buffers[2]),
		)
		if err != nil {
			return fmt.Errorf("jabcode: bind GPU diagnostic picture: %w", err)
		}
		r.closers = append(r.closers, bindings.Close)
		if err := recorder.Barrier(buffers[0], buffers[2]); err != nil {
			return fmt.Errorf("jabcode: synchronize GPU diagnostic picture inputs: %w", err)
		}
		if err := recorder.Dispatch(kernel, bindings, groups); err != nil {
			return fmt.Errorf("jabcode: dispatch GPU diagnostic picture: %w", err)
		}
		if err := recorder.Barrier(buffers[1]); err != nil {
			return fmt.Errorf("jabcode: synchronize GPU diagnostic picture: %w", err)
		}
		return nil
	}

	prepare, err := kernels.diagPicture()
	if err != nil {
		return nil, err
	}
	factor := DiagPictureFactor(width, height)
	r.size = image.Pt((width+factor-1)/factor, (height+factor-1)/factor)
	words := r.size.X * r.size.Y
	if r.picture, err = newBuffer(4*words, "pixels"); err != nil {
		return nil, err
	}
	params, err := newBuffer(4*4, "parameters")
	if err != nil {
		return nil, err
	}
	opaqueWord := uint32(0)
	if opaque {
		opaqueWord = 1
	}
	if err := writeParams(params, uint32(width), uint32(height), uint32(factor), opaqueWord); err != nil {
		return nil, fmt.Errorf("jabcode: write GPU diagnostic picture parameters: %w", err)
	}
	if err := dispatch(prepare, gpuCanvasWorkgroups(r.size.X, r.size.Y), source, r.picture, params); err != nil {
		return nil, err
	}
	if pictures == nil {
		r.out = image.NewNRGBA(image.Rectangle{Max: r.size})
		if err := recorder.Download(r.picture, 0, r.out.Pix); err != nil {
			return nil, fmt.Errorf("jabcode: record GPU diagnostic picture download: %w", err)
		}
		return r, nil
	}

	digestKernel, err := kernels.diagPictureDigest()
	if err != nil {
		return nil, err
	}
	digest, err := newBuffer(gpuDiagDigestBytes, "digest")
	if err != nil {
		return nil, err
	}
	digestParams, err := newBuffer(4, "digest parameters")
	if err != nil {
		return nil, err
	}
	if err := recorder.Fill(digest, 0, uint64(gpuDiagDigestBytes), 0); err != nil {
		return nil, fmt.Errorf("jabcode: clear GPU diagnostic picture digest: %w", err)
	}
	if err := writeParams(digestParams, uint32(words)); err != nil {
		return nil, fmt.Errorf("jabcode: write GPU diagnostic picture digest parameters: %w", err)
	}
	groups := min((words+gpuDiagDigestWorkgroup-1)/gpuDiagDigestWorkgroup, gpuDiagDigestGroups)
	if err := recorder.Barrier(digest); err != nil {
		return nil, fmt.Errorf("jabcode: synchronize GPU diagnostic picture digest: %w", err)
	}
	if err := dispatch(digestKernel, vulki.Workgroups{X: uint32(groups), Y: 1, Z: 1}, r.picture, digest, digestParams); err != nil {
		return nil, err
	}
	r.digest = make([]byte, gpuDiagDigestBytes)
	phaseprobe.Count("download.diag_picture_digest", len(r.digest))
	if err := recorder.Download(digest, 0, r.digest); err != nil {
		return nil, fmt.Errorf("jabcode: record GPU diagnostic picture digest download: %w", err)
	}
	return r, nil
}

// gpuDiagDigestBytes is a picture digest's size: one 32-bit word per lane.
const gpuDiagDigestBytes = 4 * len(diagPictureKey{}.digest)

// composeThresholdMasks draws packed binarizer masks as the RGB picture
// `--diag` writes, each channel's mask in its own colour, on the device.
// pictures, where set, holds the read's downloaded pictures.
func composeThresholdMasks(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	masks *vulki.Buffer,
	width, height int,
	pictures *DiagPictures,
) (*image.NRGBA, error) {
	kernel, err := kernels.diagThresholdComposite()
	if err != nil {
		return nil, err
	}
	picture, err := device.NewBuffer(uint64(width * height * 4))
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
	out, err := recordDiagPicture(
		device, kernels, recorder, picture, width, height, false, pictures, "download.diag_pass_thresholds",
	)
	if err != nil {
		return nil, err
	}
	defer out.release()
	if err := submitAndWait(recorder); err != nil {
		return nil, fmt.Errorf("jabcode: compose GPU threshold masks: %w", err)
	}
	return out.finish()
}

func (capture *gpuPassCapture) close() {
	if capture.prepared != nil {
		_ = capture.prepared.Close()
	}
	if capture.rejectBinding != nil {
		_ = capture.rejectBinding.Close()
	}
	if capture.rejects != nil {
		_ = capture.rejects.Close()
	}
	if capture.secondaryBindings != nil {
		_ = capture.secondaryBindings.Close()
	}
	if capture.secondaries != nil {
		_ = capture.secondaries.Close()
	}
	for pass := range capture.inputs {
		if capture.finderStats[pass] != nil {
			_ = capture.finderStats[pass].Close()
		}
		if capture.finderLists[pass] != nil {
			_ = capture.finderLists[pass].Close()
		}
		if capture.inputs[pass] != nil {
			_ = capture.inputs[pass].Close()
		}
		if capture.masks[pass] != nil {
			_ = capture.masks[pass].Close()
		}
	}
	for _, kept := range [][]*vulki.Buffer{capture.direct[:], capture.aligned[:], capture.historical[:]} {
		for _, grid := range kept {
			if grid != nil {
				_ = grid.Close()
			}
		}
	}
}

// finderPreparedPassLabel names a batched pass in the report by the retry that
// prepared its image.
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
