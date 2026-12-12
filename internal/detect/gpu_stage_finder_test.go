//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/palette"
	"github.com/srlehn/jabcode/internal/spec"
)

// finderDirHit is one raw directional signature in seekPatternAlong's terms,
// with the device chain's outcome where the chain ran.
type finderDirHit struct {
	centre  core.PointF
	module  float64
	outcome finderChainOutcome
}

// finderDirSummary holds the counters a device chain folded every hit into.
type finderDirSummary struct {
	rawHits       int
	branchBlue    int
	branchRed     int
	redColor      int
	redClassified int
}

// finderDirSweep is one direction's device result: every raw hit, or, where the
// chain ran, the candidates it compacted and the counters behind them.
type finderDirSweep struct {
	hits    []finderDirHit
	summary finderDirSummary
}

// scanDirectionHits sweeps one direction over the masks the last binarize left
// resident, through the chain when chained is set.
func (b *gpuBinarizer) scanDirectionHits(
	width, height int,
	dir scanDirection,
	step, channel int,
	printLevels, chained bool,
) (finderDirSweep, error) {
	var sweep finderDirSweep
	recorder, geom, err := b.recordDirectionalScan(width, height, dir, step, channel)
	if err != nil {
		return sweep, err
	}
	defer recorder.Close()
	if !chained {
		if err := submitAndWait(recorder); err != nil {
			return sweep, err
		}
		counts := make([]byte, finderWindowCounterCount*4)
		if err := b.dirCounters.Download(counts); err != nil {
			return sweep, err
		}
		required := int(binary.LittleEndian.Uint32(counts))
		if required > gpuFinderDirectionalCapacity(width, height) {
			return sweep, fmt.Errorf("the directional scan needs %d records", required)
		}
		raw := make([]byte, required*finderWindowRecordWords*4)
		if required > 0 {
			if err := b.dirRecords.Download(raw); err != nil {
				return sweep, err
			}
		}
		sweep.hits = parseFinderDirectionalRecords(raw, geom, dir)
		return sweep, nil
	}
	release, err := b.recordDirectionalChain(recorder, width, height, geom, dir, channel, printLevels)
	defer release()
	if err != nil {
		return sweep, err
	}
	if err := submitAndWait(recorder); err != nil {
		return sweep, err
	}
	summary := make([]byte, gpuFinderDirectionalSummaryBytes)
	if err := b.dirSummary.Download(summary); err != nil {
		return sweep, err
	}
	word := func(index int) int { return int(binary.LittleEndian.Uint32(summary[index*4:])) }
	compacted := word(gpuFinderDirectionalSummaryCompacted)
	if word(gpuFinderDirectionalSummaryRequired) > gpuFinderDirectionalCapacity(width, height) ||
		compacted > gpuFinderDirectionalCompactCapacity {
		return sweep, fmt.Errorf("the directional sweep overflowed with %d candidates", compacted)
	}
	sweep.summary = finderDirSummary{
		rawHits: word(1), branchBlue: word(2), branchRed: word(3), redColor: word(4), redClassified: word(5),
	}
	if compacted == 0 {
		return sweep, nil
	}
	outcomes := make([]byte, compacted*gpuFinderChainOutcomeWords*4)
	if err := b.dirChainOutcomes.Download(outcomes); err != nil {
		return sweep, err
	}
	for index := range compacted {
		outcome := parseFinderChainOutcome(outcomes[index*gpuFinderChainOutcomeWords*4:])
		sweep.hits = append(sweep.hits, finderDirHit{
			centre: core.PointF{X: outcome.centerX, Y: outcome.centerY},
			module: outcome.moduleSize, outcome: outcome,
		})
	}
	return sweep, nil
}

// sweepDirectionResident sweeps one direction of the current family through the
// chain and leaves its candidates and summary in batch slot zero, where the
// finder fold reads them.
func (resident *gpuResidentBinarizer) sweepDirectionResident(
	width, height int,
	dir scanDirection,
	step int,
) error {
	b := resident.binarizer
	if err := b.ensureDirectionalBatchBuffers(); err != nil {
		return err
	}
	recorder, geom, err := b.recordDirectionalScan(width, height, dir, step, currentFamilySeekChannel)
	if err != nil {
		return err
	}
	defer recorder.Close()
	release, err := b.recordDirectionalChain(
		recorder, width, height, geom, dir, currentFamilySeekChannel, false,
	)
	defer release()
	if err != nil {
		return err
	}
	if err := recorder.Copy(
		b.dirBatchSummary, 0, b.dirSummary, 0, gpuFinderDirectionalSummaryBytes,
	); err != nil {
		return err
	}
	if err := recorder.Copy(
		b.dirBatchOutcomes, 0, b.dirChainOutcomes, 0, gpuFinderDirectionalOutcomeBytes,
	); err != nil {
		return err
	}
	return submitAndWait(recorder)
}

// recordDirectionalScan starts a recording with one direction's window scan.
func (b *gpuBinarizer) recordDirectionalScan(
	width, height int,
	dir scanDirection,
	step, channel int,
) (*vulki.Recorder, finderRunsGeometry, error) {
	geom := directionalSweepGeometry(width, height, dir, step)
	kernel, err := b.kernels.finderWindows(finderScanInterleaved)
	if err != nil {
		return nil, geom, err
	}
	if err := b.ensureDirectionalBuffers(kernel); err != nil {
		return nil, geom, err
	}
	if err := b.ensureDirectionalChainBuffers(); err != nil {
		return nil, geom, err
	}
	recorder, err := b.device.NewRecorder()
	if err != nil {
		return nil, geom, err
	}
	fail := func(err error) (*vulki.Recorder, finderRunsGeometry, error) {
		_ = recorder.Close()
		return nil, geom, err
	}
	if err := recordGPUUpdate(
		recorder, "upload.directional_scan_params", b.dirParams, 0,
		directionalScanParams(width, height, uint32(1)<<uint(channel), geom),
	); err != nil {
		return fail(err)
	}
	if err := recorder.Fill(b.dirCounters, 0, gpuFinderDirectionalCounterBytes, 0); err != nil {
		return fail(err)
	}
	if err := recorder.Barrier(b.packedMasks, b.dirParams, b.dirCounters); err != nil {
		return fail(err)
	}
	if err := recorder.Dispatch(kernel, b.dirBindings, vulki.Workgroups{
		X: uint32(geom.lineCount), Y: 3, Z: 1,
	}); err != nil {
		return fail(err)
	}
	if err := recorder.Barrier(b.dirRecords, b.dirCounters); err != nil {
		return fail(err)
	}
	return recorder, geom, nil
}

// recordDirectionalChain runs the cross-check chain over the records the scan
// before it wrote, bounded on the device by the scan's own count. The caller
// releases the chain's bindings once the recording has run.
func (b *gpuBinarizer) recordDirectionalChain(
	recorder *vulki.Recorder,
	width, height int,
	geom finderRunsGeometry,
	dir scanDirection,
	channel int,
	printLevels bool,
) (release func(), err error) {
	var sets []*vulki.BindingSet
	release = func() {
		for _, set := range sets {
			_ = set.Close()
		}
	}
	kernel, err := b.kernels.finderChainDirectionalFor(channel)
	if err != nil {
		return release, err
	}
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, b.packedMasks),
		vulki.BindBuffer(1, b.dirRecords),
		vulki.BindBuffer(2, b.dirChainOutcomes),
		vulki.BindBuffer(3, b.dirChainParams),
		vulki.BindBuffer(4, b.colorSource),
		vulki.BindBuffer(5, b.dirSummary),
		vulki.BindBuffer(6, b.dirArgs),
		vulki.BindBuffer(7, b.seedHistogram),
	)
	if err != nil {
		return release, err
	}
	sets = append(sets, bindings)
	argsKernel, err := b.kernels.finderDispatchArgs()
	if err != nil {
		return release, err
	}
	argsBindings, err := argsKernel.NewBindings(
		vulki.BindBuffer(0, b.dirCounters),
		vulki.BindBuffer(1, b.dirArgs),
		vulki.BindBuffer(2, b.dirSummary),
		vulki.BindBuffer(3, b.dirChainParams),
	)
	if err != nil {
		return release, err
	}
	sets = append(sets, argsBindings)
	params := directionalChainParams(
		width, height, gpuFinderDirectionalCapacity(width, height),
		printLevels, geom, dir, channel,
	)
	if err := recordGPUUpdate(
		recorder, "upload.directional_chain_params", b.dirChainParams, 0, params[:],
	); err != nil {
		return release, err
	}
	if err := recorder.Fill(b.dirSummary, 0, gpuFinderDirectionalSummaryBytes, 0); err != nil {
		return release, err
	}
	if err := recorder.Barrier(b.dirChainParams, b.dirSummary); err != nil {
		return release, err
	}
	if err := recorder.Dispatch(argsKernel, argsBindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		return release, err
	}
	if err := recorder.Barrier(b.dirArgs, b.dirSummary); err != nil {
		return release, err
	}
	if err := recorder.DispatchIndirect(kernel, bindings, b.dirArgs, 0); err != nil {
		return release, err
	}
	return release, recorder.Barrier(b.dirChainOutcomes, b.dirSummary, b.seedHistogram)
}

// directionalSweepGeometry derives the line set from the frame corners exactly
// as sweepDirection does, so the device covers the same lines the CPU walk
// would have.
func directionalSweepGeometry(width, height int, dir scanDirection, step int) finderRunsGeometry {
	perp := dir.perpendicular()
	nx, ny := perp.dx/perp.pxPerSample, perp.dy/perp.pxPerSample
	qLo, qHi := math.Inf(1), math.Inf(-1)
	for _, c := range [4][2]float64{
		{0, 0}, {float64(width - 1), 0}, {0, float64(height - 1)}, {float64(width - 1), float64(height - 1)},
	} {
		q := c[0]*nx + c[1]*ny
		qLo, qHi = math.Min(qLo, q), math.Max(qHi, q)
	}
	return finderRunsGeometry{
		dx: float32(dir.dx), dy: float32(dir.dy),
		nx: float32(nx), ny: float32(ny),
		qLo: float32(qLo), qStep: float32(step),
		lineCount: int((qHi-qLo)/float64(step)) + 1,
		// A straight walk cannot exceed the frame's own extent in either axis,
		// and the kernel clips per line, so this bounds the span rather than
		// setting it.
		lineLength: width + height,
	}
}

func directionalScanParams(width, height int, channelMask uint32, geom finderRunsGeometry) []byte {
	params := make([]byte, finderScanParamsBytes)
	put := func(word int, v uint32) { binary.LittleEndian.PutUint32(params[word*4:], v) }
	put(0, uint32(width))
	put(1, uint32(height))
	put(2, channelMask)
	put(3, uint32(geom.lineLength))
	put(4, math.Float32bits(geom.dx))
	put(5, math.Float32bits(geom.dy))
	put(6, math.Float32bits(geom.nx))
	put(7, math.Float32bits(geom.ny))
	put(8, math.Float32bits(geom.qLo))
	put(9, math.Float32bits(geom.qStep))
	put(10, uint32(geom.lineCount))
	// run_capacity and plane_words belong to the boundary prototypes and the
	// bitplane layout; neither applies here.
	put(13, finderScanSkipCrossCheck)
	// One family, so every channel records into region zero. Written rather than
	// left, or a previous device sweep's map sends these into the other region.
	put(14, uint32(gpuFinderDirectionalCapacity(width, height)))
	for channel := range finderScanChannels {
		put(15+channel, 0)
	}
	// Only the device chain control reads the angle; a host sweep writes its own
	// walk basis into the chain parameters directly.
	put(18, 0)
	return params
}

func directionalChainParams(
	width, height, count int,
	printLevels bool,
	geom finderRunsGeometry,
	base scanDirection,
	channel int,
) [gpuFinderDirectionalChainParamsBytes]byte {
	var params [gpuFinderDirectionalChainParamsBytes]byte
	common := gpuFinderChainParams(width, height, count, printLevels)
	copy(params[:], common[:])
	flags := binary.LittleEndian.Uint32(params[12:]) |
		uint32(channel)<<gpuChainFlagSeekChannelShift | gpuFinderChainFlagColorSource
	binary.LittleEndian.PutUint32(params[12:], flags)
	// The common block's last word is the compaction bound in this layout.
	binary.LittleEndian.PutUint32(params[28:], gpuFinderDirectionalCompactCapacity)
	put := func(offset int, value float64) {
		binary.LittleEndian.PutUint32(params[offset:], math.Float32bits(float32(value)))
	}
	for index, value := range []float64{
		float64(geom.dx), float64(geom.dy),
		float64(geom.nx), float64(geom.ny),
		float64(geom.qLo), float64(geom.qStep),
	} {
		put(gpuFinderChainParamsSize+index*4, value)
	}
	offset := gpuFinderChainParamsSize + 24
	for _, direction := range []scanDirection{
		base,
		base.perpendicular(),
		base.turn(45),
		base.turn(-45),
	} {
		put(offset, direction.dx)
		put(offset+4, direction.dy)
		put(offset+8, direction.pxPerSample)
		offset += 12
	}
	// Region zero, matching directionalScanParams.
	binary.LittleEndian.PutUint32(params[offset:], 0)
	return params
}

// gpuFinderChainParams packs the finder chain kernel's parameters as the
// device's own control kernel writes them: the image shape, the print-slack
// flag and the palette classification bits.
func gpuFinderChainParams(width, height, capacity int, printLevels bool) [gpuFinderChainParamsSize]byte {
	var params [gpuFinderChainParamsSize]byte
	binary.LittleEndian.PutUint32(params[0:], uint32(width))
	binary.LittleEndian.PutUint32(params[4:], uint32(height))
	binary.LittleEndian.PutUint32(params[8:], uint32(capacity))
	if printLevels {
		binary.LittleEndian.PutUint32(params[12:], 1)
	}
	var classifyCurrent, classifyBSI, crossBits uint32
	for t := range 4 {
		coreIdx := fpCoreColorIndex(t)
		bsiIdx := bsiFamilyFinderCoreColors[t]
		for c := range 3 {
			if palette.Default[coreIdx*3+c] > 0 {
				classifyCurrent |= 1 << (t*3 + c)
			}
			if palette.Default[bsiIdx*3+c] > 0 {
				classifyBSI |= 1 << (t*3 + c)
			}
		}
	}
	if palette.Default[spec.FP3CoreColor*3] > 0 {
		crossBits |= 1
	}
	if palette.Default[spec.FP2CoreColor*3+2] > 0 {
		crossBits |= 2
	}
	binary.LittleEndian.PutUint32(params[16:], classifyCurrent)
	binary.LittleEndian.PutUint32(params[20:], classifyBSI)
	binary.LittleEndian.PutUint32(params[24:], crossBits)
	return params
}

// parseFinderDirectionalRecords resolves each record to the pair the host chain
// consumes: the centre is the midpoint of the middle run projected back through
// the sweep basis, and the module size is the mean inner run in pixels.
func parseFinderDirectionalRecords(raw []byte, geom finderRunsGeometry, dir scanDirection) []finderDirHit {
	count := len(raw) / (finderWindowRecordWords * 4)
	hits := make([]finderDirHit, 0, count)
	for i := range count {
		at := i * finderWindowRecordWords * 4
		key := binary.LittleEndian.Uint32(raw[at:]) & (1<<finderEvidenceBits - 1)
		b := func(k int) float64 {
			return float64(int32(binary.LittleEndian.Uint32(raw[at+(k+1)*4:])))
		}
		q := float64(geom.qLo) + float64(key/3)*float64(geom.qStep)
		along := (b(2) + b(3)) / 2
		hits = append(hits, finderDirHit{
			centre: core.PointF{
				X: q*float64(geom.nx) + along*float64(geom.dx),
				Y: q*float64(geom.ny) + along*float64(geom.dy),
			},
			// (b[4] - b[1]) / 3 is the mean of the three inner runs in samples;
			// pxPerSample converts to pixels, which is the unit every module
			// comparison downstream is in.
			module: (b(4) - b(1)) / 3 * dir.pxPerSample,
		})
	}
	return hits
}

// leadLaneLocked returns the current family's fold lane, which borrows the
// resident's own buffers.
func (resident *gpuResidentBinarizer) leadLaneLocked() (*gpuFinderLane, error) {
	lanes, err := resident.ensureFinderLanesLocked(false)
	if err != nil {
		return nil, err
	}
	return lanes[0], nil
}

// ResetFinderPools empties the accumulations that outlive a direction: the two
// candidate pools and the seed histogram.
func (resident *gpuResidentBinarizer) ResetFinderPools() error {
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return err
	}
	defer recorder.Close()
	for _, record := range []*vulki.Buffer{
		resident.familyPoolRecord, resident.contextualPoolRecord,
	} {
		if err := recorder.Fill(record, 0, gpuFinderPoolWords*4, 0); err != nil {
			return err
		}
	}
	histogram := resident.binarizer.seedHistogram
	if err := recorder.Fill(histogram, 0, histogram.Size(), 0); err != nil {
		return err
	}
	return submitAndWait(recorder)
}

// SeedHistogram downloads the module-size distribution both device chains add
// into, one block of buckets per seek channel.
func (resident *gpuResidentBinarizer) SeedHistogram() ([]uint32, error) {
	raw := make([]byte, moduleSeedsBuckets*moduleSeedsChannels*4)
	if err := resident.binarizer.seedHistogram.Download(raw); err != nil {
		return nil, err
	}
	buckets := make([]uint32, moduleSeedsBuckets*moduleSeedsChannels)
	for bucket := range buckets {
		buckets[bucket] = binary.LittleEndian.Uint32(raw[bucket*4:])
	}
	return buckets, nil
}

// FoldFinderCandidates orders host-supplied candidates and merges them into the
// accumulated pattern list, without the pools or the corner completion.
func (resident *gpuResidentBinarizer) FoldFinderCandidates(
	candidates []gpuFinderFoldCandidate,
	printPass bool,
	contextualTypes [4]bool,
) (gpuFinderFoldResult, error) {
	var result gpuFinderFoldResult
	if len(candidates) > gpuFinderDirectionalCompactCapacity {
		return result, fmt.Errorf("GPU finder fold takes up to %d candidates, got %d",
			gpuFinderDirectionalCompactCapacity, len(candidates))
	}
	if len(candidates) == 0 {
		return result, nil
	}
	lane, err := resident.leadLaneLocked()
	if err != nil {
		return result, err
	}
	padded := 1
	for padded < len(candidates) {
		padded <<= 1
	}
	packed := make([]byte, len(candidates)*gpuFinderFoldCandidateWords*4)
	for i, candidate := range candidates {
		at := i * gpuFinderFoldCandidateWords * 4
		put := func(word int, value uint32) {
			binary.LittleEndian.PutUint32(packed[at+word*4:], value)
		}
		// These arrive already admitted, and a candidate list with no seeds in
		// it is all survivors.
		put(0, chainFlagSurvivor)
		put(1, uint32(candidate.Typ))
		put(2, uint32(int32(candidate.Direction)))
		put(3, math.Float32bits(float32(candidate.Centre.X)))
		put(4, math.Float32bits(float32(candidate.Centre.Y)))
		put(5, math.Float32bits(float32(candidate.ModuleSize)))
	}
	if err := resident.foldCandidates.Upload(packed); err != nil {
		return result, err
	}
	params := foldParamsBlock(len(candidates), padded, printPass, contextualTypes, false)
	if err := resident.foldParams.Upload(params); err != nil {
		return result, err
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return result, err
	}
	defer recorder.Close()
	for _, stage := range []struct {
		kernel   *vulki.Kernel
		bindings *vulki.BindingSet
		outputs  []*vulki.Buffer
	}{
		{resident.sortKernel, lane.bindings.sort, []*vulki.Buffer{lane.foldCandidates}},
		{resident.foldKernel, lane.bindings.fold, []*vulki.Buffer{lane.foldPatterns, lane.foldRecord, lane.foldWeak}},
		{resident.selectKernel, lane.bindings.selection, []*vulki.Buffer{lane.foldSelection}},
	} {
		if err := recordFinderDispatch(recorder, stage.kernel, stage.bindings, nil); err != nil {
			return result, err
		}
		if err := recorder.Barrier(stage.outputs...); err != nil {
			return result, err
		}
	}
	return resident.readFinderFold(recorder, false)
}

// FoldFinderOutcomes assembles the given regions of compacted outcomes as one
// candidate stream, each appending behind the last, and runs the batch's fold
// stages over it.
func (resident *gpuResidentBinarizer) FoldFinderOutcomes(
	sources []gpuFinderFoldSource,
	frame image.Point,
	printPass bool,
	contextualTypes [4]bool,
) (gpuFinderFoldResult, error) {
	var result gpuFinderFoldResult
	if err := validateGPUFinderFoldSources(sources); err != nil {
		return result, err
	}
	lane, err := resident.leadLaneLocked()
	if err != nil {
		return result, err
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return result, err
	}
	defer recorder.Close()
	update := func(buffer *vulki.Buffer, words ...uint32) error {
		data := make([]byte, len(words)*4)
		for at, word := range words {
			binary.LittleEndian.PutUint32(data[at*4:], word)
		}
		return recordGPUUpdate(recorder, "upload.finder_fold_stage", buffer, 0, data)
	}
	flag := func(set bool) uint32 {
		if set {
			return 1
		}
		return 0
	}
	if err := recordGPUUpdate(
		recorder, "upload.finder_fold_stage", resident.foldParams, 0,
		foldParamsBlock(0, 0, printPass, contextualTypes, true),
	); err != nil {
		return result, err
	}
	for index, source := range sources {
		words := [gpuFinderAssemblyParamWords]uint32{
			uint32(source.Base), uint32(source.Count), uint32(source.Stride), flag(index > 0),
		}
		if source.DeviceCount {
			words[4], words[5] = 1, uint32(source.CountOffset)
			words[6], words[7] = uint32(source.RequiredAt), uint32(source.RequiredMax)
		}
		words[8] = flag(source.NoSourceColorVerdict)
		if err := update(resident.assemblyParams, words[:]...); err != nil {
			return result, err
		}
		if err := recorder.Barrier(
			resident.foldParams, resident.assemblyParams, resident.assemblyRecord,
		); err != nil {
			return result, err
		}
		if err := recordFinderDispatch(recorder, resident.assemblyKernel, source.Bindings, nil); err != nil {
			return result, err
		}
	}
	for _, pool := range []struct {
		params *vulki.Buffer
		words  []uint32
	}{
		{resident.familyPoolParams, []uint32{
			gpuFinderFamilyPoolSlots, 0, gpuFinderFoldRecordTotal, gpuFinderPoolModeReplace}},
		{resident.groupParams, []uint32{
			maxContextualFinderSeeds, 0, gpuFinderFoldRecordWeakTotal, gpuFinderPoolModeAverage}},
		{resident.contextualParams, []uint32{
			maxContextualFinderCandidates, minFinderCrossings, gpuFinderPoolCount, gpuFinderPoolModeReplace}},
		{resident.cornerParams, []uint32{uint32(max(frame.X, 1)), uint32(max(frame.Y, 1))}},
	} {
		if err := update(pool.params, pool.words...); err != nil {
			return result, err
		}
	}
	if err := recorder.Fill(
		resident.contextualGroupsRecord, 0, gpuFinderPoolWords*4, 0,
	); err != nil {
		return result, err
	}
	if err := recorder.Barrier(
		resident.foldCandidates, resident.foldParams, resident.assemblyRecord,
		resident.familyPoolParams, resident.groupParams, resident.contextualParams,
		resident.contextualGroupsRecord, resident.cornerParams,
	); err != nil {
		return result, err
	}
	if err := resident.recordFinderFoldLanes(
		recorder, []*gpuFinderLane{lane}, []*vulki.Buffer{nil},
	); err != nil {
		return result, err
	}
	return resident.readFinderFold(recorder, true)
}

// readFinderFold submits a recorded fold and downloads every list it wrote,
// the pools and the corner included when it was assembled from outcomes.
func (resident *gpuResidentBinarizer) readFinderFold(
	recorder *vulki.Recorder,
	assembled bool,
) (gpuFinderFoldResult, error) {
	if err := submitAndWait(recorder); err != nil {
		return gpuFinderFoldResult{}, err
	}
	var downloadErr error
	read := func(buffer *vulki.Buffer, words int) []byte {
		out := make([]byte, words*4)
		if err := buffer.Download(out); err != nil && downloadErr == nil {
			downloadErr = err
		}
		return out
	}
	record := read(resident.foldRecord, gpuFinderFoldRecordWords)
	patterns := read(resident.foldPatterns, maxFinderPatterns*gpuFinderFoldPatternWords)
	selection := read(resident.foldSelection, gpuFinderSelectWords)
	var weak []byte
	if assembled {
		weak = read(resident.foldWeak, maxContextualFinderSeeds*gpuFinderFoldPatternWords)
	}
	if downloadErr != nil {
		return gpuFinderFoldResult{}, downloadErr
	}
	result, err := parseGPUFinderFold(record, patterns, weak)
	if err != nil {
		return result, err
	}
	result.Selection = parseGPUFinderSelection(selection)
	if !assembled {
		return result, nil
	}
	assembly := read(resident.assemblyRecord, gpuFinderAssemblyRecordWords)
	result.Deferred = int(binary.LittleEndian.Uint32(assembly[gpuFinderAssemblyDeferred*4:]))
	result.InvalidSource = binary.LittleEndian.Uint32(assembly[gpuFinderAssemblyInvalid*4:]) != 0
	result.Corner = parseGPUFinderCorner(read(resident.cornerRecord, gpuFinderCornerWords))
	var dropped int
	result.FamilyPool, result.PoolDropped, _, err = parseGPUFinderPool(
		read(resident.familyPoolRecord, gpuFinderPoolWords),
		read(resident.familyPool, gpuFinderFamilyPoolSlots*gpuFinderFoldPatternWords),
		gpuFinderFamilyPoolSlots,
	)
	if err != nil {
		return result, err
	}
	result.ContextualPool, dropped, result.PoolTypes, err = parseGPUFinderPool(
		read(resident.contextualPoolRecord, gpuFinderPoolWords),
		read(resident.contextualPool, maxContextualFinderCandidates*gpuFinderFoldPatternWords),
		maxContextualFinderCandidates,
	)
	if err != nil {
		return result, err
	}
	result.PoolDropped += dropped
	return result, downloadErr
}

func parseGPUFinderPool(record, pool []byte, capacity int) ([]FinderPattern, int, [4]bool, error) {
	var types [4]bool
	count := int(binary.LittleEndian.Uint32(record[gpuFinderPoolCount*4:]))
	if count > capacity {
		return nil, 0, types, fmt.Errorf("GPU finder pool reported %d entries", count)
	}
	mask := binary.LittleEndian.Uint32(record[gpuFinderPoolTypeMask*4:])
	for typ := range types {
		types[typ] = mask&(1<<typ) != 0
	}
	entries := make([]FinderPattern, count)
	for i := range entries {
		at := i * gpuFinderFoldPatternWords
		entries[i] = FinderPattern{
			Typ:        int(binary.LittleEndian.Uint32(pool[at*4:])),
			direction:  int(int32(binary.LittleEndian.Uint32(pool[(at+1)*4:]))),
			Center:     core.PointF{X: foldFloat(pool, at+2), Y: foldFloat(pool, at+3)},
			ModuleSize: foldFloat(pool, at+4),
			FoundCount: int(binary.LittleEndian.Uint32(pool[(at+5)*4:])),
		}
	}
	return entries, int(binary.LittleEndian.Uint32(record[gpuFinderPoolDropped*4:])), types, nil
}

// foldParamsBlock builds the parameter block the ordering, fold and selection
// stages share, under the host's own bounds.
func foldParamsBlock(
	count, padded int,
	printPass bool,
	contextualTypes [4]bool,
	poolTypes bool,
) []byte {
	params := make([]byte, gpuFinderFoldParamWords*4)
	put := func(word int, value uint32) { binary.LittleEndian.PutUint32(params[word*4:], value) }
	put(0, uint32(count))
	put(1, uint32(padded))
	if printPass {
		put(2, 1)
	}
	contextual := uint32(0)
	for typ, ok := range contextualTypes {
		if ok {
			contextual |= 1 << typ
		}
	}
	put(3, contextual)
	put(4, maxFinderPatterns-1)
	put(5, maxContextualFinderSeeds)
	if poolTypes {
		put(6, 1)
	}
	return params
}
