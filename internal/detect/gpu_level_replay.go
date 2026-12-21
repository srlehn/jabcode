//go:build !js

package detect

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

// gpuLevelReplay is one level's primary batch, binarization through the result
// download, recorded once and submitted again for every frame of a stream. It
// keeps the context it was recorded against, and the binding sets the fold
// made for it, for as long as it lives: every submission reads and writes the
// same resident buffers, and only the frame in the ladder changes.
//
// A current-family batch is recorded in parts. A stream's frame runs the first,
// raw finder pass alone, as its host locate does, so every part it submits is a
// pass head; and a frame its first geometry settles does not pay for the later
// geometries the device would run with no work; see readParts. Its parts and
// the misses that choose between them belong to the one caller submitting the
// replay.
type gpuLevelReplay struct {
	ctx            *gpuRouteContext
	parts          map[gpuBatchPart]*gpuReplayPart
	level          int
	width, height  int
	mode           int
	variants       []wire.Variant
	secondVariants []wire.Variant
	families       FinderFamilySet
	// geometryHeadMissed is set while the last frame needed the later
	// geometries behind a head.
	geometryHeadMissed bool
	// demanded is set once a frame has asked for the recording. Until then it
	// was only recorded ahead, and gives way to one a frame does ask for.
	// Guarded by the session's primaryMu.
	demanded bool
}

// gpuReplayPart is one recorded part of a level batch and the result its
// download fills on every submission.
type gpuReplayPart struct {
	recording   *vulki.Recording
	temporaries []func()
	out         []byte
}

// gpuBatchPart is what of a level batch one recording holds. The zero value is
// the whole batch.
type gpuBatchPart struct {
	// passHead leaves out the retry passes after the first finder pass.
	passHead bool
	// geometryHead leaves out the geometries after the first.
	geometryHead bool
	// geometryTail holds the geometries after the first alone. It continues
	// from what a geometry head left on the device, so it binarizes nothing,
	// clears nothing and runs no pass.
	geometryTail bool
}

func (part gpuBatchPart) String() string {
	switch part {
	case gpuBatchPart{}:
		return "whole"
	case gpuBatchPart{passHead: true, geometryHead: true}:
		return "heads"
	case gpuBatchPart{passHead: true}:
		return "pass-head"
	case gpuBatchPart{geometryHead: true}:
		return "geometry-head"
	default:
		return "geometry-tail"
	}
}

// splits reports whether the batch is recorded in parts. The historical
// families' batch is not: its geometries feed the secondary queue, which a
// head would have to leave out as well.
func (replay *gpuLevelReplay) splits() bool {
	return replay.families == FinderFamilyCurrent.Mask() && len(replay.secondVariants) == 0
}

// firstPart is the part a frame submits first: the pass head, with the
// geometry head unless the last frame missed it.
func (replay *gpuLevelReplay) firstPart() gpuBatchPart {
	if !replay.splits() {
		return gpuBatchPart{}
	}
	return gpuBatchPart{passHead: true, geometryHead: !replay.geometryHeadMissed}
}

// passes is the set of finder passes the replay's frames run, against which
// its results are judged weighed.
func (replay *gpuLevelReplay) passes() uint32 {
	if replay.splits() {
		return gpuFinderRawPass
	}
	return gpuFinderDiagnosticPassSet
}

// readParts submits the parts of the batch a frame needs and returns the result
// of the last. A geometry head's result is the pass head's only where the
// device would have run the later geometries without work. Otherwise they
// follow against the same resident state, one more submission and download,
// and the next frame submits them with its head. A frame that ran them gives
// the head back to the next frame where its result shows they sampled
// nothing, so one hard frame does not cost every later one the part.
func (replay *gpuLevelReplay) readParts(submit func(gpuBatchPart) ([]byte, error)) ([]byte, error) {
	part := replay.firstPart()
	out, err := submit(part)
	if err != nil {
		return nil, err
	}
	// The geometries change none of the words their verdict reads, so it is
	// the same on a result that ran them as on the head's.
	replay.geometryHeadMissed = !gpuBatchGeometriesSettled(out)
	if part.geometryHead && replay.geometryHeadMissed {
		return submit(gpuBatchPart{geometryTail: true})
	}
	return out, nil
}

// gpuBatchGeometriesSettled reports whether the geometries after the first
// would have sampled nothing. Each reads one alternative to a constructed
// corner, and a decision without a quad, a declined one or one without
// alternatives has none.
func gpuBatchGeometriesSettled(out []byte) bool {
	decision, ok := gpuBatchDecisionOf(out)
	return ok && (decision.have == 0 || decision.declined != 0 || decision.alternatives == 0)
}

// gpuBatchDecision is the current family's decision as a batch result carries
// it.
type gpuBatchDecision struct {
	have, consistent, declined, alternatives uint32
}

func gpuBatchDecisionOf(out []byte) (gpuBatchDecision, bool) {
	if len(out) < (gpuPrimaryResultBatchStatus+gpuPrimaryBatchStateWords)*4 {
		return gpuBatchDecision{}, false
	}
	word := func(index int) uint32 {
		return binary.LittleEndian.Uint32(out[(gpuPrimaryResultBatchStatus+index)*4:])
	}
	return gpuBatchDecision{
		have:         word(gpuFinderDecisionHave),
		consistent:   word(gpuFinderDecisionConsistent),
		declined:     word(gpuFinderDecisionDeclined),
		alternatives: word(gpuFinderDecisionAlternatives),
	}, true
}

// gpuReplayRecording is a recording under way: done closes when it ends, and
// demanded tells a frame's from one made ahead.
type gpuReplayRecording struct {
	done     chan struct{}
	demanded bool
}

// gpuReplayKey names one recorded batch: a stream that reads the historical
// families only where the current one failed keeps a recording of each.
type gpuReplayKey struct {
	level    int
	families FinderFamilySet
}

func (replay *gpuLevelReplay) matches(
	variants, secondVariants []wire.Variant, mode int,
) bool {
	return replay.mode == mode &&
		slices.Equal(replay.variants, variants) &&
		slices.Equal(replay.secondVariants, secondVariants)
}

// close waits for nothing: a replay is only ever closed between submissions.
func (replay *gpuLevelReplay) close(pool *gpuRouteContextPool) error {
	err := replay.closeRecording()
	pool.unpin(replay.ctx)
	return err
}

// closeRecording releases everything but the context, which stays pinned.
func (replay *gpuLevelReplay) closeRecording() error {
	var errs []error
	for _, part := range replay.parts {
		errs = append(errs, part.recording.Close())
		for _, release := range part.temporaries {
			release()
		}
	}
	return errors.Join(errs...)
}

// ReplayLevelBatch is DecodeLevelCurrentBatch for a stream of frames of one
// geometry. The first call for a level records its batch into reusable
// recordings unless PrepareLevelReplay already has; every call submits them
// against the frame ReplaceBase last uploaded and reads the batch they
// download. A current-family frame runs the raw finder pass alone, as a
// stream's host locate does, and its batch is weighed against that pass; one
// that needs the later geometries pays one more submission and download, so a
// call submits at most two parts. Recording a part
// on a fresh context, or after a recording or submission on it failed, first
// submits the cache preparation of settleReplayCaches. The context it was
// recorded against stays with the session until Close or a call with other
// variants, so a frame pays for the device work and not for recording it.
// Where the device has no room for a recording, the ones PrepareLevelReplay
// made and no frame has read give up theirs.
//
// The returned detector is the frame's and is valid until the next call; the
// release does nothing and is returned for the shape of the ordinary batch.
func (session *GPUDecodeSession) ReplayLevelBatch(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
) (*PrimaryDetector, PrimaryBatch, func(), error) {
	workspace, err := session.enter()
	if err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	defer session.leave()
	if err := workspace.replayKernelsReady(level); err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	key := gpuReplayKey{level: level, families: families}
	replay, err := session.levelReplay(workspace, key, variants, secondVariants, mode, true)
	if err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	out, err := replay.readParts(func(part gpuBatchPart) ([]byte, error) {
		return session.demandReplayPart(workspace, replay, part)
	})
	if err != nil {
		// A failed submission leaves the resident caches in an unknown state,
		// which the recording assumed, so it goes and the level records anew.
		session.primaryMu.Lock()
		delete(session.replays, key)
		session.primaryMu.Unlock()
		return nil, PrimaryBatch{}, nil, errors.Join(
			fmt.Errorf("jabcode: replay GPU level %d: %w", level, err),
			replay.close(workspace.contexts),
		)
	}
	batch, _, err := replay.ctx.parseLevelBatch(
		level, out, variants, secondVariants, families, replay.passes(),
	)
	if err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	channels, materialize := replay.ctx.resident.LazyChannels(replay.width, replay.height)
	detector := replay.ctx.newResidentDetector(
		replay.width, replay.height, mode, nil, channels, materialize,
	)
	return detector, batch, func() {}, nil
}

// demandReplayPart submits a part of the replay a frame is reading. A part no
// frame has needed before is recorded first, and takes back memory from the
// recordings made ahead as the replay's first part did.
func (session *GPUDecodeSession) demandReplayPart(
	workspace *gpuDecodeWorkspace, replay *gpuLevelReplay, part gpuBatchPart,
) ([]byte, error) {
	_, err := workspace.replayPart(replay, part)
	if gpuReplayLacksMemory(err) && session.yieldRecordedAhead(workspace.contexts) {
		_, err = workspace.replayPart(replay, part)
	}
	if err != nil {
		return nil, err
	}
	return workspace.submitReplayPart(replay, part)
}

// PrepareLevelReplay records a level's batch for ReplayLevelBatch before a
// frame asks for it, so the frame that first reads the level pays for the
// device work alone. It records nothing where the key already has a
// recording, and never replaces one: a recording with other variants is
// ReplayLevelBatch's to replace, since it is the only caller that submits it.
// Kernels still compiling are an error rather than a wait, because a wait
// would hold the session open against a Close for as long as they compile. A
// frame's ReplaceBase is waited out instead, since it reopens the pool within
// the frame. Once ReplayLevelBatch has taken back the memory of a recording
// made here, every later call is an error.
func (session *GPUDecodeSession) PrepareLevelReplay(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
) error {
	workspace, err := session.enter()
	if err != nil {
		return err
	}
	defer session.leave()
	if err := workspace.replayKernelsReady(level); err != nil {
		return err
	}
	key := gpuReplayKey{level: level, families: families}
	for {
		_, err = session.levelReplay(workspace, key, variants, secondVariants, mode, false)
		if !errors.Is(err, errGPURoutePoolDraining) {
			return err
		}
		if err := workspace.contexts.awaitReopen(session.closing.Load); err != nil {
			return err
		}
	}
}

func (workspace *gpuDecodeWorkspace) replayKernelsReady(level int) error {
	if level < 0 || level >= len(workspace.ladder.levels) {
		return fmt.Errorf("jabcode: invalid GPU decode level %d", level)
	}
	if !workspace.kernels.finderChainsReady() ||
		!workspace.kernels.pitchLagKernelsReady() ||
		!workspace.kernels.directionalFinderChainReady() {
		return fmt.Errorf("jabcode: GPU primary batch kernels are still warming")
	}
	return workspace.kernels.directionalFinderChainError()
}

// levelReplay returns key's recording, recording it when there is none. One
// caller records a key at a time and the others wait for its recording: two
// recordings of one key would each pin a context, and the map could release
// only one. A demanded key is one a frame waits for. Only it replaces a
// recording with other variants, where levelReplay otherwise returns nil
// without recording, and only it takes back memory from recordings made ahead.
func (session *GPUDecodeSession) levelReplay(
	workspace *gpuDecodeWorkspace,
	key gpuReplayKey,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	mode int,
	demanded bool,
) (*gpuLevelReplay, error) {
	session.primaryMu.Lock()
	for session.recording[key] != nil {
		done := session.recording[key].done
		session.primaryMu.Unlock()
		<-done
		session.primaryMu.Lock()
	}
	stale := session.replays[key]
	switch {
	case stale != nil && stale.matches(variants, secondVariants, mode):
		stale.demanded = stale.demanded || demanded
		session.primaryMu.Unlock()
		return stale, nil
	case stale != nil && !demanded:
		session.primaryMu.Unlock()
		return nil, nil
	case !demanded && session.aheadStopped:
		session.primaryMu.Unlock()
		return nil, fmt.Errorf("jabcode: no GPU memory to record level %d ahead", key.level)
	}
	delete(session.replays, key)
	under := &gpuReplayRecording{done: make(chan struct{}), demanded: demanded}
	if session.recording == nil {
		session.recording = make(map[gpuReplayKey]*gpuReplayRecording)
	}
	session.recording[key] = under
	session.primaryMu.Unlock()

	var replay *gpuLevelReplay
	var err error
	if stale != nil {
		err = stale.close(workspace.contexts)
	}
	if err == nil {
		phaseprobe.Markf("level.replay.record.start", "level=%d", key.level)
		replay, err = workspace.recordLevelReplay(key.level, variants, secondVariants, key.families, mode)
		if demanded && gpuReplayLacksMemory(err) && session.yieldRecordedAhead(workspace.contexts) {
			replay, err = workspace.recordLevelReplay(key.level, variants, secondVariants, key.families, mode)
		}
		phaseprobe.Markf("level.replay.record.end", "level=%d error=%t", key.level, err != nil)
	}
	session.primaryMu.Lock()
	if replay != nil {
		replay.demanded = demanded
		if session.replays == nil {
			session.replays = make(map[gpuReplayKey]*gpuLevelReplay)
		}
		session.replays[key] = replay
	}
	delete(session.recording, key)
	session.primaryMu.Unlock()
	close(under.done)
	return replay, err
}

// gpuReplayLacksMemory reports whether a recording failed for want of memory
// that other recordings may hold. A canvas that exceeds the device budget
// alone is not such a failure: nothing given back would make it fit.
func gpuReplayLacksMemory(err error) bool {
	return errors.Is(err, errGPURoutePoolBusy) ||
		errors.Is(err, errGPURoutePoolFull) ||
		errors.Is(err, vulki.ErrOutOfDeviceMemory)
}

// yieldRecordedAhead gives back the memory of every batch that was recorded
// ahead and that no frame has read. It also ends recording ahead for the
// session, since whatever that recorded again a later frame would take back
// again. It reports false when it has run before and there is nothing left to
// give.
func (session *GPUDecodeSession) yieldRecordedAhead(pool *gpuRouteContextPool) bool {
	session.primaryMu.Lock()
	if session.aheadStopped {
		session.primaryMu.Unlock()
		return false
	}
	session.aheadStopped = true
	var ahead []*gpuReplayRecording
	for _, under := range session.recording {
		if !under.demanded {
			ahead = append(ahead, under)
		}
	}
	session.primaryMu.Unlock()
	for _, under := range ahead {
		<-under.done
	}
	var retired []*gpuRouteContext
	session.primaryMu.Lock()
	for key, replay := range session.replays {
		if !replay.demanded {
			delete(session.replays, key)
			_ = replay.closeRecording()
			retired = append(retired, replay.ctx)
		}
	}
	session.primaryMu.Unlock()
	pool.retirePinned(retired)
	return true
}

// recordLevelReplay leases a context for a level and records the part of its
// batch a frame submits first, which keeps the lease pinned. The lease is
// pinned from the start: recording runs nothing on the ladder, so a
// ReplaceBase need not wait for a recording made beside the stream's frames.
func (workspace *gpuDecodeWorkspace) recordLevelReplay(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
) (*gpuLevelReplay, error) {
	retained := workspace.ladder.levels[level]
	// A stream holds one pinned context per level it replays, so waiting for a
	// lease could wait on its own.
	ctx, err := workspace.contexts.acquireWaiting(retained.width, retained.height, nil, false)
	if err != nil {
		return nil, err
	}
	workspace.contexts.pin()
	replay := &gpuLevelReplay{
		ctx:            ctx,
		parts:          make(map[gpuBatchPart]*gpuReplayPart),
		level:          level,
		width:          retained.width,
		height:         retained.height,
		mode:           mode,
		variants:       slices.Clone(variants),
		secondVariants: slices.Clone(secondVariants),
		families:       families,
	}
	if _, err := workspace.replayPart(replay, replay.firstPart()); err != nil {
		workspace.contexts.unpin(ctx)
		return nil, err
	}
	return replay, nil
}

// replayPart returns a part of the replay's batch, recording it into a reusable
// recording the first time a frame needs it.
func (workspace *gpuDecodeWorkspace) replayPart(
	replay *gpuLevelReplay, part gpuBatchPart,
) (*gpuReplayPart, error) {
	if recorded := replay.parts[part]; recorded != nil {
		return recorded, nil
	}
	ctx := replay.ctx
	recorder, err := workspace.ladder.device.NewReusableRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU level %d replay recorder: %w", replay.level, err)
	}
	fail := func(err error) (*gpuReplayPart, error) {
		_ = recorder.Close()
		for _, release := range ctx.resident.takeFoldTemporaries() {
			release()
		}
		ctx.resident.settleFoldLocateBatch(false)
		return nil, err
	}
	if err := ctx.resident.settleReplayCaches(); err != nil {
		return fail(err)
	}
	if !part.geometryTail {
		if _, err := ctx.recordPrimaryBatchDetector(
			workspace.ladder.levels[replay.level], replay.mode, replay.families, nil, false, recorder,
		); err != nil {
			return fail(err)
		}
	}
	out, err := ctx.resident.foldLocateBatchResident(
		replay.variants, replay.secondVariants, replay.families, nil, ctx.preparer, nil, 0, recorder, nil, part,
	)
	if err != nil {
		return fail(err)
	}
	recording, err := workspace.sealReplay(recorder)
	if err != nil {
		return fail(fmt.Errorf("jabcode: seal GPU level %d replay: %w", replay.level, err))
	}
	recorded := &gpuReplayPart{
		recording:   recording,
		temporaries: ctx.resident.takeFoldTemporaries(),
		out:         out,
	}
	replay.parts[part] = recorded
	return recorded, nil
}

// submitReplayPart submits one part of a replay against the frame ReplaceBase
// last uploaded and returns the result it downloaded.
func (workspace *gpuDecodeWorkspace) submitReplayPart(
	replay *gpuLevelReplay, part gpuBatchPart,
) ([]byte, error) {
	recorded, err := workspace.replayPart(replay, part)
	if err != nil {
		return nil, err
	}
	phaseprobe.Markf("level.replay.submit.start", "level=%d part=%s", replay.level, part)
	submission, err := recorded.recording.Submit()
	if err == nil {
		err = submission.Wait()
	}
	phaseprobe.Markf("level.replay.submit.end", "level=%d part=%s error=%t", replay.level, part, err != nil)
	replay.ctx.resident.settleFoldLocateBatch(err == nil)
	if err != nil {
		return nil, err
	}
	publishGPUStages(submission, recorded.recording,
		"replay level=%d part=%s families=%d", replay.level, part, replay.families)
	phaseprobe.Count("download.primary_result_batch", len(recorded.out))
	return recorded.out, nil
}

// settleReplayCaches clears the payload caches and builds the metadata rows in
// a submission of their own. A fold records the cache clears and the row build
// only while the resident marks them needed, and a reusable recording replays
// whatever it recorded: recorded against a stale cache, every frame would clear
// it again, and the LDPC matrix and permutation builders, which skip their work
// while their resident key still matches, would rebuild on every frame.
func (resident *gpuResidentBinarizer) settleReplayCaches() error {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if !resident.ldpcMatrixCacheDirty && !resident.permutationCacheDirty &&
		resident.metadataRowsReady {
		return nil
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return fmt.Errorf("jabcode: create GPU replay cache recorder: %w", err)
	}
	defer recorder.Close()
	if resident.ldpcMatrixCacheDirty {
		if err := recorder.Fill(resident.ldpcMatrixCache, 0, gpuLDPCMatrixCacheWords*4, 0); err != nil {
			return fmt.Errorf("jabcode: clear GPU LDPC matrix cache: %w", err)
		}
	}
	if resident.permutationCacheDirty {
		if err := recorder.Fill(
			resident.payloadPermutationCache, 0, gpuPayloadPermutationCacheWords*4, 0,
		); err != nil {
			return fmt.Errorf("jabcode: clear GPU permutation cache: %w", err)
		}
	}
	if err := recorder.Barrier(resident.ldpcMatrixCache, resident.payloadPermutationCache); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU replay caches: %w", err)
	}
	if err := resident.recordMetadataRows(recorder); err != nil {
		return err
	}
	if err := submitAndWait(recorder); err != nil {
		return fmt.Errorf("jabcode: settle GPU replay caches: %w", err)
	}
	resident.ldpcMatrixCacheDirty = false
	resident.permutationCacheDirty = false
	resident.metadataRowsReady = true
	return nil
}

// closeReplays releases every recorded level, with its pinned context.
func (session *GPUDecodeSession) closeReplays() error {
	if session == nil || session.workspace == nil {
		return nil
	}
	session.primaryMu.Lock()
	replays := session.replays
	session.replays = nil
	session.primaryMu.Unlock()
	var errs []error
	for _, replay := range replays {
		errs = append(errs, replay.close(session.workspace.contexts))
	}
	return errors.Join(errs...)
}
