//go:build !js

package detect

import (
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
type gpuLevelReplay struct {
	ctx            *gpuRouteContext
	recording      *vulki.Recording
	temporaries    []func()
	out            []byte
	width, height  int
	mode           int
	variants       []wire.Variant
	secondVariants []wire.Variant
	families       FinderFamilySet
	// demanded is set once a frame has asked for the recording. Until then it
	// was only recorded ahead, and gives way to one a frame does ask for.
	// Guarded by the session's primaryMu.
	demanded bool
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
	err := replay.recording.Close()
	for _, release := range replay.temporaries {
		release()
	}
	return err
}

// ReplayLevelBatch is DecodeLevelCurrentBatch for a stream of frames of one
// geometry. The first call for a level records its batch into a reusable
// recording unless PrepareLevelReplay already has; every call submits that
// recording against the frame ReplaceBase last uploaded and reads the batch it
// downloads. The context it was recorded against stays with the session until
// Close or a call with other variants, so a frame pays for the device work and
// not for recording it. Where the device has no room for the recording, the
// ones PrepareLevelReplay made and no frame has read give up theirs.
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
	resident := replay.ctx.resident
	phaseprobe.Markf("level.replay.submit.start", "level=%d", level)
	submission, err := replay.recording.Submit()
	if err == nil {
		err = submission.Wait()
	}
	phaseprobe.Markf("level.replay.submit.end", "level=%d error=%t", level, err != nil)
	resident.settleFoldLocateBatch(err == nil)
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
	publishGPUStages(submission, replay.recording, "replay level=%d families=%d", level, families)
	phaseprobe.Count("download.primary_result_batch", len(replay.out))
	batch, _, err := replay.ctx.parseLevelBatch(
		level, replay.out, variants, secondVariants, families,
	)
	if err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	channels, materialize := resident.LazyChannels(replay.width, replay.height)
	detector := replay.ctx.newResidentDetector(
		replay.width, replay.height, mode, nil, channels, materialize,
	)
	return detector, batch, func() {}, nil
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

// recordLevelReplay leases a context for a level and records its batch into a
// reusable recording, which keeps the lease pinned. The lease is pinned from
// the start: recording runs nothing on the ladder, so a ReplaceBase need not
// wait for a recording made beside the stream's frames.
func (workspace *gpuDecodeWorkspace) recordLevelReplay(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
) (replay *gpuLevelReplay, err error) {
	retained := workspace.ladder.levels[level]
	// A stream holds one pinned context per level it replays, so waiting for a
	// lease could wait on its own.
	ctx, err := workspace.contexts.acquireWaiting(retained.width, retained.height, nil, false)
	if err != nil {
		return nil, err
	}
	workspace.contexts.pin()
	recorder, err := workspace.ladder.device.NewReusableRecorder()
	if err != nil {
		workspace.contexts.unpin(ctx)
		return nil, fmt.Errorf("jabcode: create GPU level %d replay recorder: %w", level, err)
	}
	fail := func(err error) (*gpuLevelReplay, error) {
		_ = recorder.Close()
		for _, release := range ctx.resident.takeFoldTemporaries() {
			release()
		}
		ctx.resident.settleFoldLocateBatch(false)
		workspace.contexts.unpin(ctx)
		return nil, err
	}
	if err := ctx.resident.settleReplayCaches(); err != nil {
		return fail(err)
	}
	if _, err := ctx.recordPrimaryBatchDetector(
		retained, mode, families, nil, false, recorder,
	); err != nil {
		return fail(err)
	}
	out, err := ctx.resident.foldLocateBatchResident(
		variants, secondVariants, families, nil, ctx.preparer, nil, 0, recorder, nil,
	)
	if err != nil {
		return fail(err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		return fail(fmt.Errorf("jabcode: seal GPU level %d replay: %w", level, err))
	}
	return &gpuLevelReplay{
		ctx:            ctx,
		recording:      recording,
		temporaries:    ctx.resident.takeFoldTemporaries(),
		out:            out,
		width:          retained.width,
		height:         retained.height,
		mode:           mode,
		variants:       slices.Clone(variants),
		secondVariants: slices.Clone(secondVariants),
		families:       families,
	}, nil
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
