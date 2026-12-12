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
	err := replay.recording.Close()
	for _, release := range replay.temporaries {
		release()
	}
	pool.unpin(replay.ctx)
	return err
}

// ReplayLevelBatch is DecodeLevelCurrentBatch for a stream of frames of one
// geometry. The first call for a level records its batch into a reusable
// recording; every call submits that recording against the frame ReplaceBase
// last uploaded and reads the batch it downloads. The context it was recorded
// against stays with the session until Close or a call with other variants or
// families, so a frame pays for the device work and not for recording it.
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
	if level < 0 || level >= len(workspace.ladder.levels) {
		return nil, PrimaryBatch{}, nil, fmt.Errorf("jabcode: invalid GPU decode level %d", level)
	}
	if !workspace.kernels.finderChainsReady() ||
		!workspace.kernels.pitchLagKernelsReady() ||
		!workspace.kernels.directionalFinderChainReady() {
		return nil, PrimaryBatch{}, nil, fmt.Errorf("jabcode: GPU primary batch kernels are still warming")
	}
	if err := workspace.kernels.directionalFinderChainError(); err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	key := gpuReplayKey{level: level, families: families}
	session.primaryMu.Lock()
	replay := session.replays[key]
	if replay != nil && !replay.matches(variants, secondVariants, mode) {
		delete(session.replays, key)
		session.primaryMu.Unlock()
		if err := replay.close(workspace.contexts); err != nil {
			return nil, PrimaryBatch{}, nil, err
		}
		session.primaryMu.Lock()
		replay = nil
	}
	session.primaryMu.Unlock()
	if replay == nil {
		phaseprobe.Markf("level.replay.record.start", "level=%d", level)
		replay, err = workspace.recordLevelReplay(level, variants, secondVariants, families, mode)
		phaseprobe.Markf("level.replay.record.end", "level=%d error=%t", level, err != nil)
		if err != nil {
			return nil, PrimaryBatch{}, nil, err
		}
		session.primaryMu.Lock()
		if session.replays == nil {
			session.replays = make(map[gpuReplayKey]*gpuLevelReplay)
		}
		session.replays[key] = replay
		session.primaryMu.Unlock()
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
	phaseprobe.Count("download.primary_result_batch", len(replay.out))
	batch, _, err := replay.ctx.parseLevelBatch(
		level, replay.out, variants, secondVariants, families,
	)
	if err != nil {
		return nil, PrimaryBatch{}, nil, err
	}
	channels, materialize := resident.LazyChannels(replay.width, replay.height)
	detector := replay.ctx.newResidentDetector(
		replay.width, replay.height, mode, nil, nil, channels, nil, materialize,
	)
	return detector, batch, func() {}, nil
}

// recordLevelReplay leases a context for a level and records its batch into a
// reusable recording, which keeps the lease pinned.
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
	recorder, err := workspace.ladder.device.NewReusableRecorder()
	if err != nil {
		workspace.contexts.release(ctx)
		return nil, fmt.Errorf("jabcode: create GPU level %d replay recorder: %w", level, err)
	}
	fail := func(err error) (*gpuLevelReplay, error) {
		_ = recorder.Close()
		for _, release := range ctx.resident.takeFoldTemporaries() {
			release()
		}
		ctx.resident.settleFoldLocateBatch(false)
		workspace.contexts.release(ctx)
		return nil, err
	}
	if err := ctx.resident.settleReplayCaches(); err != nil {
		return fail(err)
	}
	if _, err := ctx.bufferPrimaryBatchDetector(
		retained.buffer, retained.width, retained.height, mode, nil, families,
		nil, false, recorder,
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
	workspace.contexts.pin()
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
