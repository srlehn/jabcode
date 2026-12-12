//go:build !js

package detect

import (
	"image"
	"image/color"
	"image/draw"
	"sync"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestPrepareLevelReplayWaitsOutReplaceBase prepares every level while frames
// keep replacing the base, as a stream's recording ahead runs beside its
// frames: each drain is waited out, and every level ends with one recording
// and one pinned context.
func TestPrepareLevelReplayWaitsOutReplaceBase(t *testing.T) {
	session, frame := openReplayTestSession(t)
	variants := []wire.Variant{wire.ISO23634}
	families := FinderFamilyCurrent.Mask()
	levels := len(session.workspace.ladder.levels)
	prepared := make(chan error, 1)
	go func() {
		for level := range levels {
			if err := session.PrepareLevelReplay(level, variants, nil, families, IntensiveDetect); err != nil {
				prepared <- err
				return
			}
		}
		prepared <- nil
	}()
	base := core.BitmapFromImage(frame)
	for range 20 {
		if err := session.ReplaceBase(base); err != nil {
			t.Fatalf("replace base: %v", err)
		}
	}
	if err := <-prepared; err != nil {
		t.Fatalf("prepare beside ReplaceBase: %v", err)
	}
	pool := session.workspace.contexts
	pool.mu.Lock()
	pinned := pool.pinned
	pool.mu.Unlock()
	if len(session.replays) != levels || pinned != levels {
		t.Fatalf("%d recordings and %d pinned contexts, want %d of each", len(session.replays), pinned, levels)
	}
}

// openReplayTestSession opens an automatic two-level session over a frame
// holding one symbol, with the replay kernels compiled.
func openReplayTestSession(t *testing.T) (*GPUDecodeSession, image.Image) {
	t.Helper()
	size := image.Pt(1280, 1024)
	if err := AutomaticGPURouteAvailable(size.X, size.Y); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1},
		[]byte("a prepared level batch is the one the frame replays"))
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	frame := image.NewNRGBA(image.Rect(0, 0, size.X, size.Y))
	draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255}),
		image.Point{}, draw.Src)
	draw.Draw(frame, symbol.Bounds().Sub(symbol.Bounds().Min).Add(image.Pt(32, 32)),
		symbol, symbol.Bounds().Min, draw.Src)
	session, err := NewAutomaticGPUDecodeSession(core.BitmapFromImage(frame), 2)
	if err != nil || session == nil {
		t.Fatalf("session: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile replay kernels: %v", err)
	}
	return session, frame
}

// TestPreparedLevelReplayIsTheOneTheFrameReplays prepares a level's batch
// while a frame replays the same level, as a stream's recording ahead can,
// and requires one recording and one pinned context between them. A prepare
// with other variants leaves the frame's recording alone.
func TestPreparedLevelReplayIsTheOneTheFrameReplays(t *testing.T) {
	session, _ := openReplayTestSession(t)
	pinned := func() int {
		pool := session.workspace.contexts
		pool.mu.Lock()
		defer pool.mu.Unlock()
		return pool.pinned
	}
	variants := []wire.Variant{wire.ISO23634}
	families := FinderFamilyCurrent.Mask()
	key := gpuReplayKey{level: 0, families: families}

	var wg sync.WaitGroup
	var prepareErr, replayErr error
	wg.Add(2)
	go func() {
		defer wg.Done()
		prepareErr = session.PrepareLevelReplay(0, variants, nil, families, IntensiveDetect)
	}()
	go func() {
		defer wg.Done()
		_, _, release, err := session.ReplayLevelBatch(0, variants, nil, families, IntensiveDetect)
		if err == nil {
			release()
		}
		replayErr = err
	}()
	wg.Wait()
	if prepareErr != nil || replayErr != nil {
		t.Fatalf("prepare: %v, replay: %v", prepareErr, replayErr)
	}
	recorded := session.replays[key]
	if len(session.replays) != 1 || recorded == nil || pinned() != 1 {
		t.Fatalf("%d recordings and %d pinned contexts, want one of each", len(session.replays), pinned())
	}

	if err := session.PrepareLevelReplay(0, []wire.Variant{wire.CurrentC}, nil, families, IntensiveDetect); err != nil {
		t.Fatalf("prepare other variants: %v", err)
	}
	if err := session.PrepareLevelReplay(1, variants, nil, families, IntensiveDetect); err != nil {
		t.Fatalf("prepare level 1: %v", err)
	}
	if session.replays[key] != recorded || len(session.replays) != 2 || pinned() != 2 {
		t.Fatalf("after preparing other variants and level 1: %d recordings, %d pinned, level 0 kept %t",
			len(session.replays), pinned(), session.replays[key] == recorded)
	}
}
