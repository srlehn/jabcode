//go:build !js

package detect

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestPrepareLevelReplayWaitsOutReplaceBase prepares every level while frames
// keep replacing the base, as a stream's recording ahead runs beside its
// frames: each drain is waited out, and every level ends with one recording
// and one pinned context.
func TestPrepareLevelReplayWaitsOutReplaceBase(t *testing.T) {
	session, frame := openReplayTestSession(t, 2)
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

// openReplayTestSession opens an automatic session over a frame holding one
// symbol, with the replay kernels compiled.
func openReplayTestSession(t *testing.T, levels int) (*GPUDecodeSession, image.Image) {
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
	session, err := NewAutomaticGPUDecodeSession(core.BitmapFromImage(frame), levels)
	if err != nil || session == nil {
		t.Fatalf("session: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile replay kernels: %v", err)
	}
	return session, frame
}

// TestReplayPartsEndWithTheWholeBatch submits a level's batch in parts, from
// every state of the two splits, on a frame its heads settle, a blank one that
// needs the retry passes and two whose bottom-right finder is whitened or
// dimmed, so that its corner is constructed or sought. Each must end with the
// whole batch's result, byte for byte, and the frames must between them take
// the paths that settle and the one that needs the passes.
//
// A geometry tail does work only beside a constructed corner with ranked
// alternatives, which no drawn frame gives once the local seek has run, so
// the tail is also submitted after every head whose passes settled: running
// the later geometries on the head's state must leave the whole batch's
// result as well.
func TestReplayPartsEndWithTheWholeBatch(t *testing.T) {
	session, frame := openReplayTestSession(t, 1)
	ink := image.Rectangle{Min: frame.Bounds().Max, Max: frame.Bounds().Min}
	for y := frame.Bounds().Min.Y; y < frame.Bounds().Max.Y; y++ {
		for x := frame.Bounds().Min.X; x < frame.Bounds().Max.X; x++ {
			if r, g, b, _ := frame.At(x, y).RGBA(); r&g&b != 0xffff {
				ink = ink.Union(image.Rect(x, y, x+1, y+1))
			}
		}
	}
	white := image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255})
	blank := image.NewNRGBA(frame.Bounds())
	draw.Draw(blank, blank.Bounds(), white, image.Point{}, draw.Src)
	// Nine of the symbol's twelve-pixel modules cover its bottom-right finder.
	finder := image.Rectangle{Min: ink.Max.Sub(image.Pt(9*12, 9*12)), Max: ink.Max}
	occluded := image.NewNRGBA(frame.Bounds())
	draw.Draw(occluded, occluded.Bounds(), frame, image.Point{}, draw.Src)
	draw.Draw(occluded, finder, white, image.Point{}, draw.Src)
	dimmed := image.NewNRGBA(frame.Bounds())
	draw.Draw(dimmed, dimmed.Bounds(), frame, image.Point{}, draw.Src)
	for y := finder.Min.Y; y < finder.Max.Y; y++ {
		for x := finder.Min.X; x < finder.Max.X; x++ {
			c := dimmed.NRGBAAt(x, y)
			dimmed.SetNRGBA(x, y, color.NRGBA{R: c.R / 2, G: c.G / 2, B: c.B / 2, A: 255})
		}
	}

	variants := []wire.Variant{wire.ISO23634}
	key := gpuReplayKey{level: 0, families: FinderFamilyCurrent.Mask()}
	paths := map[string]bool{}
	for _, test := range []struct {
		name  string
		frame image.Image
	}{{"symbol", frame}, {"blank", blank}, {"occluded", occluded}, {"dimmed", dimmed}} {
		if err := session.ReplaceBase(core.BitmapFromImage(test.frame)); err != nil {
			t.Fatalf("%s: replace base: %v", test.name, err)
		}
		workspace, err := session.enter()
		if err != nil {
			t.Fatal(err)
		}
		replay, err := session.levelReplay(workspace, key, variants, nil, IntensiveDetect, true)
		if err != nil {
			session.leave()
			t.Fatalf("%s: record: %v", test.name, err)
		}
		whole, err := workspace.submitReplayPart(replay, gpuBatchPart{})
		if err != nil {
			session.leave()
			t.Fatalf("%s: whole batch: %v", test.name, err)
		}
		whole = bytes.Clone(whole)
		check := func(path string, out []byte, err error) {
			t.Helper()
			if err != nil {
				t.Errorf("%s: %s: %v", test.name, path, err)
				return
			}
			if !bytes.Equal(out, whole) {
				at := 0
				for at < len(whole) && at < len(out) && out[at] == whole[at] {
					at++
				}
				t.Errorf("%s: %s ends with a result unlike the whole batch's from word %d",
					test.name, path, at/4)
			}
		}
		for _, missed := range [][2]bool{{false, false}, {true, false}, {false, true}, {true, true}} {
			replay.passHeadMissed, replay.geometryHeadMissed = missed[0], missed[1]
			var parts []string
			out, err := replay.readParts(func(part gpuBatchPart) ([]byte, error) {
				parts = append(parts, part.String())
				return workspace.submitReplayPart(replay, part)
			})
			path := strings.Join(parts, ",")
			paths[path] = true
			check(path, out, err)
		}
		for _, head := range []gpuBatchPart{
			{passHead: true, geometryHead: true}, {geometryHead: true},
		} {
			out, err := workspace.submitReplayPart(replay, head)
			if err != nil {
				t.Errorf("%s: %s: %v", test.name, head, err)
				continue
			}
			if head.passHead && !gpuBatchPassesSettled(out) {
				continue
			}
			out, err = workspace.submitReplayPart(replay, gpuBatchPart{geometryTail: true})
			check(head.String()+",geometry-tail", out, err)
		}
		session.leave()
	}
	for _, path := range []string{"heads", "heads,geometry-head"} {
		if !paths[path] {
			t.Errorf("no frame took %s, only %v", path, slices.Sorted(maps.Keys(paths)))
		}
	}
}

// TestReplayPartsGiveTheHeadBack walks one level's replay through frames whose
// heads miss and settle, on results built by hand. The frame after a miss runs
// the part with its head, and the frame after one whose result shows the head
// alone would have settled it tries the head again. A decline does not say
// which pass made it, so it gives nothing back.
func TestReplayPartsGiveTheHeadBack(t *testing.T) {
	type decision struct{ have, consistent, declined, alternatives, pass uint32 }
	result := func(d decision) []byte {
		out := make([]byte, (gpuPrimaryResultBatchStatus+gpuPrimaryBatchStateWords)*4)
		put := func(index int, value uint32) {
			binary.LittleEndian.PutUint32(out[(gpuPrimaryResultBatchStatus+index)*4:], value)
		}
		put(gpuFinderDecisionHave, d.have)
		put(gpuFinderDecisionConsistent, d.consistent)
		put(gpuFinderDecisionDeclined, d.declined)
		put(gpuFinderDecisionAlternatives, d.alternatives)
		put(gpuFinderDecisionMode, d.pass)
		return out
	}
	// A scene is the decision as the first pass leaves it and as all the
	// passes leave it.
	type scene struct{ head, passes decision }
	laterPass := scene{decision{have: 1}, decision{have: 1, consistent: 1, pass: 1}}
	declined := scene{decision{declined: 1}, decision{declined: 1}}
	firstPass := scene{decision{have: 1, consistent: 1}, decision{have: 1, consistent: 1}}
	constructed := decision{have: 1, consistent: 1, alternatives: 2}
	alternatives := scene{constructed, constructed}
	replay := &gpuLevelReplay{families: FinderFamilyCurrent.Mask()}
	for i, frame := range []struct {
		scene
		want string
	}{
		{laterPass, "heads,geometry-head"},
		{declined, "geometry-head"},
		{firstPass, "geometry-head"},
		{firstPass, "heads"},
		{alternatives, "heads,geometry-tail"},
		{alternatives, "pass-head"},
		{firstPass, "pass-head"},
		{firstPass, "heads"},
	} {
		var parts []string
		var last []byte
		if _, err := replay.readParts(func(part gpuBatchPart) ([]byte, error) {
			parts = append(parts, part.String())
			switch {
			case part.geometryTail:
			case part.passHead:
				last = result(frame.head)
			default:
				last = result(frame.passes)
			}
			return last, nil
		}); err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(parts, ","); got != frame.want {
			t.Errorf("frame %d submitted %s, want %s", i, got, frame.want)
		}
	}
}

// TestPreparedLevelReplayIsTheOneTheFrameReplays prepares a level's batch
// while a frame replays the same level, as a stream's recording ahead can,
// and requires one recording and one pinned context between them. A prepare
// with other variants leaves the frame's recording alone.
func TestPreparedLevelReplayIsTheOneTheFrameReplays(t *testing.T) {
	session, _ := openReplayTestSession(t, 2)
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

// emptyReplayTestPool retires the contexts the session was warmed with, so a
// recording has to create its own, and restores what a test changes about the
// pool, which outlives the session in the cached workspace.
func emptyReplayTestPool(t *testing.T, session *GPUDecodeSession) *gpuRouteContextPool {
	t.Helper()
	pool := session.workspace.contexts
	pool.mu.Lock()
	defer pool.mu.Unlock()
	for _, ctx := range pool.free {
		if err := ctx.Close(); err != nil {
			t.Fatalf("retire warmed context: %v", err)
		}
	}
	pool.dropLiveLocked(pool.free)
	pool.free = nil
	create, budget, known := pool.create, pool.budget, pool.budgetKnown
	t.Cleanup(func() {
		pool.mu.Lock()
		defer pool.mu.Unlock()
		pool.create, pool.budget, pool.budgetKnown = create, budget, known
	})
	return pool
}

// TestReplayWaitsOutAnotherKeysContext asks for one level while the context
// of another, recorded ahead, is still being created. Both fit the device, so
// the frame's level has to come back read rather than refused.
func TestReplayWaitsOutAnotherKeysContext(t *testing.T) {
	session, _ := openReplayTestSession(t, 2)
	pool := emptyReplayTestPool(t, session)
	variants := []wire.Variant{wire.ISO23634}
	families := FinderFamilyCurrent.Mask()
	creating, finish := make(chan struct{}), make(chan struct{})
	var first sync.Once
	pool.create = func(capWidth, capHeight int) (*gpuRouteContext, error) {
		first.Do(func() {
			close(creating)
			<-finish
		})
		return newGPURouteContext(pool.device, pool.kernels, pool.ladder, capWidth, capHeight)
	}

	prepared, replayed := make(chan error, 1), make(chan error, 1)
	go func() {
		prepared <- session.PrepareLevelReplay(0, variants, nil, families, IntensiveDetect)
	}()
	<-creating
	go func() {
		_, _, _, err := session.ReplayLevelBatch(1, variants, nil, families, IntensiveDetect)
		replayed <- err
	}()
	select {
	case err := <-replayed:
		close(finish)
		<-prepared
		t.Fatalf("replay ended before the other level's context existed: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	close(finish)
	if err := <-prepared; err != nil {
		t.Fatalf("prepare level 0: %v", err)
	}
	if err := <-replayed; err != nil {
		t.Fatalf("replay level 1: %v", err)
	}
	if len(session.replays) != 2 {
		t.Fatalf("%d recordings, want both levels", len(session.replays))
	}
}

// TestReplayTakesBackMemoryRecordedAhead asks for a level the device has room
// for only without another, smaller one that was recorded ahead and never
// read. The same call has to record it, the recording a frame did ask for has
// to survive, and nothing may be recorded ahead afterwards. The memory runs
// out once by the pool's own budget and once in the driver.
func TestReplayTakesBackMemoryRecordedAhead(t *testing.T) {
	variants := []wire.Variant{wire.ISO23634}
	families := FinderFamilyCurrent.Mask()
	key := func(level int) gpuReplayKey { return gpuReplayKey{level: level, families: families} }
	for _, test := range []struct {
		name  string
		limit func(pool *gpuRouteContextPool, need uint64)
	}{
		{"budget", func(pool *gpuRouteContextPool, need uint64) {
			asked := pool.live[0].deviceBytes
			pool.budget, pool.budgetKnown = asked+need, true
		}},
		{"driver", func(pool *gpuRouteContextPool, _ uint64) {
			pool.budgetKnown = false
			pool.create = func(capWidth, capHeight int) (*gpuRouteContext, error) {
				pool.mu.Lock()
				live := len(pool.live)
				pool.mu.Unlock()
				if live > 1 {
					return nil, fmt.Errorf("allocate route canvas: %w", vulki.ErrOutOfDeviceMemory)
				}
				return newGPURouteContext(pool.device, pool.kernels, pool.ladder, capWidth, capHeight)
			}
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			session, _ := openReplayTestSession(t, 3)
			pool := emptyReplayTestPool(t, session)
			if _, _, _, err := session.ReplayLevelBatch(2, variants, nil, families, IntensiveDetect); err != nil {
				t.Fatalf("replay level 2: %v", err)
			}
			asked := session.replays[key(2)]
			if err := session.PrepareLevelReplay(1, variants, nil, families, IntensiveDetect); err != nil {
				t.Fatalf("prepare level 1: %v", err)
			}
			full := session.workspace.ladder.levels[0]
			test.limit(pool, gpuRouteContextDeviceBytes(gpuRoutePadded(full.width), gpuRoutePadded(full.height)))

			if _, _, _, err := session.ReplayLevelBatch(0, variants, nil, families, IntensiveDetect); err != nil {
				t.Fatalf("replay level 0: %v", err)
			}
			if session.replays[key(0)] == nil || session.replays[key(1)] != nil || session.replays[key(2)] != asked {
				t.Fatalf("level 0 recorded %t, level 1 given up %t, level 2 kept %t, want all three",
					session.replays[key(0)] != nil, session.replays[key(1)] == nil, session.replays[key(2)] == asked)
			}
			if pool.pinned != 2 || len(pool.live) != 2 {
				t.Fatalf("%d pinned and %d live contexts, want the two levels a frame asked for",
					pool.pinned, len(pool.live))
			}
			if err := session.PrepareLevelReplay(1, variants, nil, families, IntensiveDetect); err == nil {
				t.Fatal("level 1 was recorded ahead again after its memory was taken back")
			}
		})
	}
}
