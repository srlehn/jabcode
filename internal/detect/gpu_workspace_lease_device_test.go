//go:build !js

package detect

import (
	"image"
	"image/color"
	"image/draw"
	"testing"
	"time"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestEvictedStreamSessionReleasesItsRecordings parks an automatic session
// holding a recorded level batch, as a stream does between frames, and opens
// another automatic session after it, same size and then resized. Each
// eviction must close the parked session's recording and give its pinned
// context back before the next session leases the workspace.
func TestEvictedStreamSessionReleasesItsRecordings(t *testing.T) {
	sizes := []image.Point{{1280, 1024}, {1280, 1024}, {1024, 1280}}
	for _, size := range sizes {
		if err := AutomaticGPURouteAvailable(size.X, size.Y); err != nil {
			t.Skipf("automatic device route unavailable: %v", err)
		}
	}
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1},
		[]byte("an evicted stream session releases its recordings"))
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	var parked *GPUDecodeSession
	t.Cleanup(func() { _ = parked.Close() })
	for i, size := range sizes {
		frame := image.NewNRGBA(image.Rect(0, 0, size.X, size.Y))
		draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 255, G: 255, B: 255, A: 255}),
			image.Point{}, draw.Src)
		draw.Draw(frame, symbol.Bounds().Sub(symbol.Bounds().Min).Add(image.Pt(32, 32)),
			symbol, symbol.Bounds().Min, draw.Src)
		opened := make(chan *GPUDecodeSession, 1)
		go func() {
			session, err := NewAutomaticGPUDecodeSession(core.BitmapFromImage(frame), 1)
			if err != nil {
				t.Errorf("session %d: %v", i, err)
			}
			opened <- session
		}()
		var session *GPUDecodeSession
		select {
		case session = <-opened:
		case <-time.After(30 * time.Second):
			t.Fatalf("session %d waited on the parked session", i)
		}
		if session == nil {
			t.Fatalf("session %d did not open", i)
		}
		if parked != nil {
			if !parked.closing.Load() || parked.replays != nil {
				t.Fatalf("session %d left the parked session open", i)
			}
			pool := parked.workspace.contexts
			pool.mu.Lock()
			pinned := pool.pinned
			pool.mu.Unlock()
			if pinned != 0 {
				t.Fatalf("session %d opened with %d contexts still pinned", i, pinned)
			}
		}
		parked = session
		if err := session.WaitReplayKernels(); err != nil {
			t.Fatalf("compile replay kernels: %v", err)
		}
		_, _, release, err := session.ReplayLevelBatch(0, []wire.Variant{wire.ISO23634}, nil,
			FinderFamilyCurrent.Mask(), IntensiveDetect)
		if err != nil {
			t.Fatalf("record session %d: %v", i, err)
		}
		release()
		pool := session.workspace.contexts
		pool.mu.Lock()
		pinned := pool.pinned
		pool.mu.Unlock()
		if pinned == 0 {
			t.Fatalf("session %d's recording pinned no context", i)
		}
		session.Park()
	}
}
