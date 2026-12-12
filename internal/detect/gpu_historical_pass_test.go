//go:build jabcode_bsi && jabcode_non_iso_encode && !js

package detect

import (
	"image"
	"testing"
	"time"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUHistoricalPassFailureReturnsItsContexts holds a failed historical
// pass to the pool. The pass owns the leases of the levels it covers, and a
// level it cannot hand over falls back to a search that leases a context of
// its own. Under a budget of one context that search can only run once the
// failed pass has given its lease back, with no drain in between.
func TestGPUHistoricalPassFailureReturnsItsContexts(t *testing.T) {
	img, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 12, Format: wire.EncodeBSI, SymbolNumber: 1,
		SymbolVersions: []image.Point{{X: 8, Y: 8}},
	}, []byte("a failed historical pass returns its contexts"))
	if err != nil {
		t.Fatalf("encode the historical symbol: %v", err)
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	session, err := NewGPUDecodeSessionWithDevice(device, core.BitmapFromImage(img), 1)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU historical pass session: %v", err)
	}
	t.Cleanup(func() {
		if err := session.Close(); err != nil {
			t.Errorf("close GPU historical pass session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU historical pass device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU historical pass kernels: %v", err)
	}
	pool := session.workspace.contexts
	level := session.workspace.ladder.levels[0]
	pool.mu.Lock()
	pool.budgetKnown = true
	pool.budget = gpuRouteContextDeviceBytes(gpuRoutePadded(level.width), gpuRoutePadded(level.height))
	pool.mu.Unlock()

	// Cancelling the pass before its first level is the failure. By then the
	// current pass has already handed the level's lease to it.
	if err := session.PrepareCurrentPyramidBatch(
		[]wire.Variant{wire.ISO23634}, []wire.Variant{wire.BSI}, IntensiveDetect,
		func() bool { return true },
	); err != nil {
		t.Fatalf("prepare the pyramid: %v", err)
	}
	if !session.HistoricalPassCovers(0) {
		t.Fatal("the historical pass does not cover the level")
	}
	if _, _, err := session.TakeHistoricalLevel(0); err == nil {
		t.Fatal("a cancelled historical pass handed its level over")
	}

	located := make(chan error, 1)
	go func() {
		_, _, release, err := session.DecodeLevelCurrentBatch(
			0, nil, []wire.Variant{wire.BSI}, FinderFamilyBSI.Mask(), IntensiveDetect, nil,
		)
		if err == nil {
			release()
		}
		located <- err
	}()
	select {
	case err := <-located:
		if err != nil {
			t.Fatalf("fallback search after the failed pass: %v", err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("the fallback search still waits for a context the failed pass holds")
	}
}
