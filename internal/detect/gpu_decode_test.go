//go:build !js

package detect

import (
	"bytes"
	"errors"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUFinderPreparationParity holds each retry's preparation stage to the
// host retry it replaces: the average around the located finders, the masks at
// fixed and print thresholds, the pitch autocorrelation and the descreen.
func TestGPUFinderPreparationParity(t *testing.T) {
	rendered, err := encode.Render(encode.Config{
		Colors:       8,
		ModuleSize:   12,
		SymbolNumber: 1,
	}, []byte("resident GPU decode finder parity"))
	if err != nil {
		t.Fatalf("encode finder parity symbol: %v", err)
	}
	base := core.BitmapFromImage(rendered.Image)
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	kernels := newGPUDecodeKernels(device)
	workspace, err := newGPUDecodeWorkspace(device, kernels, base.Width, base.Height, 1)
	if err != nil {
		_ = kernels.Close()
		_ = device.Close()
		t.Fatalf("new GPU decode workspace: %v", err)
	}
	workspace.ownsKernels = true
	t.Cleanup(func() {
		if err := workspace.Close(); err != nil {
			t.Errorf("close GPU decode workspace: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU decode device: %v", err)
		}
	})
	if err := kernels.compileFinderChains(); err != nil {
		t.Fatalf("compile GPU finder chain kernels: %v", err)
	}
	if err := kernels.compilePitchLag(); err != nil {
		t.Fatalf("compile GPU pitch-lag kernels: %v", err)
	}
	if err := workspace.ladder.UploadAndBuild(base); err != nil {
		t.Fatalf("upload GPU decode workspace: %v", err)
	}
	ctx, err := workspace.contexts.acquire(base.Width, base.Height, nil)
	if err != nil {
		t.Fatalf("acquire GPU route context: %v", err)
	}
	defer workspace.contexts.release(ctx)

	wantBitmap := cloneGPUResidentBitmap(base)
	BalanceRGB(wantBitmap)
	located := &PrimaryDetector{
		BM: wantBitmap, Ch: BinarizerRGB(wantBitmap, nil), Mode: IntensiveDetect,
	}
	if !located.LocateFinderFamilies(FinderFamilyCurrent.Mask()).Has(FinderFamilyCurrent) {
		t.Fatal("finder parity symbol was not detected")
	}
	detector, err := ctx.bufferPrimaryBatchDetector(
		workspace.ladder.levels[0].buffer, base.Width, base.Height,
		IntensiveDetect, nil, FinderFamilyCurrent.Mask(), nil, false, nil,
	)
	if err != nil {
		t.Fatalf("prepare GPU finder detector: %v", err)
	}
	if !detector.EnsureBalanced() || !detector.EnsureChannels() {
		t.Fatal("the GPU finder detector did not materialize its pixels")
	}
	if !bytes.Equal(detector.BM.Pix, wantBitmap.Pix) {
		t.Fatal("materialized GPU balanced image differs from CPU output")
	}
	assertGPUResidentMasksEqual(t, detector.Ch, BinarizerRGB(wantBitmap, nil))

	missing := append([]FinderPattern(nil), located.FPs...)
	missing[2].FoundCount = 0
	for _, fps := range [][]FinderPattern{located.FPs, missing} {
		gotAverage, err := ctx.preparer.averagePixelValue(fps)
		if err != nil {
			t.Fatalf("GPU finder average: %v", err)
		}
		wantAverage := averagePixelValue(wantBitmap, fps)
		// The device folds the per-lane partials in f32, where the host sums
		// them in f64. That is a last-ulp difference on an intensity in 0..255
		// and it cannot change a binarization except on an exact tie.
		const averageTolerance = 1.0 / 1024
		for channel := range gotAverage {
			if math.Abs(float64(gotAverage[channel]-wantAverage[channel])) > averageTolerance {
				t.Fatalf("GPU finder average = %v, want %v", gotAverage, wantAverage)
			}
		}
	}

	masks := func(name string, prepared *vulki.Buffer, thresholds []float32, printLevels bool, want [3]*core.Bitmap) {
		t.Helper()
		got, materialize, err := ctx.resident.BinarizePrepared(
			prepared, base.Width, base.Height, thresholds, printLevels,
		)
		if err != nil {
			t.Fatalf("binarize the %s retry: %v", name, err)
		}
		if err := materialize(); err != nil {
			t.Fatalf("materialize the %s retry masks: %v", name, err)
		}
		assertGPUResidentMasksEqual(t, got, want)
	}
	thresholds := averagePixelValue(wantBitmap, located.FPs)
	masks("finder-average", ctx.resident.balanced, thresholds[:], false, BinarizerRGB(wantBitmap, thresholds[:]))
	masks("print", ctx.resident.balanced, nil, true, BinarizerRGBPrint(wantBitmap))

	gotRows, gotColumns, err := ctx.preparer.pitchACF()
	if err != nil {
		t.Fatalf("GPU pitch autocorrelation: %v", err)
	}
	maxLag := max(2, min(base.Width, base.Height)/8)
	wantRows := acfAccumulate(sampleRows(wantBitmap), maxLag)
	wantColumns := acfAccumulate(sampleCols(wantBitmap), maxLag)
	// The device folds this in f32 and the host in float64. What the estimate
	// uses is which lag peaks, so the comparison bounds relative error and the
	// chosen lag is asserted exactly below.
	const acfTolerance = 1e-5
	close := func(got, want float64) bool {
		return math.Abs(got-want) <= acfTolerance*math.Max(math.Abs(want), 1)
	}
	for lag := 0; lag <= maxLag; lag++ {
		if !close(gotRows[lag], wantRows[lag]) {
			t.Fatalf("GPU row autocorrelation lag %d = %v, want %v", lag, gotRows[lag], wantRows[lag])
		}
		if !close(gotColumns[lag], wantColumns[lag]) {
			t.Fatalf("GPU column autocorrelation lag %d = %v, want %v", lag, gotColumns[lag], wantColumns[lag])
		}
	}
	gotPitchX, gotPitchY := dominantLagFromACF(gotRows, maxLag), dominantLagFromACF(gotColumns, maxLag)
	if wantPitchX, wantPitchY := EstimatePitch(wantBitmap); gotPitchX != wantPitchX || gotPitchY != wantPitchY {
		t.Fatalf("GPU pitch = (%d,%d), want (%d,%d)", gotPitchX, gotPitchY, wantPitchX, wantPitchY)
	}

	if err := ctx.preparer.descreen(2, 3); err != nil {
		t.Fatalf("GPU descreen: %v", err)
	}
	gotFiltered := &core.Bitmap{
		Width: base.Width, Height: base.Height, Channels: 4,
		Pix: make([]byte, base.Width*base.Height*4),
	}
	if err := ctx.preparer.descreenFiltered.Download(gotFiltered.Pix); err != nil {
		t.Fatalf("download the GPU descreened image: %v", err)
	}
	wantFiltered := descreen(wantBitmap, 2, 3, nil)
	differing, maxDelta := gpuCanvasDifference(gotFiltered, wantFiltered)
	t.Logf("GPU descreen has %d differing components, maximum delta %d", differing, maxDelta)
	if maxDelta > 1 {
		t.Fatalf("GPU descreen maximum component delta = %d, want at most 1", maxDelta)
	}
	masks("descreen", ctx.preparer.descreenFiltered, nil, false, BinarizerRGB(wantFiltered, nil))
}

// TestGPUBatchLeaseKeepsLazyPixels pins what a docked host walk relies on: the
// batch hands back shape-only pixels and masks, and the retained lease keeps
// both downloadable, unchanged, after another level's batch has run.
func TestGPUBatchLeaseKeepsLazyPixels(t *testing.T) {
	rendered, err := encode.Render(encode.Config{
		Colors:       8,
		ModuleSize:   12,
		SymbolNumber: 1,
	}, []byte("retained batch lease"))
	if err != nil {
		t.Fatalf("encode retained-lease symbol: %v", err)
	}
	base := core.BitmapFromImage(rendered.Image)
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	session, err := NewGPUDecodeSessionWithDevice(device, base, 2)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new retained-lease GPU decode session: %v", err)
	}
	t.Cleanup(func() {
		if err := session.Close(); err != nil {
			t.Errorf("close retained-lease GPU decode session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close retained-lease GPU decode device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile retained-lease GPU kernels: %v", err)
	}
	decodeLevel := func(level int) (*PrimaryDetector, PrimaryBatch, func()) {
		t.Helper()
		detector, batch, release, err := session.DecodeLevelCurrentBatch(
			level, []wire.Variant{wire.ISO23634}, nil, FinderFamilyCurrent.Mask(), IntensiveDetect, nil,
		)
		if err != nil {
			t.Fatalf("decode level %d: %v", level, err)
		}
		return detector, batch, release
	}
	detector, batch, release := decodeLevel(0)
	defer release()
	if len(batch.Attempts) == 0 {
		t.Fatal("the batch made no attempt at the symbol")
	}
	if detector.BM.HasPixels() {
		t.Fatal("the batch downloaded balanced pixels nothing asked for")
	}
	for channel, ch := range detector.Ch {
		if ch == nil || ch.Pix != nil {
			t.Fatalf("the batch expanded channel %d nothing asked for", channel)
		}
	}
	_, _, overwriting := decodeLevel(1)
	overwriting()

	if !detector.EnsureBalanced() || !detector.EnsureChannels() {
		t.Fatal("the retained lease no longer materializes its pixels")
	}
	want := cloneGPUResidentBitmap(base)
	BalanceRGB(want)
	if !bytes.Equal(detector.BM.Pix, want.Pix) {
		t.Fatal("the retained balanced image differs from the host's")
	}
	assertGPUResidentMasksEqual(t, detector.Ch, BinarizerRGB(want, nil))
}

// TestGPUDecodeSessionCloseWaitsForOperations pins the session operation
// gate: Close must wait for a method that has passed entry but not yet
// acquired a route context, and afterwards the session rejects new entries.
func TestGPUDecodeSessionCloseWaitsForOperations(t *testing.T) {
	session := &GPUDecodeSession{
		workspace: &gpuDecodeWorkspace{contexts: newGPURouteContextPool(nil, nil, nil)},
	}
	if _, err := session.enter(); err != nil {
		t.Fatalf("enter open session: %v", err)
	}
	closed := make(chan error, 1)
	go func() { closed <- session.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned (%v) with a registered operation in flight", err)
	case <-time.After(50 * time.Millisecond):
	}
	if _, err := session.enter(); err == nil {
		t.Fatal("a closing session accepted a new operation")
	}
	session.leave()
	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("close quiesced session: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not return after the last operation left")
	}
}

// TestGPUDecodeSessionRetireReturnsBeforeOperations pins the successful
// automatic-session handoff: the caller returns immediately, while workspace
// release still waits for every operation that entered before retirement.
func TestGPUDecodeSessionRetireReturnsBeforeOperations(t *testing.T) {
	released := make(chan struct{})
	session := &GPUDecodeSession{
		workspace:   &gpuDecodeWorkspace{contexts: newGPURouteContextPool(nil, nil, nil)},
		retireAsync: true,
		release: func() error {
			close(released)
			return nil
		},
	}
	if _, err := session.enter(); err != nil {
		t.Fatalf("enter open session: %v", err)
	}
	retired := make(chan error, 1)
	go func() { retired <- session.Retire() }()
	select {
	case err := <-retired:
		if err != nil {
			t.Fatalf("retire automatic session: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Retire waited for a registered operation")
	}
	select {
	case <-released:
		t.Fatal("Retire released the workspace with an operation in flight")
	default:
	}
	if _, err := session.enter(); err == nil {
		t.Fatal("a retiring session accepted a new operation")
	}
	session.leave()
	select {
	case <-released:
	case <-time.After(5 * time.Second):
		t.Fatal("retirement did not release after the last operation left")
	}
	if err := session.Close(); err != nil {
		t.Fatalf("join completed retirement: %v", err)
	}
}

// TestGPUDecodeSessionConcurrentCloseRace exercises Close concurrently with
// session methods on a real device so the race detector can see a straddling
// operation touch a released workspace. The operation gate makes every
// interleaving either a completed operation or a closed-session error.
func TestGPUDecodeSessionConcurrentCloseRace(t *testing.T) {
	rendered, err := encode.Render(encode.Config{
		Colors:       8,
		ModuleSize:   12,
		SymbolNumber: 1,
	}, []byte("session close race"))
	if err != nil {
		t.Fatalf("encode close-race symbol: %v", err)
	}
	base := core.BitmapFromImage(rendered.Image)
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	defer func() {
		if err := device.Close(); err != nil {
			t.Errorf("close close-race device: %v", err)
		}
	}()
	for round := range 4 {
		session, err := NewGPUDecodeSessionWithDevice(device, base, 2)
		if err != nil {
			t.Fatalf("new close-race session %d: %v", round, err)
		}
		// A batch refuses to run while its kernels warm, and a worker stopped by
		// that would race nothing.
		if err := session.WaitReplayKernels(); err != nil {
			t.Fatalf("compile close-race kernels %d: %v", round, err)
		}
		var workers sync.WaitGroup
		for worker := range 2 {
			workers.Add(1)
			go func() {
				defer workers.Done()
				for {
					switch worker % 2 {
					case 0:
						if _, err := session.DownloadLevel(0); err != nil {
							return
						}
					default:
						_, _, release, err := session.DecodeLevelCurrentBatch(
							0, []wire.Variant{wire.ISO23634}, nil,
							FinderFamilyCurrent.Mask(), IntensiveDetect, nil,
						)
						if err != nil {
							return
						}
						release()
					}
				}
			}()
		}
		if err := session.Close(); err != nil {
			t.Fatalf("close close-race session %d: %v", round, err)
		}
		workers.Wait()
	}
}

func TestGPUDecodeRuntimeUnavailableFallsBack(t *testing.T) {
	openCalls := 0
	wantErr := errors.New("Vulkan unavailable")
	runtime := newGPUDecodeRuntime(newGPUDeviceCache(func() (*vulki.Device, error) {
		openCalls++
		return nil, wantErr
	}))
	base := &core.Bitmap{Width: 1024, Height: 1024, Channels: 4}
	for range 2 {
		session, err := runtime.begin(base, 1)
		if err != nil {
			t.Fatalf("automatic GPU fallback: %v", err)
		}
		if session != nil {
			t.Fatal("unavailable automatic GPU returned a session")
		}
	}
	if openCalls != 1 {
		t.Fatalf("unavailable automatic GPU opened Vulkan %d times, want once", openCalls)
	}
}
