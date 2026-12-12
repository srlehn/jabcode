//go:build !js

package detect

import (
	"errors"
	"fmt"
	"image"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

var automaticGPUDecode = newGPUDecodeRuntime(automaticGPUDevices)

type gpuDecodeRuntime struct {
	devices *gpuDeviceCache

	lease     gpuWorkspaceLease
	workspace *gpuDecodeWorkspace
	// kernels live as long as the process-wide device: workspaces of any size
	// share the compiled pipelines instead of recompiling WGSL per resize.
	// They are set once under the lease and read without it, so a caller
	// waiting for their compilation never waits on a parked stream.
	kernels atomic.Pointer[gpuDecodeKernels]

	// warmMu guards warming, which is non-nil exactly while a warm-up is in
	// flight. begin waits on it so a decode joins the preparation it started
	// itself; without that the workspace lease below would serialize the read
	// behind preparation it already spent the image decode overlapping.
	warmMu  sync.Mutex
	warming chan struct{}
}

func newGPUDecodeRuntime(devices *gpuDeviceCache) *gpuDecodeRuntime {
	return &gpuDecodeRuntime{devices: devices}
}

// GPUDecodeSession leases the process-wide resident image workspace to one
// decode. Its methods may be called by concurrent pyramid and rotation
// routes; each route leases its own context from the workspace pool, so one
// route's CPU scan overlaps another route's device kernels.
type GPUDecodeSession struct {
	workspace *gpuDecodeWorkspace
	release   func() error
	// lease is the process-wide workspace lease an automatic session holds,
	// nil for a borrowed-device session.
	lease *gpuWorkspaceLease
	// Automatic sessions keep a process-wide reusable workspace leased. Their
	// successful caller can hand that lease to a reaper; borrowed sessions must
	// close synchronously because their caller owns the device lifetime.
	retireAsync bool

	closing atomic.Bool

	// ops gates every public session method between entry and return, so
	// Close quiesces the whole session rather than only leased route
	// contexts: a method can pass the closing check and be descheduled
	// before it acquires a context, and tearing down or reusing the
	// workspace under such an operation would race its ladder and pool
	// reads. enterMu makes the closed check and the op registration one
	// atomic step against Close.
	enterMu   sync.Mutex
	ops       sync.WaitGroup
	closeDone chan struct{}
	closeErr  error

	primaryMu        sync.Mutex
	primaryPrepared  map[int]gpuPreparedPrimaryLevel
	primaryHasWork   atomic.Bool
	primaryCorrected atomic.Bool
	// historical is the prepared pyramid's historical pass, nil unless its
	// current pass corrected nothing, and hypotheses the verdicts of its
	// corrected levels or of the levels the pass returned attempts for. Both
	// guarded by primaryMu.
	historical *gpuHistoricalPass
	hypotheses *gpuHypotheses
	// replays are a stream's recorded level batches, and recording the keys
	// being recorded now, each closed when its recording lands. Both guarded
	// by primaryMu.
	replays   map[gpuReplayKey]*gpuLevelReplay
	recording map[gpuReplayKey]chan struct{}
}

// gpuPreparedPrimaryLevel is one level of a prepared pyramid.
type gpuPreparedPrimaryLevel struct {
	detector *PrimaryDetector
	attempts []PrimaryBatchAttempt
	state    gpuPrimaryBatchState
	ctx      *gpuRouteContext
	mode     int
	variants []wire.Variant
}

// NewAutomaticGPUDecodeSession starts a resident decode workspace when the
// image crosses the measured GPU threshold and a measured discrete Vulkan
// adapter is available. A nil session means the caller should use the CPU path.
func NewAutomaticGPUDecodeSession(base *core.Bitmap, levelCount int) (*GPUDecodeSession, error) {
	return automaticGPUDecode.begin(base, levelCount)
}

// ReplaceBase refreshes the retained image pyramid without rebuilding its
// sized workspace. A stream reuses this seam for coherent frames with stable
// geometry; the upload and every halving pass overwrite all frame-owned
// pixels before another route can acquire the workspace.
func (session *GPUDecodeSession) ReplaceBase(base *core.Bitmap) error {
	session.unpark()
	workspace, err := session.enter()
	if err != nil {
		return err
	}
	defer session.leave()
	if base == nil || base.Width != workspace.width || base.Height != workspace.height {
		return fmt.Errorf("jabcode: GPU frame geometry changed from %dx%d", workspace.width, workspace.height)
	}
	session.releaseUnusedPrimaryLevels()
	workspace.contexts.beginDrain()
	workspace.contexts.drain()
	err = workspace.ladder.UploadAndBuild(base)
	workspace.contexts.reopen()
	return err
}

// warm builds everything a decode route needs that depends on the frame
// geometry alone and returns immediately. It is one at a time and idempotent
// against begin: both publish through the same cached workspace, so a warm-up
// that loses the race has nothing left to do.
func (runtime *gpuDecodeRuntime) warm(width, height, levelCount int) {
	if runtime == nil || runtime.devices == nil || levelCount <= 0 ||
		gpuRoutesDisabled.Load() || !automaticGPUWorkload(width, height) {
		return
	}
	runtime.warmMu.Lock()
	if runtime.warming != nil {
		runtime.warmMu.Unlock()
		return
	}
	done := make(chan struct{})
	runtime.warming = done
	runtime.warmMu.Unlock()
	go func() {
		phaseprobe.Markf("warm.start", "width=%d height=%d levels=%d", width, height, levelCount)
		defer func() {
			runtime.warmMu.Lock()
			runtime.warming = nil
			runtime.warmMu.Unlock()
			close(done)
			phaseprobe.Mark("warm.end")
		}()
		runtime.prepare(width, height, levelCount)
	}()
}

// awaitWarm blocks until any in-flight warm-up has published its workspace.
// Only the read that started the warm-up normally reaches this, and it has
// already spent the image decode overlapping with it.
func (runtime *gpuDecodeRuntime) awaitWarm() {
	if runtime == nil {
		return
	}
	runtime.warmMu.Lock()
	done := runtime.warming
	runtime.warmMu.Unlock()
	if done != nil {
		<-done
	}
}

// awaitPrepared is awaitWarm plus the background kernel compilation. A decode
// must never wait for the compiler, which is why no route calls this; a caller
// measuring a decode has to, or it measures the warm-up window instead of the
// route. The resident batch is only eligible once those kernels exist, so the
// two are the same wait from a measurement's point of view.
func (runtime *gpuDecodeRuntime) awaitPrepared() {
	runtime.awaitWarm()
	if runtime == nil {
		return
	}
	runtime.kernels.Load().awaitFinderChains()
}

// prepare is begin without the pixels: the device, the shared kernel set, the
// asynchronous finder chain compilation and the size-matched workspace. Every
// failure is silent because a warm-up owes nothing - begin does the same work
// itself and reports properly if it still fails.
func (runtime *gpuDecodeRuntime) prepare(width, height, levelCount int) {
	phaseprobe.Mark("prepare.start")
	defer phaseprobe.Mark("prepare.end")
	device, err := runtime.devices.deviceFor(width, height)
	phaseprobe.Markf("prepare.device.ready", "error=%t available=%t", err != nil, device != nil)
	if err != nil || device == nil {
		return
	}
	// A busy workspace means a decode or a parked stream is holding the lease,
	// so its workspace exists and there is nothing to prepare. Waiting for it
	// would hold up the read that started this warm-up for the whole of that
	// decode.
	if !runtime.lease.mu.TryLock() {
		return
	}
	defer runtime.lease.mu.Unlock()
	kernels := runtime.sharedKernels(device)
	phaseprobe.Mark("prepare.kernels.start")
	kernels.warmFinderChains()
	phaseprobe.Mark("prepare.kernels.end")
	if runtime.workspace != nil && runtime.workspace.matches(width, height, levelCount) {
		return
	}
	if retired := runtime.workspace; retired != nil {
		runtime.workspace = nil
		if err := retired.Close(); err != nil {
			return
		}
	}
	phaseprobe.Mark("prepare.workspace.start")
	workspace, err := newGPUDecodeWorkspace(device, kernels, width, height, levelCount)
	phaseprobe.Markf("prepare.workspace.end", "error=%t", err != nil)
	if err != nil {
		return
	}
	runtime.workspace = workspace
	phaseprobe.Mark("prepare.contexts.start")
	warmRouteContexts(workspace)
	phaseprobe.Mark("prepare.contexts.end")
	phaseprobe.Mark("prepare.staging.start")
	err = workspace.ladder.ReserveUpload()
	phaseprobe.Markf("prepare.staging.end", "error=%t", err != nil)
}

// warmRouteContexts allocates one route context per ladder level so the first
// decode does not. Every pyramid level is read concurrently and each needs its
// own context, so on a first read the allocations land together and their cost
// falls on whichever level the read is waiting for. The sizes come from the
// ladder, which the warm-up has already built, so this needs no pixels either.
//
// Every lease is held until they all exist. Releasing each one before asking
// for the next warms exactly one context and no more: the pool satisfies a
// request from any free context large enough, so the full-size one it starts
// with answers every smaller level in turn and none of the others is ever
// created.
//
// Holding leases is also why this must never park. Each level fits the budget
// alone or the pool rejects it outright, but all of them together need not, and
// then the pool waits for a lease to come back - leases this function is itself
// holding and does not return until it finishes. That wait would never end, and
// the read that started the warm-up joins it. So warming takes the
// non-blocking path and settles for the contexts it got.
func warmRouteContexts(workspace *gpuDecodeWorkspace) {
	held := make([]*gpuRouteContext, 0, len(workspace.ladder.levels))
	defer func() {
		for _, ctx := range held {
			workspace.contexts.release(ctx)
		}
	}()
	for _, level := range workspace.ladder.levels {
		ctx, err := workspace.contexts.acquireWaiting(level.width, level.height, nil, false)
		if err != nil {
			return
		}
		held = append(held, ctx)
	}
}

func (runtime *gpuDecodeRuntime) begin(
	base *core.Bitmap,
	levelCount int,
) (*GPUDecodeSession, error) {
	phaseprobe.Mark("session.begin.start")
	defer phaseprobe.Mark("session.begin.return")
	if runtime == nil || runtime.devices == nil || base == nil ||
		gpuRoutesDisabled.Load() || !automaticGPUWorkload(base.Width, base.Height) {
		return nil, nil
	}
	phaseprobe.Mark("session.await_warm.start")
	runtime.awaitWarm()
	phaseprobe.Mark("session.await_warm.end")
	device, err := runtime.devices.deviceFor(base.Width, base.Height)
	phaseprobe.Markf("session.device.ready", "error=%t available=%t", err != nil, device != nil)
	if err != nil || device == nil {
		return nil, nil
	}
	// The cached workspace has one owner. A prior successful decode may have
	// returned while its cancelled routes are still retiring; wait for that
	// lease instead of silently switching this decode to the CPU.
	phaseprobe.Mark("session.workspace.wait.start")
	runtime.lease.acquire()
	phaseprobe.Mark("session.workspace.wait.end")
	phaseprobe.Mark("session.workspace.acquired")
	keepLease := false
	defer func() {
		if !keepLease {
			runtime.lease.mu.Unlock()
		}
	}()
	kernels := runtime.sharedKernels(device)
	kernels.warmFinderChains()
	if runtime.workspace == nil || !runtime.workspace.matches(base.Width, base.Height, levelCount) {
		// Retire the cached pointer before closing: a workspace whose Close
		// failed has already released device state and must never be matched
		// and leased again.
		if retired := runtime.workspace; retired != nil {
			runtime.workspace = nil
			if err := retired.Close(); err != nil {
				return nil, err
			}
		}
		runtime.workspace, err = newGPUDecodeWorkspace(device, kernels, base.Width, base.Height, levelCount)
		if err != nil {
			runtime.workspace = nil
			return nil, err
		}
	}
	phaseprobe.Mark("session.upload.start")
	if err := runtime.workspace.ladder.UploadAndBuild(base); err != nil {
		phaseprobe.Markf("session.upload.end", "error=true")
		return nil, err
	}
	phaseprobe.Markf("session.upload.end", "error=false")
	runtime.workspace.contexts.reopen()
	keepLease = true
	return runtime.lease.newSession(runtime.workspace), nil
}

// sharedKernels returns the process-wide kernel set, creating it on first use.
// The caller holds the lease, which makes it the only writer.
func (runtime *gpuDecodeRuntime) sharedKernels(device *vulki.Device) *gpuDecodeKernels {
	kernels := runtime.kernels.Load()
	if kernels == nil {
		kernels = newGPUDecodeKernels(device)
		runtime.kernels.Store(kernels)
	}
	return kernels
}

// NewGPUDecodeSessionWithDevice starts a resident session on a borrowed
// device. Closing the session releases its buffers and pipelines but leaves
// the device open. It is the explicit parity and embedding seam; normal reads
// use NewAutomaticGPUDecodeSession.
func NewGPUDecodeSessionWithDevice(
	device *vulki.Device,
	base *core.Bitmap,
	levelCount int,
) (*GPUDecodeSession, error) {
	return newGPUDecodeSessionWithDevice(device, base, levelCount, false)
}

// NewGPUDecodeSessionWithDeviceScanOnly creates a borrowed-device session whose
// route contexts never replay on the device, so the bit-identical CPU per-hit
// chain and pitch fold classify every hit. It exists to exercise those twins
// deterministically, and as the degraded mode every session already falls back
// to before the chain kernels finish compiling; it is slower than the default
// on everything but a small symbol with large modules.
func NewGPUDecodeSessionWithDeviceScanOnly(
	device *vulki.Device,
	base *core.Bitmap,
	levelCount int,
) (*GPUDecodeSession, error) {
	return newGPUDecodeSessionWithDevice(device, base, levelCount, true)
}

func newGPUDecodeSessionWithDevice(
	device *vulki.Device,
	base *core.Bitmap,
	levelCount int,
	scanOnly bool,
) (*GPUDecodeSession, error) {
	if base == nil {
		return nil, fmt.Errorf("jabcode: GPU decode base image is nil")
	}
	kernels := newGPUDecodeKernels(device)
	kernels.warmFinderChains()
	workspace, err := newGPUDecodeWorkspace(device, kernels, base.Width, base.Height, levelCount)
	if err != nil {
		_ = kernels.Close()
		return nil, err
	}
	workspace.ownsKernels = true
	workspace.contexts.scanOnly = scanOnly
	if err := workspace.ladder.UploadAndBuild(base); err != nil {
		_ = workspace.Close()
		return nil, err
	}
	return &GPUDecodeSession{workspace: workspace, release: workspace.Close}, nil
}

type gpuDecodeWorkspace struct {
	width, height int
	levelCount    int
	kernels       *gpuDecodeKernels
	ownsKernels   bool
	ladder        *gpuCanvasLadder
	contexts      *gpuRouteContextPool
	// primaryResults joins one winning attempt and the finder state from each
	// level before the sole host-facing result download.
	primaryResults *vulki.Buffer
	// historicalResults joins every level's packed historical section, nil in a
	// build without a historical family. Only a current pyramid that corrected
	// nothing fills and downloads it.
	historicalResults *vulki.Buffer
	// primarySuccess stays on the device. Once correction succeeds, later
	// pyramid levels suppress their finder retry scans.
	primarySuccess *vulki.Buffer
}

func newGPUDecodeWorkspace(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	width, height, levelCount int,
) (*gpuDecodeWorkspace, error) {
	ladder, err := newGPUCanvasLadderWithDevice(device, kernels, width, height, levelCount)
	if err != nil {
		return nil, err
	}
	primaryResults, err := device.NewBuffer(uint64(levelCount * gpuPrimaryCompactBytes))
	if err != nil {
		_ = ladder.Close()
		return nil, fmt.Errorf("jabcode: allocate GPU pyramid primary results: %w", err)
	}
	var historicalResults *vulki.Buffer
	var historicalBytes uint64
	if bsiFamilyFinderEnabled {
		historicalBytes = uint64(levelCount * gpuHistoricalCompactBytes)
		historicalResults, err = device.NewBuffer(historicalBytes)
		if err != nil {
			_ = primaryResults.Close()
			_ = ladder.Close()
			return nil, fmt.Errorf("jabcode: allocate GPU pyramid historical results: %w", err)
		}
	}
	primarySuccess, err := device.NewBuffer(4)
	if err != nil {
		if historicalResults != nil {
			_ = historicalResults.Close()
		}
		_ = primaryResults.Close()
		_ = ladder.Close()
		return nil, fmt.Errorf("jabcode: allocate GPU pyramid primary success: %w", err)
	}
	return &gpuDecodeWorkspace{
		width: width, height: height, levelCount: levelCount,
		kernels: kernels,
		ladder:  ladder,
		contexts: newGPURouteContextPool(
			device, kernels, ladder,
			uint64(levelCount*gpuPrimaryCompactBytes), historicalBytes,
		),
		primaryResults:    primaryResults,
		historicalResults: historicalResults,
		primarySuccess:    primarySuccess,
	}, nil
}

func (workspace *gpuDecodeWorkspace) matches(width, height, levelCount int) bool {
	return workspace != nil && workspace.width == width && workspace.height == height &&
		workspace.levelCount == levelCount
}

func (workspace *gpuDecodeWorkspace) Close() error {
	if workspace == nil {
		return nil
	}
	contextErr := workspace.contexts.Close()
	var primaryErr error
	if workspace.primaryResults != nil {
		primaryErr = workspace.primaryResults.Close()
	}
	var historicalErr error
	if workspace.historicalResults != nil {
		historicalErr = workspace.historicalResults.Close()
	}
	var successErr error
	if workspace.primarySuccess != nil {
		successErr = workspace.primarySuccess.Close()
	}
	err := errors.Join(
		contextErr,
		primaryErr,
		historicalErr,
		successErr,
		workspace.ladder.Close(),
	)
	if workspace.ownsKernels {
		err = errors.Join(err, workspace.kernels.Close())
	}
	return err
}

// gpuRouteContext owns everything one concurrent route mutates on the device:
// one resident binarizer instance and one finder-pass preparer. Routes share
// only the device, the retained pyramid levels (read-only after the build) and
// the compiled kernels. The pool hands a context to one route at a time.
type gpuRouteContext struct {
	capWidth  int
	capHeight int
	// deviceBytes is the pool's budgeted device-memory cost of this context,
	// fixed at creation (see gpuRouteContextDeviceBytes).
	deviceBytes uint64
	// hostBytes is the pool's budgeted host-scratch cost of this context,
	// fixed at creation (see gpuRouteContextHostBytes).
	hostBytes uint64
	resident  *gpuResidentBinarizer
	preparer  *gpuFinderPassPreparer

	// epoch counts pool releases. Detector closures that materialize resident
	// pixels capture the epoch at lease time and refuse to touch buffers a
	// later route may have overwritten.
	epoch atomic.Uint64

	// retainedExtraBytes accumulates lazy directional allocations and retained
	// overflow growth since the last release. The route thread adds to it
	// lock-free while holding the resident binarizer lock, which must never wait
	// on the pool lock; release folds it into deviceBytes and the pool's planned
	// total so cached buffers stay budgeted.
	retainedExtraBytes atomic.Uint64
}

// gpuRouteContextFixedBytes sums the fixed-size device buffers every route
// context holds: the RGB histogram and bounds reductions, the binarizer,
// scan, chain, canvas, finder-average and descreen parameter buffers, the
// pitch schedule controls, the finder-average partials, the pitch line sums, the
// module grid and its sampler parameters, the edge-walk counts and
// their parameters, the row chain's per-channel fold and its compacted
// candidate regions, the alignment cell table, rectangle table, dispatches
// and search parameters, the preserved masks of a located pass, the alignment
// search's per-tile scratch,
// the LDPC corrector's parity rows, codeword and output, the payload chain's
// data map, deinterleaving permutation and parameters, the level-success word
// and its binarizer dispatch block.
const gpuRouteContextFixedBytes = gpuRGBHistogramBytes + gpuRGBBoundsBytes +
	4 + gpuPrimaryBinarizerIndirectBytes +
	gpuBinarizerParamsSize + gpuFinderScanParamsSize +
	gpuFinderChainParamsSize + gpuCanvasParamsSize +
	gpuFinderRetryControlWords*4 + gpuFinderAveragePartialSize + gpuFinderAverageResultSize +
	gpuDescreenParamsSize + gpuPitchLagLineBytes +
	(gpuPitchScheduleControlWords+gpuPitchScheduleWords)*4 +
	(1+gpuSampleRetainSlots)*gpuSampleResultWords*4 + gpuSampleParamWords*4 +
	gpuModuleCountResultWords*4 + gpuModuleCountParamWords*4 +
	gpuChannelOffsetParamWords*4 + gpuChannelOffsetSlots*4 +
	gpuAlignMaxCells*gpuAlignCellWords*4 + gpuAlignParamWords*4 +
	gpuAlignMaxCells*gpuAlignTiles*gpuAlignCellWords*4 +
	gpuAlignRetryRetainedBytes +
	gpuLDPCRetainedBytes + gpuPayloadRetainedBytes + gpuMetadataRetainedBytes +
	gpuPrimaryResultRetainedBytes + 4 +
	gpuFinderFoldRetainedBytes + gpuRowSummaryBytes + gpuRowCompactBytes +
	moduleSeedsBuckets*moduleSeedsChannels*4

// gpuRouteContextBufferCount counts the distinct device buffers a route
// context can allocate; each may cost up to one alignment rounding of driver
// memory beyond its requested size.
//
// It had drifted below the real count while the finder decision controls were
// still allocated lazily, so the count a context reached depended on whether
// anything had asked for a decision yet. Allocating them with the workspace made
// the figure deterministic, which is what let it be pinned.
//
// The pivot catalog is not in this figure: it belongs to the device-wide kernel
// set and every context binds the same one, so it is borrowed rather than owned.
const gpuRouteContextBufferCount = 81 + gpuSampleRetainSlots + gpuSecondaryBufferCount

// gpuRouteContextAllocationAllowance covers per-buffer allocation-alignment
// rounding in the driver, at the conventional 256-byte storage alignment.
const gpuRouteContextAllocationAllowance = gpuRouteContextBufferCount * 256

// gpuRouteContextDeviceBytes bounds the device memory one route context of
// the given capacity can hold before opportunistic directional allocation and
// overflow growth. It sums every mandatory buffer and the retry chains whose
// admission must be guaranteed: the balanced image
// (4 B/px), the raw and final masks (4+4), the
// packed masks (~0.5), the lazy descreen pair (16+4), the block thresholds,
// the pitch sample and centered-sample buffers, the per-axis autocorrelation
// output, the initial scan records and chain outcomes, and the fixed
// parameter, reduction, scan and chain buffers, plus a per-buffer alignment
// allowance.
// The lazy descreen and pitch-lag chains are budgeted even though they only
// materialize on their retry tiers, so an admitted context never fails those
// retries. Directional records and outcomes and overflow growth of the row
// buffers stay outside this estimate: they are opportunistic and degrade to
// the CPU walk when the device cannot afford them. Every retained allocation
// is charged to the pool when the context returns to the free list (see
// release), so cached buffers cannot silently exceed the pool budget. Update
// this when a
// per-context device buffer is added or resized;
// TestGPURouteContextDeviceBytesCoversAllocations fails when a real context
// allocates beyond it.
func gpuRouteContextDeviceBytes(capWidth, capHeight int) uint64 {
	area := uint64(capWidth) * uint64(capHeight)
	blocks := uint64((capWidth+binMinBlock-1)/binMinBlock) *
		uint64((capHeight+binMinBlock-1)/binMinBlock)
	pitchSamples := uint64(gpuPitchSampleCount(capWidth, capHeight))
	pitchLags := uint64(max(2, min(capWidth, capHeight)/8) + 1)
	scan := gpuFinderScanInitialCapacity(capWidth, capHeight)
	// Two packed-mask buffers per context: the pass's own, and the preserved
	// copy a located pass keeps for a reader that may never come.
	return 32*area + 2*((area+7)/8*4) +
		uint64(gpuFinderScanBufferSize(scan)+gpuFinderChainBufferSize(scan)) +
		blocks*gpuThresholdCellSize +
		pitchSamples*12 +
		pitchLags*16 +
		gpuRouteContextFixedBytes + gpuRouteContextAllocationAllowance
}

func newGPURouteContext(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	ladder *gpuCanvasLadder,
	capWidth, capHeight int,
	scanOnly bool,
) (*gpuRouteContext, error) {
	resident, err := newGPUResidentBinarizerWithKernels(device, kernels, capWidth, capHeight)
	if err != nil {
		return nil, err
	}
	resident.binarizer.scanOnly = scanOnly
	preparer, err := newGPUFinderPassPreparer(device, kernels, resident)
	if err != nil {
		_ = resident.Close()
		return nil, err
	}
	ctx := &gpuRouteContext{
		capWidth: capWidth, capHeight: capHeight,
		resident: resident, preparer: preparer,
	}
	resident.binarizer.onRetainedAllocation = func(delta uint64) {
		ctx.retainedExtraBytes.Add(delta)
	}
	return ctx, nil
}

func (ctx *gpuRouteContext) Close() error {
	if ctx == nil {
		return nil
	}
	var descreenFiltered *vulki.Buffer
	if ctx.preparer != nil {
		descreenFiltered = ctx.preparer.descreenFiltered
	}
	return errors.Join(
		ctx.resident.releasePreparedBindings(descreenFiltered),
		ctx.preparer.Close(),
		ctx.resident.Close(),
	)
}

// gpuRouteContextPad quantizes context capacities so a context is reusable
// across the similar canvas sizes neighbouring routes request, instead of one
// exact-size context per distinct level.
const gpuRouteContextPad = 256

// gpuRouteHostScratchFrames bounds the pool's host-side scratch as a multiple
// of the base frame's own packed-mask size, so the bound scales with the work
// rather than with the machine.
//
// The resource being bounded is host RAM: each context holds a packed-mask
// staging buffer its resident binarizer downloads into, and nothing else of
// consequence on the host. Device memory is bounded separately, by bytes, in
// gpuRouteContextPoolBudget.
//
// This replaced a bound on the *number* of live contexts, which was the wrong
// unit and the reason the ladder's largest routes were being pushed onto the
// CPU. Per-context host cost tracks canvas area, and the canvases in one read
// span the coarse pyramid levels and the full-resolution ones - a range of two
// orders of magnitude. A count therefore bounded
// nothing in particular, and it bound the wrong end: the small canvases ask
// first and ask often, so they filled the slots and starved the large ones.
// Counting bytes cannot invert like that, because a context's claim on the
// budget is its actual cost.
//
// The multiple is chosen rather than calibrated, but it is a ratio against the
// frame, so it means the same thing on every adapter and at every capture
// size. It is deliberately generous: the device budget and the out-of-memory
// latch are the intended backstops, and this exists so a pathological ladder
// cannot pin unbounded host memory.
const gpuRouteHostScratchFrames = 64

// gpuRouteContextHostBytes is the host scratch one context of this capacity
// holds: the packed-mask staging buffer, four bytes per eight canvas pixels.
func gpuRouteContextHostBytes(capWidth, capHeight int) uint64 {
	return (uint64(capWidth)*uint64(capHeight) + 7) / 8 * 4
}

// errGPURouteAborted reports an acquisition abandoned because the route's
// quit hook fired while it waited for a context.
var errGPURouteAborted = errors.New("jabcode: GPU route aborted before acquiring a context")

// gpuRouteContextPool hands out route contexts sized for the requesting
// route's canvas. Contexts are created on demand and kept for reuse.
//
// Admission is deterministic when the device reports its memory: a request is
// admitted iff its worst-case context fits the pool budget alone, a pure
// function of the frame and the device. An admitted request under a full byte
// budget retires idle contexts (smallest first) or waits for a lease to
// return. At the live-context cap it behaves the same way: a request no live
// context can cover retires the smallest idle context and builds the size it
// needs, because the cap bounds host scratch rather than device memory, so an
// unleased slot is recoverable at no cost.
//
// Only when every slot is leased does the request fail to its CPU route
// instead of waiting, and only that case is what the measurement behind this
// rule covers: parking routes on a lease measurably doubled adverse-capture
// wall time on the dev machine. Retiring an idle context parks nothing, and
// conflating the two is what previously sent a read's largest routes to the
// CPU while the adapter idled - the coarse levels and region crops fill the
// slots with small contexts, and every full-resolution rotation then finds
// none it can use. Unadmitted requests fail immediately to their CPU route.
//
// Backend placement in the all-leased corner can still depend on arrival
// order; the CPU route returns identical results, so no decode outcome does.
//
// Only genuine device-memory exhaustion (vulki.ErrOutOfDeviceMemory, external
// pressure from other users of the adapter) becomes backpressure instead of a
// failed route: creation runs single-flight outside the pool lock so releases
// always make progress, an out-of-memory creation retires the idle contexts
// and then latches the pool as exhausted so waiters stop re-probing the
// driver, and only a request no live context could ever satisfy surfaces the
// error and takes its CPU fallback. Any other creation failure - a lost
// device, a programming error - fails its route straight to the CPU fallback
// without destroying healthy cached contexts or masquerading as memory
// pressure.
type gpuRouteContextPool struct {
	device  *vulki.Device
	kernels *gpuDecodeKernels
	ladder  *gpuCanvasLadder
	// create is the context constructor; tests inject failures through it.
	create func(capWidth, capHeight int) (*gpuRouteContext, error)

	// scanOnly keeps this pool's contexts out of the device replay tiers,
	// the per-hit chains and the resident pitch fold, so the CPU twins run
	// instead (see gpuBinarizer.scanOnly for why that is the exception and
	// not the rule). Set before the first acquisition, never mutated
	// afterwards.
	scanOnly bool

	// budget is the device memory the pool may spend on route contexts when
	// budgetKnown; admission against it is what keeps the CPU-or-GPU backend
	// choice deterministic (see acquire). Without the device's memory size
	// the pool admits everything and relies on the out-of-memory latch.
	budget      uint64
	budgetKnown bool

	// hostBudget bounds the packed-mask scratch live contexts may hold, in
	// bytes (see gpuRouteHostScratchFrames). Zero disables the bound and is
	// only reachable without a canvas ladder to size it against.
	hostBudget uint64

	mu          sync.Mutex
	cond        *sync.Cond
	free        []*gpuRouteContext
	live        []*gpuRouteContext
	planned     uint64 // deviceBytes of live contexts plus in-flight creations
	hostPlanned uint64 // hostBytes of live contexts plus in-flight creations
	outstanding int
	pinned      int // leases the drain does not wait for; see pin
	creating    bool
	exhausted   bool
	draining    bool
	closed      bool
}

func newGPURouteContextPool(
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	ladder *gpuCanvasLadder,
	retainedBytes ...uint64,
) *gpuRouteContextPool {
	pool := &gpuRouteContextPool{device: device, kernels: kernels, ladder: ladder}
	pool.budget, pool.budgetKnown = gpuRouteContextPoolBudget(device, ladder)
	if pool.budgetKnown {
		for _, bytes := range retainedBytes {
			if bytes >= pool.budget {
				pool.budget = 0
				break
			}
			pool.budget -= bytes
		}
	}
	pool.hostBudget = gpuRouteHostScratchBudget(ladder)
	pool.cond = sync.NewCond(&pool.mu)
	return pool
}

// gpuRouteHostScratchBudget sizes the pool's host-scratch bound against the
// ladder's largest level, so a small capture cannot pin the host memory a
// large one is entitled to. Without a ladder to measure there is nothing to
// scale against and the bound is left off.
func gpuRouteHostScratchBudget(ladder *gpuCanvasLadder) uint64 {
	if ladder == nil {
		return 0
	}
	var largest uint64
	for _, level := range ladder.levels {
		if bytes := gpuRouteContextHostBytes(level.width, level.height); bytes > largest {
			largest = bytes
		}
	}
	return largest * gpuRouteHostScratchFrames
}

// gpuRouteContextPoolBudget derives the pool's context budget: the device's
// reported local memory minus the ladder's retained levels. A device that does
// not report its memory returns known=false and the pool falls back to
// probe-and-latch admission.
//
// The budget is an admission bound, not a reservation, and it deliberately
// claims the whole adapter rather than a share of it. Holding back half was a
// guess at what the driver and the display need, and it cost real headroom:
// contexts the pool could have kept were retired to stay under it. Genuine
// contention is what the out-of-memory path is for - a failed creation retires
// every idle context and latches the pool as backpressure - so the driver
// gets to arbitrate instead of a fixed fraction chosen up front.
func gpuRouteContextPoolBudget(device *vulki.Device, ladder *gpuCanvasLadder) (uint64, bool) {
	if device == nil || ladder == nil {
		return 0, false
	}
	total := device.Info().DeviceLocalMemoryBytes
	if total == 0 {
		return 0, false
	}
	usable := total
	var ladderBytes uint64
	for _, level := range ladder.levels {
		area, err := gpuCanvasArea(level.width, level.height)
		if err != nil {
			return 0, false
		}
		ladderBytes += area * 4
	}
	if ladderBytes >= usable {
		return 0, true
	}
	return usable - ladderBytes, true
}

func gpuRoutePadded(dim int) int {
	return (dim + gpuRouteContextPad - 1) / gpuRouteContextPad * gpuRouteContextPad
}

// newContext builds one route context through the injected constructor when a
// test set one, and through the real device otherwise.
func (pool *gpuRouteContextPool) newContext(capWidth, capHeight int) (*gpuRouteContext, error) {
	if pool.create != nil {
		return pool.create(capWidth, capHeight)
	}
	return newGPURouteContext(pool.device, pool.kernels, pool.ladder, capWidth, capHeight, pool.scanOnly)
}

func (pool *gpuRouteContextPool) acquire(
	width, height int,
	quit func() bool,
) (*gpuRouteContext, error) {
	return pool.acquireWaiting(width, height, quit, true)
}

// errGPURoutePoolBusy reports that a request could only be served by waiting
// for a lease to come back.
var errGPURoutePoolBusy = errors.New("jabcode: every GPU route context is leased")

// errGPURoutePoolDraining reports a request made while the pool drains, for
// a ReplaceBase or a closing session; awaitReopen tells the two apart.
var errGPURoutePoolDraining = errors.New("jabcode: GPU route context pool is draining")

// acquireWaiting is acquire with the parking behaviour made explicit. A route
// waits, because a context will come back and its alternative is the CPU path
// for a whole level. A caller that already holds leases must not: the only
// leases that could satisfy it may be its own, and then the wait is forever.
func (pool *gpuRouteContextPool) acquireWaiting(
	width, height int,
	quit func() bool,
	wait bool,
) (*gpuRouteContext, error) {
	if pool == nil {
		return nil, fmt.Errorf("jabcode: GPU route context pool is closed")
	}
	capWidth := gpuRoutePadded(width)
	capHeight := gpuRoutePadded(height)
	need := gpuRouteContextDeviceBytes(capWidth, capHeight)
	pool.mu.Lock()
	defer pool.mu.Unlock()
	for {
		if pool.closed {
			return nil, fmt.Errorf("jabcode: GPU route context pool is closed")
		}
		if pool.draining {
			return nil, errGPURoutePoolDraining
		}
		if quit != nil && quit() {
			return nil, errGPURouteAborted
		}
		if pool.budgetKnown && need > pool.budget {
			// Deterministic admission: a request whose worst-case context
			// cannot fit the device budget at all always takes its CPU
			// route, independent of allocation timing.
			return nil, fmt.Errorf(
				"jabcode: a %dx%d GPU route context exceeds the device budget", width, height,
			)
		}
		if ctx := pool.takeFreeLocked(capWidth, capHeight); ctx != nil {
			pool.outstanding++
			return ctx, nil
		}
		hostNeed := gpuRouteContextHostBytes(capWidth, capHeight)
		creatable := pool.hostFitsLocked(hostNeed) && !pool.exhausted
		if creatable && !pool.creating {
			if pool.budgetKnown && pool.planned+need > pool.budget {
				// Admitted but the pool is full: retire just enough idle
				// contexts, smallest first, or wait for a lease to return.
				// Since need fits the budget alone, releases and
				// retirements always make this request creatable
				// eventually - the wait cannot deadlock.
				if retired := pool.takeIdlesForBytesLocked(need); len(retired) > 0 {
					pool.mu.Unlock()
					for _, ctx := range retired {
						_ = ctx.Close()
					}
					pool.mu.Lock()
					continue
				}
				if !wait {
					return nil, errGPURoutePoolBusy
				}
				pool.cond.Wait()
				continue
			}
			ctx, err := pool.createUnlocked(capWidth, capHeight, need, hostNeed)
			if err == nil {
				pool.outstanding++
				return ctx, nil
			}
			if !errors.Is(err, vulki.ErrOutOfDeviceMemory) {
				// Not memory pressure: waiting or re-probing could not help,
				// so the route fails straight to its CPU fallback.
				return nil, err
			}
			continue
		}
		if !creatable && !pool.fitsAnyLiveLocked(capWidth, capHeight) {
			// Nothing live can cover this request and the host-scratch budget
			// or the exhaustion latch forbids creating more. Scratch held by
			// an idle context that cannot serve this canvas is recoverable:
			// retire idle contexts, smallest first, and create a correctly
			// sized one. This is the same trade the device-budget branch above
			// makes, and it costs no wait - the contexts retired here are
			// unleased by definition.
			//
			// Without it the route ladder loses exactly its most expensive
			// routes to the CPU. The coarse levels and the region crops claim
			// the budget first with small canvases, and then every
			// full-resolution rotation finds nothing it can use and silently
			// takes the CPU path while the adapter idles. That failure is
			// invisible to every behaviour gate, because the CPU route returns
			// the same bytes: only the CPU-time column shows it.
			if !pool.exhausted {
				if retired := pool.takeIdlesForHostLocked(hostNeed); len(retired) > 0 {
					pool.mu.Unlock()
					for _, ctx := range retired {
						_ = ctx.Close()
					}
					pool.mu.Lock()
					continue
				}
			}
			// Every context is leased, so no retirement can free scratch.
			// Waiting for a lease here stalls the route ladder: the dev-machine
			// adverse-capture A/B measured about a 2x wall regression from
			// parking these routes instead of letting them run their CPU
			// fallback immediately. Backend placement in this corner can
			// depend on arrival order, but the CPU route returns identical
			// results.
			return nil, fmt.Errorf(
				"jabcode: no GPU route context can hold a %dx%d canvas", width, height,
			)
		}
		if !wait {
			return nil, errGPURoutePoolBusy
		}
		pool.cond.Wait()
	}
}

// takeSmallestFreeLocked removes and returns the smallest-capacity idle
// context, or nil when every context is leased. Retirement is deterministic,
// smallest first, so larger cached contexts survive the longest.
func (pool *gpuRouteContextPool) takeSmallestFreeLocked() *gpuRouteContext {
	if len(pool.free) == 0 {
		return nil
	}
	smallest := 0
	for index, ctx := range pool.free {
		if uint64(ctx.capWidth)*uint64(ctx.capHeight) <
			uint64(pool.free[smallest].capWidth)*uint64(pool.free[smallest].capHeight) {
			smallest = index
		}
	}
	ctx := pool.free[smallest]
	pool.free = append(pool.free[:smallest], pool.free[smallest+1:]...)
	return ctx
}

// takeIdlesForBytesLocked removes idle contexts, smallest capacity first,
// until the freed budget can hold need more bytes, and returns them for the
// caller to close outside the pool lock. An empty result means the free list
// had nothing left to give; whatever was removed still frees real memory
// either way.
func (pool *gpuRouteContextPool) takeIdlesForBytesLocked(need uint64) []*gpuRouteContext {
	var retired []*gpuRouteContext
	for pool.planned+need > pool.budget && len(pool.free) > 0 {
		ctx := pool.takeSmallestFreeLocked()
		pool.dropLiveLocked([]*gpuRouteContext{ctx})
		retired = append(retired, ctx)
	}
	return retired
}

// hostFitsLocked reports whether hostNeed more bytes of packed-mask scratch
// fit the pool's host budget. A zero budget means no ladder was available to
// scale one against, and the bound is off.
func (pool *gpuRouteContextPool) hostFitsLocked(hostNeed uint64) bool {
	return pool.hostBudget == 0 || pool.hostPlanned+hostNeed <= pool.hostBudget
}

// takeIdlesForHostLocked removes idle contexts, smallest capacity first, until
// the host budget can hold hostNeed more bytes, and returns them for the caller
// to close outside the pool lock. An empty result means every context is
// leased, so no retirement could free scratch.
func (pool *gpuRouteContextPool) takeIdlesForHostLocked(hostNeed uint64) []*gpuRouteContext {
	var retired []*gpuRouteContext
	for !pool.hostFitsLocked(hostNeed) && len(pool.free) > 0 {
		ctx := pool.takeSmallestFreeLocked()
		pool.dropLiveLocked([]*gpuRouteContext{ctx})
		retired = append(retired, ctx)
	}
	return retired
}

// fitsAnyLiveLocked reports whether some existing context, free or leased,
// could serve the requested capacity once released.
func (pool *gpuRouteContextPool) fitsAnyLiveLocked(capWidth, capHeight int) bool {
	for _, ctx := range pool.live {
		if ctx.capWidth >= capWidth && ctx.capHeight >= capHeight {
			return true
		}
	}
	return false
}

// takeFreeLocked pops the smallest idle context whose capacity covers the
// request, keeping larger contexts free for the routes that need them.
func (pool *gpuRouteContextPool) takeFreeLocked(capWidth, capHeight int) *gpuRouteContext {
	best := -1
	var bestArea uint64
	for index, ctx := range pool.free {
		if ctx.capWidth < capWidth || ctx.capHeight < capHeight {
			continue
		}
		area := uint64(ctx.capWidth) * uint64(ctx.capHeight)
		if best < 0 || area < bestArea {
			best, bestArea = index, area
		}
	}
	if best < 0 {
		return nil
	}
	ctx := pool.free[best]
	pool.free = append(pool.free[:best], pool.free[best+1:]...)
	return ctx
}

// createUnlocked creates one context while temporarily dropping the pool
// lock, so in-flight releases and free-list reuse keep making progress during
// slow device allocations. The creating flag keeps creation single-flight.
// Failures are classified through the vulki sentinels: an out-of-device-memory
// failure retires the idle contexts to return their memory and retries once,
// and a second failure latches the pool as exhausted until contexts are
// actually closed or the next decode reopens the pool. Any other failure
// keeps the cached contexts and the pool state untouched - the caller fails
// its route to the CPU fallback.
func (pool *gpuRouteContextPool) createUnlocked(capWidth, capHeight int, need, hostNeed uint64) (*gpuRouteContext, error) {
	// The creating flag stays held across every unlocked device operation,
	// including teardown: drain and Close wait on it, so the workspace never
	// releases device resources under a mid-flight creation. The budget
	// reservation is taken here and rolled back on failure.
	pool.creating = true
	pool.planned += need
	pool.hostPlanned += hostNeed
	pool.mu.Unlock()
	ctx, err := pool.newContext(capWidth, capHeight)
	pool.mu.Lock()
	if err != nil && errors.Is(err, vulki.ErrOutOfDeviceMemory) && len(pool.free) > 0 {
		idle := pool.free
		pool.free = nil
		pool.dropLiveLocked(idle)
		pool.mu.Unlock()
		for _, retired := range idle {
			_ = retired.Close()
		}
		var retryErr error
		ctx, retryErr = pool.newContext(capWidth, capHeight)
		pool.mu.Lock()
		if retryErr != nil {
			err = errors.Join(err, retryErr)
		} else {
			err = nil
		}
	}
	if err != nil {
		pool.creating = false
		pool.planned -= need
		pool.hostPlanned -= hostNeed
		if errors.Is(err, vulki.ErrOutOfDeviceMemory) {
			pool.exhausted = true
		}
		pool.cond.Broadcast()
		return nil, err
	}
	ctx.deviceBytes = need
	ctx.hostBytes = hostNeed
	if pool.closed || pool.draining {
		pool.mu.Unlock()
		_ = ctx.Close()
		pool.mu.Lock()
		pool.creating = false
		pool.planned -= need
		pool.hostPlanned -= hostNeed
		pool.cond.Broadcast()
		if !pool.closed {
			return nil, errGPURoutePoolDraining
		}
		return nil, fmt.Errorf("jabcode: GPU route context pool is closed")
	}
	pool.creating = false
	pool.exhausted = false
	pool.live = append(pool.live, ctx)
	pool.cond.Broadcast()
	return ctx, nil
}

func (pool *gpuRouteContextPool) dropLiveLocked(retired []*gpuRouteContext) {
	if len(retired) == 0 {
		return
	}
	kept := pool.live[:0]
	for _, ctx := range pool.live {
		dropped := false
		for _, gone := range retired {
			if ctx == gone {
				dropped = true
				break
			}
		}
		if !dropped {
			kept = append(kept, ctx)
		} else {
			pool.planned -= ctx.deviceBytes
			pool.hostPlanned -= ctx.hostBytes
		}
	}
	pool.live = kept
	// Closing contexts returned device memory; let creation probe again.
	pool.exhausted = false
}

func (pool *gpuRouteContextPool) release(ctx *gpuRouteContext) {
	if pool == nil || ctx == nil {
		return
	}
	ctx.epoch.Add(1)
	pool.mu.Lock()
	pool.outstanding--
	// Retained overflow growth becomes budgeted memory once the context is
	// cached for reuse; folding it here keeps planned equal to the sum of
	// the live contexts' deviceBytes.
	if grown := ctx.retainedExtraBytes.Swap(0); grown > 0 {
		ctx.deviceBytes += grown
		pool.planned += grown
	}
	if pool.closed {
		pool.dropLiveLocked([]*gpuRouteContext{ctx})
		_ = ctx.Close()
	} else {
		pool.free = append(pool.free, ctx)
	}
	pool.cond.Broadcast()
	pool.mu.Unlock()
}

// pin turns a lease into one the drain does not wait for, for a holder that
// keeps its context across ReplaceBase and never runs on it while the ladder
// is rebuilt. unpin turns it back and releases it.
func (pool *gpuRouteContextPool) pin() {
	pool.mu.Lock()
	pool.outstanding--
	pool.pinned++
	pool.cond.Broadcast()
	pool.mu.Unlock()
}

func (pool *gpuRouteContextPool) unpin(ctx *gpuRouteContext) {
	pool.mu.Lock()
	pool.pinned--
	pool.outstanding++
	pool.mu.Unlock()
	pool.release(ctx)
}

// beginDrain fails new and waiting acquisitions without waiting for leases.
// The session close path signals it before waiting for its registered
// operations, so an operation blocked inside acquire wakes into the closed
// error instead of deadlocking the close.
func (pool *gpuRouteContextPool) beginDrain() {
	if pool == nil {
		return
	}
	pool.mu.Lock()
	pool.draining = true
	pool.cond.Broadcast()
	pool.mu.Unlock()
}

// drain fails new acquisitions and waits until every leased context returns
// and any in-flight creation settles. The session close path runs it so the
// cached workspace is quiescent before its lease releases and a later decode
// rebuilds the ladder over it.
func (pool *gpuRouteContextPool) drain() {
	if pool == nil {
		return
	}
	pool.mu.Lock()
	pool.draining = true
	pool.cond.Broadcast()
	for pool.outstanding > 0 || pool.creating {
		pool.cond.Wait()
	}
	pool.mu.Unlock()
}

func (pool *gpuRouteContextPool) reopen() {
	pool.mu.Lock()
	pool.draining = false
	pool.exhausted = false
	pool.cond.Broadcast()
	pool.mu.Unlock()
}

// awaitReopen waits out a ReplaceBase drain for a holder that records while
// frames go by. A closing session drains too and never reopens; quit reports
// it, and beginDrain's broadcast wakes the wait to see it.
func (pool *gpuRouteContextPool) awaitReopen(quit func() bool) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	for pool.draining && !pool.closed {
		if quit() {
			return errGPURouteAborted
		}
		pool.cond.Wait()
	}
	if pool.closed {
		return fmt.Errorf("jabcode: GPU route context pool is closed")
	}
	return nil
}

func (pool *gpuRouteContextPool) Close() error {
	if pool == nil {
		return nil
	}
	pool.mu.Lock()
	pool.closed = true
	pool.cond.Broadcast()
	for pool.outstanding > 0 || pool.pinned > 0 || pool.creating {
		pool.cond.Wait()
	}
	var closeErrors []error
	for _, ctx := range pool.free {
		closeErrors = append(closeErrors, ctx.Close())
	}
	pool.free = nil
	pool.live = nil
	pool.planned = 0
	pool.mu.Unlock()
	return errors.Join(closeErrors...)
}

// enter registers one public session operation and returns the workspace.
// Every caller must pair a successful enter with a deferred leave, so Close
// can wait for operations that have passed this gate but not yet acquired a
// route context.
func (session *GPUDecodeSession) enter() (*gpuDecodeWorkspace, error) {
	if session == nil {
		return nil, fmt.Errorf("jabcode: GPU decode session is closed")
	}
	session.enterMu.Lock()
	defer session.enterMu.Unlock()
	if session.closing.Load() || session.workspace == nil {
		return nil, fmt.Errorf("jabcode: GPU decode session is closed")
	}
	session.ops.Add(1)
	return session.workspace, nil
}

func (session *GPUDecodeSession) leave() {
	session.ops.Done()
}

// WaitReplayKernels blocks until every kernel the replay policy switches on is
// compiled and usable, or returns the first compilation error.
//
// Sessions warm these in a goroutine nothing waits on, because a cold driver
// pipeline cache can take minutes on the largest modules this package submits.
// That makes replay a race: a pass that starts before the warm finishes
// silently takes the CPU twin instead. Anything comparing the two routes has to
// settle that race first, and by waiting on the compile rather than by
// sleeping, since a sleep long enough to be safe on a cold cache is one that
// also hides what it is waiting for.
//
// It waits for the pitch-lag kernels as well as the finder chains because
// scanOnly gates both, and waiting on only one leaves the other free to switch
// mechanism mid-measurement. Compilation is per-kernel idempotent, so joining
// the warm costs nothing once it has already run.
func (session *GPUDecodeSession) WaitReplayKernels() error {
	workspace, err := session.enter()
	if err != nil {
		return err
	}
	defer session.leave()
	if err := workspace.kernels.compileFinderChains(); err != nil {
		return err
	}
	if err := workspace.kernels.compileDirectionalFinderChain(); err != nil {
		return err
	}
	return workspace.kernels.compilePitchLag()
}

// DownloadLevel copies one retained pyramid level back to the host as a
// packed RGBA bitmap. The levels are read-only once the session's build
// finished, so downloads may run concurrently with route work.
//
// No decode route calls it, and none may: a level is the device route's own
// working set, and moving one to the host to spare a CPU route its halving
// chain was the largest single line in the transfer census. It survives as the
// ladder's accessor for the parity and close-race gates.
func (session *GPUDecodeSession) DownloadLevel(level int) (*core.Bitmap, error) {
	workspace, err := session.enter()
	if err != nil {
		return nil, err
	}
	defer session.leave()
	return workspace.ladder.DownloadLevel(level)
}

// gpuRunningPrimaryLevel is one pyramid level's binarize and fold, submitted
// and not yet observed complete. pass names the pyramid pass, primary or
// historical, in phase marks and errors.
type gpuRunningPrimaryLevel struct {
	pass       string
	level      int
	recording  *vulki.Recording
	submission *vulki.Submission
	resident   *gpuResidentBinarizer
}

func startGPUPrimaryLevel(
	pass string,
	level int,
	recording *vulki.Recording,
	resident *gpuResidentBinarizer,
) (*gpuRunningPrimaryLevel, error) {
	submission, err := recording.Submit()
	if err != nil {
		_ = recording.Close()
		resident.settleFoldLocateBatch(false)
		return nil, fmt.Errorf("jabcode: submit GPU %s level %d: %w", pass, level, err)
	}
	return &gpuRunningPrimaryLevel{
		pass: pass, level: level, recording: recording, submission: submission,
		resident: resident,
	}, nil
}

// finish observes the level's completion and settles its fold. It runs once;
// later calls, and calls on nil, do nothing.
func (running *gpuRunningPrimaryLevel) finish() error {
	if running == nil || running.submission == nil {
		return nil
	}
	mark := "pyramid." + running.pass + "_batch.wait"
	phaseprobe.Markf(mark+".start", "level=%d", running.level)
	err := running.submission.Wait()
	phaseprobe.Markf(mark+".end", "level=%d error=%t", running.level, err != nil)
	running.submission = nil
	_ = running.recording.Close()
	running.resident.settleFoldLocateBatch(err == nil)
	if err != nil {
		return fmt.Errorf("jabcode: run GPU %s level %d: %w", running.pass, running.level, err)
	}
	return nil
}

// pyramidLevelsCoarseFirst lists every ladder level in the order a pass
// records them.
func (workspace *gpuDecodeWorkspace) pyramidLevelsCoarseFirst() []int {
	levels := make([]int, workspace.levelCount)
	for ordinal := range levels {
		levels[ordinal] = workspace.levelCount - 1 - ordinal
	}
	return levels
}

// recordPyramidPass runs one pass over levels, in order, into destination at
// stride bytes a level, and leaves each level's detector in prepared. A level
// without an entry there leases its context into one, so the caller's release
// covers every return. The first level clears the pyramid success word.
//
// Each level records while the one before it runs on the device, which hides
// most of the recording. A level is queued only once the one before it is
// observed complete: consecutive levels share the pyramid success word, and
// vulki holds a conflicting submission until the earlier one's completion has
// been observed, so queuing first would never return.
func (workspace *gpuDecodeWorkspace) recordPyramidPass(
	pass string,
	levels []int,
	prepared map[int]gpuPreparedPrimaryLevel,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
	destination *vulki.Buffer,
	stride int,
	quit func() bool,
) (err error) {
	var running *gpuRunningPrimaryLevel
	defer func() {
		// Only an early return leaves a level running. Its device failure is
		// reported beside the error that cut the pass short.
		if finishErr := running.finish(); finishErr != nil {
			err = errors.Join(err, finishErr)
		}
	}()
	mark := "pyramid." + pass + "_batch"
	for ordinal, level := range levels {
		if quit != nil && quit() {
			return fmt.Errorf("jabcode: GPU %s pass was cancelled before level %d", pass, level)
		}
		retained := workspace.ladder.levels[level]
		entry, leased := prepared[level]
		if !leased {
			ctx, err := workspace.contexts.acquireWaiting(
				retained.width, retained.height, nil, false,
			)
			if err != nil {
				return fmt.Errorf("jabcode: acquire GPU %s level %d context: %w", pass, level, err)
			}
			entry = gpuPreparedPrimaryLevel{ctx: ctx}
			prepared[level] = entry
		}
		ctx := entry.ctx
		recorder, err := workspace.ladder.device.NewRecorder()
		if err != nil {
			return fmt.Errorf("jabcode: create GPU %s level %d recorder: %w", pass, level, err)
		}
		phaseprobe.Markf(mark+".binarize.start", "level=%d", level)
		detector, err := ctx.bufferPrimaryBatchDetector(
			retained.buffer, retained.width, retained.height, mode, nil,
			families,
			workspace.primarySuccess, ordinal == 0, recorder,
		)
		phaseprobe.Markf(mark+".binarize.end", "level=%d error=%t", level, err != nil)
		if err != nil {
			_ = recorder.Close()
			return fmt.Errorf("jabcode: prepare GPU %s level %d: %w", pass, level, err)
		}
		phaseprobe.Markf(mark+".fold.start", "level=%d", level)
		if err := ctx.resident.foldLocateBatchResidentInto(
			variants, secondVariants, families, quit, ctx.preparer, destination,
			uint64(level*stride), recorder,
		); err != nil {
			_ = recorder.Close()
			ctx.resident.settleFoldLocateBatch(false)
			phaseprobe.Markf(mark+".fold.end", "level=%d error=true", level)
			return fmt.Errorf("jabcode: record GPU %s level %d: %w", pass, level, err)
		}
		phaseprobe.Markf(mark+".fold.end", "level=%d error=false", level)
		recording, err := recorder.Seal()
		if err != nil {
			// Seal can refuse before it takes the commands over, and the fold's
			// bindings must not be released while the recorder still holds them.
			_ = recorder.Close()
			ctx.resident.settleFoldLocateBatch(false)
			return fmt.Errorf("jabcode: seal GPU %s level %d: %w", pass, level, err)
		}
		if err := running.finish(); err != nil {
			_ = recording.Close()
			ctx.resident.settleFoldLocateBatch(false)
			return err
		}
		running, err = startGPUPrimaryLevel(pass, level, recording, ctx.resident)
		if err != nil {
			return err
		}
		entry.detector = detector
		prepared[level] = entry
	}
	return running.finish()
}

// downloadPyramidPass is a pass's one host-facing transfer: size bytes of
// source from offset, every level's section in one operation.
func (workspace *gpuDecodeWorkspace) downloadPyramidPass(
	pass string,
	label string,
	source *vulki.Buffer,
	offset int,
	size int,
) ([]byte, error) {
	out := make([]byte, size)
	recorder, err := workspace.ladder.device.NewRecorder()
	if err != nil {
		return nil, fmt.Errorf("jabcode: create GPU pyramid %s result recorder: %w", pass, err)
	}
	defer recorder.Close()
	phaseprobe.Count(label, len(out))
	if err := recorder.Download(source, uint64(offset), out); err != nil {
		return nil, fmt.Errorf("jabcode: record GPU pyramid %s result download: %w", pass, err)
	}
	mark := "pyramid." + pass + "_batch.download"
	phaseprobe.Mark(mark + ".start")
	if err := submitAndWait(recorder); err != nil {
		phaseprobe.Markf(mark+".end", "error=true")
		return nil, fmt.Errorf("jabcode: download GPU pyramid %s results: %w", pass, err)
	}
	phaseprobe.Markf(mark+".end", "error=false")
	return out, nil
}

// PrepareCurrentPyramidBatch runs every current-family pyramid level into one
// device-resident result allocation and downloads that allocation once. The
// ordinary level routes consume the prepared entries through
// DecodeLevelCurrentBatch, retaining their context leases only as long as
// final message parsing can still need resident pixels.
//
// LDPC success is where the current pyramid stops recording, and so it is
// where the historical families start. When no level's selected attempt
// corrected and historical variants are given, every level whose current
// batch weighed its whole retry graph goes to a historical pass. That pass
// runs the BSI-era family alone beside the level routes, which do not wait for
// it, and downloads its results once more; TakeHistoricalLevel hands each
// level's answer over. quit ends the pass between levels. A read the current
// family corrects never records it, but a correction is not yet a message:
// the corrected levels report their final verdicts through SettleCorrection,
// and AwaitCorrections lets the other levels wait for them.
func (session *GPUDecodeSession) PrepareCurrentPyramidBatch(
	variants []wire.Variant,
	historical []wire.Variant,
	mode int,
	quit func() bool,
) (err error) {
	workspace, err := session.enter()
	if err != nil {
		return err
	}
	defer session.leave()
	if len(variants) < 1 || len(variants) > 2 || len(historical) > 2 ||
		mode != IntensiveDetect {
		return fmt.Errorf("jabcode: invalid GPU current pyramid batch request")
	}
	for _, variant := range historical {
		if variant != wire.BSI && variant != wire.PreV2C {
			return fmt.Errorf("jabcode: GPU historical pyramid pass does not cover variant %d", variant)
		}
	}
	if workspace.primaryResults == nil {
		return fmt.Errorf("jabcode: GPU pyramid primary result buffer is unavailable")
	}
	if len(historical) != 0 && workspace.historicalResults == nil {
		return fmt.Errorf("jabcode: GPU pyramid historical result buffer is unavailable")
	}
	if !workspace.kernels.finderChainsReady() ||
		!workspace.kernels.pitchLagKernelsReady() ||
		!workspace.kernels.directionalFinderChainReady() {
		return fmt.Errorf("jabcode: GPU primary batch kernels are still warming")
	}
	if err := workspace.kernels.directionalFinderChainError(); err != nil {
		return err
	}
	session.primaryMu.Lock()
	alreadyPrepared := session.primaryPrepared != nil
	session.primaryMu.Unlock()
	if alreadyPrepared {
		return fmt.Errorf("jabcode: GPU current pyramid batch is already prepared")
	}

	prepared := make(map[int]gpuPreparedPrimaryLevel, workspace.levelCount)
	resultBytes := gpuPrimaryCompactBytes
	hasWork := false
	corrected := make(map[int]bool)
	published := false
	defer func() {
		if published {
			return
		}
		for _, level := range prepared {
			workspace.contexts.release(level.ctx)
		}
	}()
	if err := workspace.recordPyramidPass(
		"primary", workspace.pyramidLevelsCoarseFirst(), prepared,
		variants, nil, FinderFamilyCurrent.Mask(), mode,
		workspace.primaryResults, resultBytes, nil,
	); err != nil {
		return err
	}
	out, err := workspace.downloadPyramidPass(
		"primary", "download.primary_result_batch",
		workspace.primaryResults, 0, workspace.levelCount*resultBytes,
	)
	if err != nil {
		return err
	}
	for level := range workspace.levelCount {
		start := level * resultBytes
		attempts, state, err := gpuPrimaryCompactResults(
			out[start:start+resultBytes], variants,
		)
		if err != nil {
			return fmt.Errorf("jabcode: parse GPU primary level %d: %w", level, err)
		}
		entry := prepared[level]
		entry.attempts = attempts
		entry.state = state
		payloads := 0
		for _, attempt := range attempts {
			if attempt.Result.PayloadOK {
				payloads++
				phaseprobe.Markf(
					"pyramid.primary_batch.payload",
					"level=%d slot=%d geometry=%d alignment=%t",
					level, attempt.Slot, attempt.Geometry, attempt.AlignmentRetry,
				)
			}
		}
		phaseprobe.Markf(
			"pyramid.primary_batch.level",
			"level=%d found=%t consistent=%t pass=%d geometry=%#x admitted=%#x located=%#x slots=%d metadata_failed=%d unsupported=%d attempts=%d payloads=%d decline=%#x",
			level, state.Have, state.Consistent, state.Pass, state.Geometry,
			state.Admitted, state.Located,
			state.Slots, state.MetadataFailed,
			state.Unsupported, len(attempts), payloads, state.Decline,
		)
		hasWork = hasWork || len(attempts) != 0
		if payloads != 0 {
			corrected[level] = true
		}
		entry.mode = mode
		entry.variants = append([]wire.Variant(nil), variants...)
		prepared[level] = entry
	}
	if session.closing.Load() {
		return fmt.Errorf("jabcode: GPU decode session is closing")
	}
	var pass *gpuHistoricalPass
	hypotheses := newGPUHypotheses()
	if len(corrected) != 0 {
		hypotheses.arm(corrected)
	} else if len(historical) != 0 {
		pass = newGPUHistoricalPass(workspace, prepared, hypotheses)
	}
	if pass == nil && len(corrected) == 0 {
		hypotheses = nil
	}
	session.primaryMu.Lock()
	session.primaryPrepared = prepared
	session.historical = pass
	session.hypotheses = hypotheses
	session.primaryMu.Unlock()
	session.primaryHasWork.Store(hasWork)
	session.primaryCorrected.Store(len(corrected) != 0)
	published = true
	if pass != nil {
		if _, err := session.enter(); err != nil {
			pass.finish(err)
			return nil
		}
		go func() {
			defer session.leave()
			pass.finish(pass.run(workspace, historical, mode, func() bool {
				return session.closing.Load() || quit != nil && quit()
			}))
		}()
	}
	return nil
}

// gpuHistoricalPass is the historical families' pass over a prepared pyramid
// whose current pass corrected nothing. It covers the levels whose current
// batch weighed the whole retry graph, owns their contexts while it runs, and
// hands each level's answer over with that lease. A level it does not cover
// keeps its prepared context and its own route.
type gpuHistoricalPass struct {
	contexts   *gpuRouteContextPool
	hypotheses *gpuHypotheses
	order      []int
	done       chan struct{}

	mu     sync.Mutex
	levels map[int]gpuHistoricalLevel
	err    error
}

type gpuHistoricalLevel struct {
	ctx      *gpuRouteContext
	detector *PrimaryDetector
	second   PrimaryBatchSecondFamily
	taken    bool
}

// newGPUHistoricalPass moves the covered levels' contexts out of prepared, or
// returns nil when no level qualifies. A covered level's prepared detector
// stays for the current attempts, which are host data once nothing corrected.
func newGPUHistoricalPass(
	workspace *gpuDecodeWorkspace,
	prepared map[int]gpuPreparedPrimaryLevel,
	hypotheses *gpuHypotheses,
) *gpuHistoricalPass {
	pass := &gpuHistoricalPass{
		contexts:   workspace.contexts,
		hypotheses: hypotheses,
		done:       make(chan struct{}),
		levels:     make(map[int]gpuHistoricalLevel),
	}
	for _, level := range workspace.pyramidLevelsCoarseFirst() {
		entry := prepared[level]
		if !entry.state.weighedEveryPass() {
			continue
		}
		pass.order = append(pass.order, level)
		pass.levels[level] = gpuHistoricalLevel{ctx: entry.ctx}
		entry.ctx = nil
		prepared[level] = entry
	}
	if len(pass.order) == 0 {
		return nil
	}
	return pass
}

// run records the BSI-era family alone over the covered levels, downloads
// their sections in one transfer and parses each into its level.
func (pass *gpuHistoricalPass) run(
	workspace *gpuDecodeWorkspace,
	historical []wire.Variant,
	mode int,
	quit func() bool,
) (err error) {
	phaseprobe.Mark("pyramid.historical_batch.start")
	defer func() { phaseprobe.Markf("pyramid.historical_batch.end", "error=%v", err) }()
	leases := make(map[int]gpuPreparedPrimaryLevel, len(pass.order))
	for _, level := range pass.order {
		leases[level] = gpuPreparedPrimaryLevel{ctx: pass.levels[level].ctx}
	}
	resultBytes := gpuHistoricalCompactBytes
	if err := workspace.recordPyramidPass(
		"historical", pass.order, leases, nil, historical, FinderFamilyBSI.Mask(), mode,
		workspace.historicalResults, resultBytes, quit,
	); err != nil {
		return err
	}
	first, last := slices.Min(pass.order), slices.Max(pass.order)
	out, err := workspace.downloadPyramidPass(
		"historical", "download.historical_result_batch", workspace.historicalResults,
		first*resultBytes, (last+1-first)*resultBytes,
	)
	if err != nil {
		return err
	}
	pass.mu.Lock()
	defer pass.mu.Unlock()
	hypotheses := make(map[int]bool)
	defer func() {
		if err == nil {
			pass.hypotheses.arm(hypotheses)
		}
	}()
	for _, level := range pass.order {
		start := (level - first) * resultBytes
		second, use, err := pass.levels[level].ctx.resident.historicalFamily(
			out[start:start+resultBytes], historical,
		)
		if err != nil {
			return fmt.Errorf("jabcode: parse GPU historical level %d: %w", level, err)
		}
		phaseprobe.Markf(
			"pyramid.historical_batch.level",
			"level=%d have=%t consistent=%t weighed=%t admitted=%#x declined=%#x attempts=%d records=%d words=%d overflow=%t",
			level, second.Have, second.Consistent, second.Weighed, second.Admitted,
			second.Declined, len(second.Attempts), use.Records, use.Words, use.Overflow,
		)
		if len(second.Attempts) != 0 {
			hypotheses[level] = true
		}
		entry := pass.levels[level]
		entry.detector = leases[level].detector
		entry.second = second
		pass.levels[level] = entry
	}
	return nil
}

// finish ends the pass. A failed pass hands no level over, so its contexts
// return to the pool before any route waiting on the pass can ask for one.
func (pass *gpuHistoricalPass) finish(err error) {
	pass.mu.Lock()
	pass.err = err
	if err != nil {
		pass.releaseLocked()
		pass.hypotheses.arm(nil)
	}
	pass.mu.Unlock()
	close(pass.done)
}

// release returns every context no route took, once the pass has ended.
func (pass *gpuHistoricalPass) release() {
	<-pass.done
	pass.mu.Lock()
	defer pass.mu.Unlock()
	pass.releaseLocked()
}

func (pass *gpuHistoricalPass) releaseLocked() {
	for level, entry := range pass.levels {
		if !entry.taken {
			pass.contexts.release(entry.ctx)
			entry.taken = true
			pass.levels[level] = entry
		}
	}
}

// HistoricalLevel is one level's answer from the historical pass.
type HistoricalLevel struct {
	Detector *PrimaryDetector
	Second   PrimaryBatchSecondFamily
}

// HistoricalPassCovers reports whether the prepared pyramid's historical pass
// owns level's historical families.
func (session *GPUDecodeSession) HistoricalPassCovers(level int) bool {
	if session == nil {
		return false
	}
	session.primaryMu.Lock()
	pass := session.historical
	session.primaryMu.Unlock()
	if pass == nil {
		return false
	}
	pass.mu.Lock()
	defer pass.mu.Unlock()
	_, covered := pass.levels[level]
	return covered
}

// TakeHistoricalLevel waits for the historical pass and hands over level's
// answer with its context's lease, which the returned release ends. It fails
// when the pass does not cover level, has failed, or was cancelled, and a
// level is handed over once.
func (session *GPUDecodeSession) TakeHistoricalLevel(level int) (HistoricalLevel, func(), error) {
	workspace, err := session.enter()
	if err != nil {
		return HistoricalLevel{}, nil, err
	}
	session.primaryMu.Lock()
	pass := session.historical
	session.primaryMu.Unlock()
	if pass == nil {
		session.leave()
		return HistoricalLevel{}, nil, fmt.Errorf("jabcode: GPU pyramid has no historical pass")
	}
	<-pass.done
	pass.mu.Lock()
	entry, covered := pass.levels[level]
	if !covered || entry.taken || pass.err != nil {
		err := pass.err
		pass.mu.Unlock()
		session.leave()
		if err == nil {
			err = fmt.Errorf("jabcode: GPU historical pass does not hold level %d", level)
		}
		return HistoricalLevel{}, nil, err
	}
	entry.taken = true
	pass.levels[level] = entry
	pass.mu.Unlock()
	var once sync.Once
	return HistoricalLevel{Detector: entry.detector, Second: entry.second}, func() {
		once.Do(func() {
			workspace.contexts.release(entry.ctx)
			session.leave()
		})
	}, nil
}

// CurrentPyramidBatchHasWork reports whether any prepared level returned a
// current-family hypothesis. Empty sibling levels can then stop without
// starting historical materializing routes while that hypothesis is parsed.
func (session *GPUDecodeSession) CurrentPyramidBatchHasWork() bool {
	return session != nil && session.primaryHasWork.Load()
}

// gpuHypotheses holds the verdicts of a prepared pyramid's hypotheses: the
// levels whose current attempt corrected or, where none did, the levels the
// historical pass returned attempts for. Neither is yet a message, since a
// corrected payload can still fail its final parse or its docked tree. The
// pass arms the set only once it has run, so a verdict that arrives earlier is
// kept until then. settled closes once one hypothesis became a message or all
// of them failed.
type gpuHypotheses struct {
	mu       sync.Mutex
	armed    bool
	pending  map[int]bool
	early    map[int]bool
	accepted bool
	settled  chan struct{}
}

func newGPUHypotheses() *gpuHypotheses {
	return &gpuHypotheses{early: make(map[int]bool), settled: make(chan struct{})}
}

// arm fixes the pending levels; the first call counts.
func (hypotheses *gpuHypotheses) arm(pending map[int]bool) {
	hypotheses.mu.Lock()
	defer hypotheses.mu.Unlock()
	if hypotheses.armed {
		return
	}
	hypotheses.armed = true
	hypotheses.pending = make(map[int]bool, len(pending))
	for level := range pending {
		if accepted, settled := hypotheses.early[level]; settled {
			hypotheses.accepted = hypotheses.accepted || accepted
		} else {
			hypotheses.pending[level] = true
		}
	}
	hypotheses.early = nil
	hypotheses.closeIfSettledLocked()
}

// settle records level's verdict; the first verdict of a level counts, and a
// level that holds no hypothesis has none to record.
func (hypotheses *gpuHypotheses) settle(level int, accepted bool) {
	hypotheses.mu.Lock()
	defer hypotheses.mu.Unlock()
	if !hypotheses.armed {
		if _, settled := hypotheses.early[level]; !settled {
			hypotheses.early[level] = accepted
		}
		return
	}
	if !hypotheses.pending[level] {
		return
	}
	delete(hypotheses.pending, level)
	hypotheses.accepted = hypotheses.accepted || accepted
	hypotheses.closeIfSettledLocked()
}

func (hypotheses *gpuHypotheses) closeIfSettledLocked() {
	select {
	case <-hypotheses.settled:
	default:
		if hypotheses.accepted || len(hypotheses.pending) == 0 {
			close(hypotheses.settled)
		}
	}
}

// abandon settles every hypothesis still open as failed, so no waiter
// outlives the prepared pyramid.
func (hypotheses *gpuHypotheses) abandon() {
	hypotheses.mu.Lock()
	defer hypotheses.mu.Unlock()
	hypotheses.armed = true
	hypotheses.pending = nil
	hypotheses.early = nil
	hypotheses.closeIfSettledLocked()
}

// CurrentPyramidCorrected reports whether any prepared level's current attempt
// reached LDPC success. The pyramid then recorded no historical pass, and a
// level that did not correct has its historical families left to it only if
// no correction becomes a message; AwaitHypotheses tells it which.
func (session *GPUDecodeSession) CurrentPyramidCorrected() bool {
	return session != nil && session.primaryCorrected.Load()
}

// SettleHypothesis records whether level's hypothesis became a message: its
// corrected current attempt, or the attempts the historical pass returned for
// it. A level that holds no hypothesis has no verdict, and only a level's
// first verdict counts.
func (session *GPUDecodeSession) SettleHypothesis(level int, accepted bool) {
	if hypotheses := session.currentHypotheses(); hypotheses != nil {
		hypotheses.settle(level, accepted)
	}
}

// AwaitHypotheses waits until one of the prepared pyramid's hypotheses became
// a message or all of them failed, and reports whether one did. Without a
// hypothesis it reports false at once. A waiter must hold no lease, since the
// levels it waits for may need one to reach their verdicts.
func (session *GPUDecodeSession) AwaitHypotheses() bool {
	hypotheses := session.currentHypotheses()
	if hypotheses == nil {
		return false
	}
	<-hypotheses.settled
	hypotheses.mu.Lock()
	defer hypotheses.mu.Unlock()
	return hypotheses.accepted
}

func (session *GPUDecodeSession) currentHypotheses() *gpuHypotheses {
	if session == nil {
		return nil
	}
	session.primaryMu.Lock()
	defer session.primaryMu.Unlock()
	return session.hypotheses
}

func samePrimaryVariants(left, right []wire.Variant) bool {
	if len(left) != len(right) {
		return false
	}
	for index := range left {
		if left[index] != right[index] {
			return false
		}
	}
	return true
}

func (session *GPUDecodeSession) takePreparedPrimaryLevel(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	mode int,
) (gpuPreparedPrimaryLevel, bool) {
	session.primaryMu.Lock()
	defer session.primaryMu.Unlock()
	prepared, ok := session.primaryPrepared[level]
	if !ok || prepared.mode != mode || len(secondVariants) != 0 ||
		!samePrimaryVariants(prepared.variants, variants) {
		return gpuPreparedPrimaryLevel{}, false
	}
	delete(session.primaryPrepared, level)
	return prepared, true
}

func (session *GPUDecodeSession) releaseUnusedPrimaryLevels() {
	if session == nil || session.workspace == nil {
		return
	}
	session.primaryMu.Lock()
	prepared := session.primaryPrepared
	session.primaryPrepared = nil
	pass := session.historical
	session.historical = nil
	hypotheses := session.hypotheses
	session.hypotheses = nil
	session.primaryMu.Unlock()
	session.primaryHasWork.Store(false)
	session.primaryCorrected.Store(false)
	for _, level := range prepared {
		session.workspace.contexts.release(level.ctx)
	}
	if pass != nil {
		pass.release()
	}
	if hypotheses != nil {
		hypotheses.abandon()
	}
}

// DecodeLevelCurrentBatch keeps the ordinary current-family route resident
// from its row-first finder decision through primary admission. The caller
// receives one fixed result batch and retains the context only for final
// message parsing or a docked continuation. Families without the current one
// run the historical families alone, with no current variants, and leave the
// current family unjudged.
func (session *GPUDecodeSession) DecodeLevelCurrentBatch(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
	quit func() bool,
) (detector *PrimaryDetector, batch PrimaryBatch, release func(), err error) {
	detector, batch, _, release, err = session.decodeLevelBatch(
		level, variants, secondVariants, families, mode, quit, nil,
	)
	return detector, batch, release, err
}

// DecodeLevelBatchDiagnosed is DecodeLevelCurrentBatch for `--diag`: the same
// batch, never taken from a prepared pyramid, which also hands back every pass
// it weighed, in pass order, with the pictures images asks for, and the module
// grid sampled at each current-family geometry an attempt came from. Only
// those cross beyond the result batch, and only to be reported.
func (session *GPUDecodeSession) DecodeLevelBatchDiagnosed(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
	quit func() bool,
	images BatchImages,
) (*PrimaryDetector, PrimaryBatch, BatchDiagnostics, func(), error) {
	return session.decodeLevelBatch(level, variants, secondVariants, families, mode, quit, &images)
}

// decodeLevelBatch runs one level's batch; diagnose is nil for an ordinary
// read and names the pictures to bring back for a diagnosed one.
func (session *GPUDecodeSession) decodeLevelBatch(
	level int,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
	mode int,
	quit func() bool,
	diagnose *BatchImages,
) (detector *PrimaryDetector, batch PrimaryBatch, diag BatchDiagnostics, release func(), err error) {
	phaseprobe.Markf("level.batch.enter", "level=%d", level)
	workspace, err := session.enter()
	if err != nil {
		phaseprobe.Markf("level.batch.return", "level=%d", level)
		return nil, batch, diag, nil, err
	}
	held := false
	defer func() {
		if !held {
			session.leave()
			phaseprobe.Markf("level.batch.return", "level=%d", level)
		}
	}()
	if level < 0 || level >= len(workspace.ladder.levels) {
		return nil, batch, diag, nil, fmt.Errorf("jabcode: invalid GPU decode level %d", level)
	}
	if quit != nil && quit() {
		return nil, batch, diag, nil, fmt.Errorf("jabcode: GPU primary batch was cancelled")
	}
	// A diagnosed batch always runs its own, so it leaves a prepared level be.
	var prepared gpuPreparedPrimaryLevel
	ok := false
	if diagnose == nil {
		prepared, ok = session.takePreparedPrimaryLevel(level, variants, secondVariants, mode)
	}
	if ok {
		if prepared.state.Decline != 0 {
			workspace.contexts.release(prepared.ctx)
			return nil, batch, diag, nil, fmt.Errorf(
				"jabcode: resident GPU primary batch declined level %d (%#x)",
				level, prepared.state.Decline,
			)
		}
		held = true
		var once sync.Once
		return prepared.detector, PrimaryBatch{
			Attempts: prepared.attempts,
			Weighed:  prepared.state.weighedEveryPass(),
		}, diag, func() {
			once.Do(func() {
				workspace.contexts.release(prepared.ctx)
				session.leave()
				phaseprobe.Markf("level.batch.return", "level=%d", level)
			})
		}, nil
	}
	if !workspace.kernels.finderChainsReady() ||
		!workspace.kernels.pitchLagKernelsReady() ||
		!workspace.kernels.directionalFinderChainReady() {
		return nil, batch, diag, nil, fmt.Errorf("jabcode: GPU primary batch kernels are still warming")
	}
	if err := workspace.kernels.directionalFinderChainError(); err != nil {
		return nil, batch, diag, nil, err
	}
	retained := workspace.ladder.levels[level]
	ctx, err := workspace.contexts.acquire(retained.width, retained.height, quit)
	if err != nil {
		return nil, batch, diag, nil, err
	}
	defer func() {
		if !held {
			workspace.contexts.release(ctx)
		}
	}()
	detector, err = ctx.bufferPrimaryBatchDetector(
		retained.buffer, retained.width, retained.height,
		mode, quit, families, nil, false, nil,
	)
	if err != nil {
		return nil, batch, diag, nil, err
	}
	if quit != nil && quit() {
		return nil, batch, diag, nil, fmt.Errorf("jabcode: GPU primary batch was cancelled after binarization")
	}
	var capture *gpuPassCapture
	if diagnose != nil {
		capture = &gpuPassCapture{
			device: ctx.resident.device, kernels: ctx.resident.kernels, images: *diagnose,
			width: retained.width, height: retained.height,
		}
		defer capture.close()
		detector.diagPictures = diagnose.Pictures
	}
	out, err := ctx.resident.foldLocateBatchResident(
		variants, secondVariants, families, quit, ctx.preparer, nil, 0, nil, capture,
	)
	if err != nil {
		return nil, batch, diag, nil, err
	}
	batch, state, err := ctx.parseLevelBatch(level, out, variants, secondVariants, families)
	if err != nil {
		return nil, batch, diag, nil, err
	}
	if capture != nil {
		weighed := state.Admitted | batch.Second.Admitted
		prepared, err := capture.preparedPasses()
		if err != nil {
			return nil, batch, diag, nil, err
		}
		for pass := range maxFinderPreparedPasses {
			if weighed&(1<<pass) == 0 {
				continue
			}
			var record BatchPass
			var admitted FinderFamilySet
			if state.Admitted&(1<<pass) != 0 {
				admitted |= FinderFamilyCurrent.Mask()
			}
			if batch.Second.Admitted&(1<<pass) != 0 {
				admitted |= FinderFamilyBSI.Mask()
			}
			// An admitted family still traverses a skipped pass, over the masks
			// an earlier pass left, so its counters and images are not this
			// pass's.
			if prepared&(1<<pass) == 0 {
				record.Stats.Label = finderPreparedPassLabel(pass)
				record.Trace = FinderPassTrace{Families: admitted, Skipped: true}
				diag.Passes = append(diag.Passes, record)
				continue
			}
			if record, err = capture.readFinderPass(pass, admitted); err != nil {
				return nil, batch, diag, nil, err
			}
			if capture.images.Inputs {
				if record.Input, err = capture.input(pass); err != nil {
					return nil, batch, diag, nil, err
				}
			}
			if capture.images.Thresholds {
				if record.Thresholds, err = capture.thresholds(pass); err != nil {
					return nil, batch, diag, nil, err
				}
			}
			diag.Passes = append(diag.Passes, record)
		}
		if err := collectBatchSamples(capture, &diag, slices.Concat(batch.Attempts, batch.Second.Attempts)); err != nil {
			return nil, batch, diag, nil, err
		}
		if err := capture.collectSecondaries(&diag, batch.Second.Attempts); err != nil {
			return nil, batch, diag, nil, err
		}
		if err := capture.readFinderRejections(&diag, weighed); err != nil {
			return nil, batch, diag, nil, err
		}
	}
	held = true
	var once sync.Once
	return detector, batch, diag, func() {
		once.Do(func() {
			workspace.contexts.release(ctx)
			session.leave()
			phaseprobe.Markf("level.batch.return", "level=%d", level)
		})
	}, nil
}

// LocateLevelFamilies runs the complete integrated finder retry ladder on one
// retained pyramid level. Every retry reuses the leased context's resident
// balanced pixels and returns only packed masks or compact reductions until
// pixels are needed downstream.
//
// **The returned release must be called when the caller is done with the
// detector**, and it is never nil once the detector is. The lease used to end
// here, which forced every level that located anything to download its whole
// balanced image before returning - tens of megabytes per level, on every
// level, when only the level that goes on to sample ever reads them. Holding
// the lease across the caller's decode is what makes that download lazy. It
// costs no extra contexts: the pool is warmed with one per pyramid level, and a
// level only ever holds its own.
func (session *GPUDecodeSession) LocateLevelFamilies(
	level int,
	wanted FinderFamilySet,
	mode int,
	quit func() bool,
	trace *DetectorTrace,
) (detector *PrimaryDetector, found FinderFamilySet, release func(), err error) {
	phaseprobe.Markf("level.enter", "level=%d", level)
	workspace, err := session.enter()
	if err != nil {
		phaseprobe.Markf("level.return", "level=%d", level)
		return nil, 0, nil, err
	}
	held := false
	defer func() {
		if !held {
			session.leave()
			phaseprobe.Markf("level.return", "level=%d", level)
		}
	}()
	if level < 0 || level >= len(workspace.ladder.levels) {
		return nil, 0, nil, fmt.Errorf("jabcode: invalid GPU decode level %d", level)
	}
	retained := workspace.ladder.levels[level]
	phaseprobe.Markf("level.context.start", "level=%d", level)
	ctx, err := workspace.contexts.acquire(retained.width, retained.height, quit)
	phaseprobe.Markf("level.context.end", "level=%d error=%t", level, err != nil)
	if err != nil {
		return nil, 0, nil, err
	}
	defer func() {
		if !held {
			workspace.contexts.release(ctx)
		}
	}()
	phaseprobe.Markf("level.binarize.start", "level=%d", level)
	detector, err = ctx.bufferDetector(retained.buffer, retained.width, retained.height, mode, wanted, quit, trace)
	phaseprobe.Markf("level.binarize.end", "level=%d error=%t", level, err != nil)
	if err != nil {
		return nil, 0, nil, err
	}
	phaseprobe.Markf("level.locate.start", "level=%d", level)
	found, err = detector.locateFinderFamilies(wanted, ctx.preparer)
	phaseprobe.Markf("level.locate.end",
		"level=%d error=%t directional_chain_hits=%d directional_device_sweeps=%d "+
			"dirchain_ready=%t sweep_ms=%.1f host_ms=%.1f",
		level, err != nil, detector.directionalDeviceChainHits,
		detector.directionalDeviceSweeps, workspace.kernels.directionalFinderChainReady(),
		float64(detector.directionalSweepNanos)/1e6, float64(detector.directionalHostNanos)/1e6)
	if err != nil {
		return nil, 0, nil, err
	}
	detector, found, err = finishGPUDetector(detector, found, trace)
	if err != nil || detector == nil {
		return nil, 0, nil, err
	}
	held = true
	var once sync.Once
	return detector, found, func() {
		once.Do(func() {
			workspace.contexts.release(ctx)
			session.leave()
			phaseprobe.Markf("level.return", "level=%d", level)
		})
	}, nil
}

func (ctx *gpuRouteContext) bufferDetector(
	input *vulki.Buffer,
	width, height int,
	mode int,
	wanted FinderFamilySet,
	quit func() bool,
	trace *DetectorTrace,
) (*PrimaryDetector, error) {
	return ctx.bufferDetectorWithControl(
		input, width, height, mode, wanted, quit, trace, false, nil, false, nil,
	)
}

// parseLevelBatch reads one level's result batch, as the fold left it, into
// each family's verdict. The zero state has weighed nothing, which is what a
// batch that did no current work reports for that family.
func (ctx *gpuRouteContext) parseLevelBatch(
	level int,
	out []byte,
	variants []wire.Variant,
	secondVariants []wire.Variant,
	families FinderFamilySet,
) (PrimaryBatch, gpuPrimaryBatchState, error) {
	var batch PrimaryBatch
	var state gpuPrimaryBatchState
	var err error
	if families.Has(FinderFamilyCurrent) {
		batch.Attempts, state, err = gpuPrimaryBatchResults(out, variants)
		if err != nil {
			return PrimaryBatch{}, state, err
		}
		if state.Decline != 0 {
			return PrimaryBatch{}, state, fmt.Errorf(
				"jabcode: resident GPU primary batch declined level %d (%#x)",
				level, state.Decline,
			)
		}
		batch.Weighed = state.weighedEveryPass()
	}
	switch {
	case !bsiFamilyFinderEnabled || !families.Has(FinderFamilyBSI):
	case families.Has(FinderFamilyCurrent):
		batch.Second, err = gpuPrimaryBatchSecondFamily(out, secondVariants)
	default:
		batch.Second, _, err = ctx.resident.historicalFamily(out, secondVariants)
	}
	if err != nil {
		return PrimaryBatch{}, state, err
	}
	return batch, state, nil
}

// bufferPrimaryBatchDetector binarizes for the resident primary batch. A
// non-nil into takes the commands for the caller to submit, as
// BinarizePrimaryBatch describes.
func (ctx *gpuRouteContext) bufferPrimaryBatchDetector(
	input *vulki.Buffer,
	width, height int,
	mode int,
	quit func() bool,
	families FinderFamilySet,
	pyramidSuccess *vulki.Buffer,
	resetSuccess bool,
	into *vulki.Recorder,
) (*PrimaryDetector, error) {
	if mode != IntensiveDetect || families == 0 {
		return nil, fmt.Errorf("jabcode: resident GPU primary batch requires intensive detection of a family")
	}
	return ctx.bufferDetectorWithControl(
		input, width, height, mode, families, quit, nil, true,
		pyramidSuccess, resetSuccess, into,
	)
}

func (ctx *gpuRouteContext) bufferDetectorWithControl(
	input *vulki.Buffer,
	width, height int,
	mode int,
	wanted FinderFamilySet,
	quit func() bool,
	trace *DetectorTrace,
	primaryControl bool,
	pyramidSuccess *vulki.Buffer,
	resetSuccess bool,
	into *vulki.Recorder,
) (*PrimaryDetector, error) {
	ctx.resident.SetRowStride(finderRowStride(height, mode))
	var channels [3]*core.Bitmap
	var hits *finderPassRowHits
	var materialize func() error
	var err error
	scanChannels := finderScanChannelMask(
		wanted.Has(FinderFamilyCurrent),
		wanted.Has(FinderFamilyBSI) && bsiFamilyFinderEnabled,
	)
	if primaryControl {
		channels, hits, materialize, err = ctx.resident.BinarizePrimaryBatch(
			input, width, height, scanChannels, pyramidSuccess, resetSuccess, into,
		)
	} else {
		channels, hits, materialize, err = ctx.resident.Binarize(
			input,
			width,
			height,
			nil,
			false,
			scanChannels,
		)
	}
	if err != nil {
		return nil, err
	}
	ctx.preparer.setInput(width, height, trace != nil, scanChannels)
	return ctx.newResidentDetector(width, height, mode, quit, trace, channels, hits, materialize), nil
}

// newResidentDetector builds the host's view of a level the context holds
// resident: shape-only pixels and masks that materialize on a host stage's
// first read, and the device stages, all valid while the caller keeps the
// context leased.
func (ctx *gpuRouteContext) newResidentDetector(
	width, height, mode int,
	quit func() bool,
	trace *DetectorTrace,
	channels [3]*core.Bitmap,
	hits *finderPassRowHits,
	materialize func() error,
) *PrimaryDetector {
	balanced := &core.Bitmap{
		Width: width, Height: height, Channels: 4,
	}
	detector := &PrimaryDetector{
		BM: balanced, Ch: channels, Mode: mode, Quit: quit, Trace: trace,
		rowHits: hits, materializeChannels: materialize,
	}
	leaseEpoch := ctx.epoch.Load()
	detector.materializeBitmap = func() error {
		// Materialization normally happens while the route still holds the
		// context; the epoch guard keeps a stale detector from reading pixels
		// a later route overwrote.
		if ctx.epoch.Load() != leaseEpoch {
			return fmt.Errorf("jabcode: GPU route context was released before materialization")
		}
		downloaded, err := ctx.resident.DownloadBalanced(width, height)
		if err != nil {
			return err
		}
		balanced.Pix = downloaded.Pix
		return nil
	}
	detector.sampleGrid = func(
		pt core.Perspective, side image.Point, delta [3]core.PointF,
	) (*core.Bitmap, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, fmt.Errorf("jabcode: GPU route context was released before sampling")
		}
		return ctx.resident.SampleSymbol(width, height, pt, side, delta)
	}
	detector.sampleBlocks = func(
		side image.Point, blocks []AlignmentBlock,
	) (*core.Bitmap, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, fmt.Errorf("jabcode: GPU route context was released before the alignment resample")
		}
		return ctx.resident.SampleBlocks(width, height, side, blocks)
	}
	detector.drawOverlay = func(segments []OverlaySegment) (*image.NRGBA, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, fmt.Errorf("jabcode: GPU route context was released before the overlay")
		}
		return ctx.resident.DrawOverlay(width, height, segments, detector.diagPictures)
	}
	detector.correctPayload = gpuPayloadCorrector{resident: ctx.resident, epoch: &ctx.epoch, lease: leaseEpoch}
	detector.walkMetadata = gpuMetadataWalker{resident: ctx.resident, epoch: &ctx.epoch, lease: leaseEpoch}
	detector.decodePrimary = gpuPrimaryDecoder{resident: ctx.resident, epoch: &ctx.epoch, lease: leaseEpoch}
	detector.materializeGrid = gpuGridMaterializer{resident: ctx.resident, epoch: &ctx.epoch, lease: leaseEpoch}
	detector.finderPool = func() ([]FinderPattern, bool) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, false
		}
		return ctx.resident.MaterializeFinderPool()
	}
	detector.seedHistogram = func() ([]uint32, bool) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, false
		}
		return ctx.resident.MaterializeSeedHistogram()
	}
	detector.resetFinderPools = func() {
		if ctx.epoch.Load() != leaseEpoch {
			return
		}
		// A failed reset leaves the previous locate's candidates in the union,
		// where they would complete this locate's fourth corner from a symbol
		// it never saw. The resident binarizer records the failure and declines
		// to fold until a reset succeeds, so the arm drops rather than reading
		// a stale pool.
		_ = ctx.resident.ResetFinderPools()
	}
	detector.searchChannelOffsets = func(
		pt core.Perspective, side image.Point,
	) ([3]core.PointF, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return [3]core.PointF{}, fmt.Errorf(
				"jabcode: GPU route context was released before the channel-offset search")
		}
		return ctx.resident.SearchChannelOffsets(width, height, pt, side)
	}
	detector.walkModuleCounts = func(fps []FinderPattern) ([4]int, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return [4]int{}, fmt.Errorf("jabcode: GPU route context was released before the edge walk")
		}
		return ctx.resident.LocalModuleCounts(width, height, fps)
	}
	detector.searchAlignment = func(grid alignmentGrid) ([]FinderPattern, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, fmt.Errorf("jabcode: GPU route context was released before the alignment search")
		}
		return ctx.resident.SearchAlignment(width, height, grid)
	}
	detector.searchAlignmentPositions = func(
		apType int, candidates []alignmentCandidate,
	) ([]FinderPattern, error) {
		if ctx.epoch.Load() != leaseEpoch {
			return nil, fmt.Errorf(
				"jabcode: GPU route context was released before the alignment position search")
		}
		return ctx.resident.SearchAlignmentPositions(width, height, apType, candidates)
	}
	detector.detachChannels = func() error {
		if ctx.epoch.Load() != leaseEpoch {
			return fmt.Errorf("jabcode: GPU route context was released before mask snapshot")
		}
		materialize, err := ctx.resident.snapshotChannels(detector.Ch)
		if err != nil {
			return err
		}
		detector.materializeChannels = materialize
		return nil
	}
	return detector
}

func finishGPUDetector(
	detector *PrimaryDetector,
	found FinderFamilySet,
	trace *DetectorTrace,
) (*PrimaryDetector, FinderFamilySet, error) {
	// Diagnostics render the balanced image itself, so a traced pass downloads
	// it here where a failure can still be reported. An ordinary located pass
	// does not: the caller holds the lease for its whole decode and asks for the
	// pixels at the one host stage that reads them, so a level that locates
	// finders but never reaches sampling costs nothing.
	if trace != nil && !detector.ensureBitmap() {
		if detector.materializeErr != nil {
			return nil, 0, detector.materializeErr
		}
		return nil, 0, fmt.Errorf("jabcode: materialize resident GPU balanced image")
	}
	// Diagnostics visualize every pass's channels, so a traced detector
	// expands its masks eagerly; a failed lazy expansion surfaces here
	// instead of as absent pixels later.
	if trace != nil && !detector.ensureChannels() {
		if detector.materializeChanErr != nil {
			return nil, 0, detector.materializeChanErr
		}
		return nil, 0, fmt.Errorf("jabcode: materialize resident GPU mask channels")
	}
	// A located success preserves its masks so the consumers that read mask
	// pixels - the docked traversal and the historical wire routes - still see
	// this pass's masks after a later pass overwrote the shared buffers. The
	// preservation is a device-side copy and the fetch is deferred to first
	// need, so a route that never reads a mask pixel pays no host traffic for
	// the guarantee.
	if found != 0 {
		if err := detector.detachLocatedChannels(); err != nil {
			return nil, 0, err
		}
	}
	return detector, found, nil
}

// Close waits for every registered session operation and in-flight route to
// finish, then releases the workspace. Automatic sessions cache it for
// another same-sized decode; borrowed-device sessions release their buffers
// and pipelines. The operation gate covers the window between a method's
// entry and its context acquisition, so no operation can straddle the
// release and touch a torn-down or reused workspace.
func (session *GPUDecodeSession) Close() error {
	if session == nil {
		return nil
	}
	done, started := session.startClose()
	if started {
		session.finishClose()
	}
	<-done
	return session.closeErr
}

// Retire returns an automatic session's successful result after transferring
// its workspace lease to a reaper. The reaper preserves Close's operation and
// context lifetime guarantees; a later automatic decode waits for that lease
// instead of racing reuse or falling back to the CPU. Borrowed sessions retain
// synchronous Close semantics because their caller controls the device.
func (session *GPUDecodeSession) Retire() error {
	if session == nil {
		return nil
	}
	if !session.retireAsync {
		return session.Close()
	}
	phaseprobe.Mark("session.retire.start")
	_, started := session.startClose()
	if !started {
		phaseprobe.Mark("session.retire.return")
		return nil
	}
	go func() {
		phaseprobe.Mark("session.retire.reaper.start")
		session.finishClose()
		phaseprobe.Mark("session.retire.reaper.end")
	}()
	phaseprobe.Mark("session.retire.return")
	return nil
}

// startClose atomically stops new operations and begins draining the context
// pool before an asynchronous caller can publish the result. It returns one
// completion channel for both synchronous Close and background retirement, so
// a later Close still joins an already-running reaper.
func (session *GPUDecodeSession) startClose() (<-chan struct{}, bool) {
	session.enterMu.Lock()
	if session.closeDone == nil {
		session.closeDone = make(chan struct{})
	}
	done := session.closeDone
	alreadyClosing := session.closing.Swap(true)
	if !alreadyClosing && session.workspace != nil {
		session.workspace.contexts.beginDrain()
	}
	session.enterMu.Unlock()
	if alreadyClosing {
		return done, false
	}
	return done, true
}

func (session *GPUDecodeSession) finishClose() {
	session.ops.Wait()
	session.releaseUnusedPrimaryLevels()
	replayErr := session.closeReplays()
	if session.workspace != nil {
		session.workspace.contexts.drain()
	}
	if session.release != nil {
		session.closeErr = session.release()
	}
	session.closeErr = errors.Join(replayErr, session.closeErr)
	close(session.closeDone)
}
