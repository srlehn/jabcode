package read

import (
	"fmt"
	"image"
	"math"
	"sync"
	"sync/atomic"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// Stream decodes one ordered, coherent frame sequence under a fixed per-frame
// work quota. Unlike the single-image Decode, which escalates
// through regions of interest until everything failed, a Stream frame spends at
// most one replay of a remembered hypothesis, one whole-frame scan, one queued
// scale attempt. If those leave a remembered primary unread and the host
// correction unspent, the stream checks the area around the remembered quad.
// The host spends one admission-gated payload correction with one alignment
// retry. In a coherent sequence the next frame is usually cheaper than
// searching this one harder. For the same reason its finder search, on
// the host and on the device, runs the raw binarization alone and leaves out
// the averaged, descreen and print retries Decode keeps for hard captures.
// Hypotheses the budget could not try carry over
// to the following frames in deterministic order, so a hard first lock
// (rotated, or small in the frame) is found across a few frames instead of
// inside one. The zero value is ready to use.
//
// A Stream is safe for concurrent use, and concurrent calls decode their
// frames in parallel. A frame is numbered when its call begins, so a caller
// that starts calls in capture order numbers frames in capture order; results
// can complete in any order. The search state frames carry across (the ring,
// the hypothesis queue, the route order and the evidence group) is shared
// under one lock, held only to read or write it, so a frame sees what frames
// completed before its read wrote. The stream's device session serves one
// device step at a time, the read of one level, and is free during a frame's
// host work. A frame that finds it held scans on the host instead of waiting,
// using cores the device's work leaves idle.
//
// Called one frame at a time, each frame's result is deterministic given the
// frames decoded before it: the ring and the hypothesis queue are pure
// functions of the sequence, and every attempt is deterministic. Concurrent
// calls give up that sequence determinism, since which frame reads which
// state, and which holds the device, depends on timing.
//
// Emission is per frame. DecodeMessage returns the payload currently on screen
// for every frame that yields one, and an error for a frame that does not,
// including a transition frame showing two codes at once, which never decodes.
// A frame that re-shows an already-returned code returns it again (cheaply,
// without a correction, when the frame's own evidence still confirms it), and a
// code that reappears later in the sequence is decoded afresh: the Stream never
// withholds a payload because it emitted those bytes before. Cross-frame
// deduplication, loop-occurrence identity and whole-message reassembly are the
// caller's responsibility, above this decoder. Frame order is the order calls
// begin, which the Stream neither reorders nor tags, so a caller correlates
// payloads to frames by the call that returned them.
type Stream struct {
	// mu guards every field after it but readOnGPU.
	mu            sync.Mutex
	capabilities  wire.Capabilities // zero selects every decoder compiled into this build
	forced        bool              // capabilities is an explicit internal oracle selection
	decodeRoute   DecodeRoute
	routeCursor   uint8         // next irreducible wire interpretation in deterministic order
	routeFailures uint8         // consecutive corrections spent on the selected route
	ring          []streamPrior // remembered hypotheses, most recent first
	pending       []streamHyp   // untried hypotheses carried across frames, FIFO
	group         evidenceGroup // fixed-anchor content evidence, separate from the search ring
	ownCorrecting int           // frames correcting their own observation the group also holds
	gen           uint64        // frames begun, monotonic: a frame's number
	enlargedGen   uint64        // generation that last spent the enlarged attempt, 0 for none
	epoch         uint64        // advanced by Reset; a frame begun before it no longer writes
	writes        uint64        // writes to the shared state, frames begun included
	work          streamWork    // work counters of the frame that completed last
	gpuSession    *detect.GPUDecodeSession
	gpuWidth      int
	gpuHeight     int
	gpuLevelCount int
	gpuPreparing  bool         // the session's level batches are being recorded ahead
	gpuHeld       bool         // a frame's device step holds gpuSession
	gpuFrame      *streamFrame // the frame whose image gpuSession holds
	gpuDetached   uint64       // advanced each time Close or Reset takes the session away
	readOnGPU     atomic.Bool  // the GPU read the message of the frame that completed last
}

// streamFrame is one call's own part of a frame: its number, the work it
// spends, and whether it offered its observation to the evidence group.
// Everything it shares with other frames it reads and writes under the
// stream's lock.
type streamFrame struct {
	s         *Stream
	gen       uint64
	epoch     uint64
	writes    uint64 // the stream's writes this frame made
	work      streamWork
	readOnGPU bool
	route     DecodeRoute
	banked    bool
	// ownCorrecting is set while the frame corrects its own observation
	// after banking it in the evidence group, counted in the stream's
	// ownCorrecting.
	ownCorrecting bool

	// The device session the frame's current device step holds, and the
	// detach count it took it at. base is the frame's image as the device
	// takes it, built at the first step; noGPU is set once the frame found no
	// device to read on.
	gpu         *detect.GPUDecodeSession
	gpuHeld     bool
	gpuDetached uint64
	base        *core.Bitmap
	noGPU       bool
	gpuErr      error

	// levels are the frame's scales, nil for a frame of one scale. dockedSide is the shorter
	// side of the canvas the frame's secondaries were read on where that was
	// not the primary's, 0 otherwise.
	levels     *pyramid
	dockedSide int

	// parts are the symbols that read of a docked code whose primary did and of
	// which some secondary did on no canvas.
	parts []SymbolPart

	// deviceAligned applies only while reusing the device's sampled quad. A
	// host locate can find different geometry that needs its own alignment.
	deviceAligned bool

	// undecoded is what a primary the frame sampled declared where no enabled
	// variant reads it, for the frame's error when nothing reads.
	undecoded undecoded
}

// noteUndecoded keeps what a current-family sample no route of the frame
// interpreted declared.
func (f *streamFrame) noteUndecoded(sample streamSample, capabilities wire.Capabilities) {
	f.undecoded.merge(undecodedPrimary(sample.matrix, sample.base, capabilities))
}

// provenSide is the scale to remember after a read on a canvas of shorter side
// side: the one that carried the whole code, secondaries included.
func (f *streamFrame) provenSide(side int) int {
	if f.dockedSide != 0 {
		return f.dockedSide
	}
	return side
}

// write runs fn on the stream's shared state under its lock and counts it. A
// frame begun before the last Reset writes nothing, so a stale frame cannot
// bring back state the caller discarded.
func (f *streamFrame) write(fn func(s *Stream)) {
	s := f.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.epoch != f.epoch {
		return
	}
	fn(s)
	s.writes++
	f.writes++
}

// streamSearch is the shared state a frame that panics restores.
type streamSearch struct {
	routeCursor   uint8
	routeFailures uint8
	ring          []streamPrior
	pending       []streamHyp
	group         evidenceGroup
	gen           uint64
	enlargedGen   uint64
	work          streamWork
	writes        uint64
	epoch         uint64
}

func (s *Stream) saveSearch() streamSearch {
	s.mu.Lock()
	defer s.mu.Unlock()
	return streamSearch{
		routeCursor: s.routeCursor, routeFailures: s.routeFailures,
		ring: s.ring, pending: s.pending, group: s.group,
		gen: s.gen, enlargedGen: s.enlargedGen, work: s.work, writes: s.writes,
		epoch: s.epoch,
	}
}

// restoreSearch puts back the state from before frame f, when f made every
// write since. Another frame's writes since then stand, f's partial ones with
// them: each write leaves the state consistent on its own. A Reset since the
// snapshot, even one before f began, leaves the state as the Reset made it:
// the snapshot belongs to the discarded sequence.
func (s *Stream) restoreSearch(before streamSearch, f *streamFrame) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.writes-before.writes != f.writes || s.epoch != before.epoch || f.epoch != before.epoch {
		return
	}
	s.routeCursor, s.routeFailures = before.routeCursor, before.routeFailures
	s.ring, s.pending, s.group = before.ring, before.pending, before.group
	s.gen, s.enlargedGen, s.work = before.gen, before.enlargedGen, before.work
}

// streamPrior is a remembered hypothesis: the level scale that read (or
// credibly located) a symbol, plus - when a locate published it - the finder
// geometry in frame coordinates and the frame size it was located on. A
// located quad enables the direct seeded replay; the scale alone still steers
// the scan.
type streamPrior struct {
	side int     // the pyramid level's shorter side
	f    finding // frame-coordinate geometry when located (payload stripped)
	src  image.Point
}

// streamHyp is one untried read hypothesis: a pyramid scale, or the enlarged
// detection scale when a single-scale frame is too small for a finder
// cross-check at its native pixels.
type streamHyp struct {
	side     int
	enlarged bool // sample a Catmull-Rom enlargement of the frame, not a native level
}

type streamObservation struct {
	optionalStreamObservation
	symbols []core.DecodedSymbol
	primary *decode.PrimaryObservation
	route   streamRoute
}

type streamRoute struct {
	family  detect.FinderFamily
	variant wire.Variant
}

type streamSample struct {
	matrix *core.Bitmap
	base   core.DecodedSymbol
}

// preparedFrame owns the balanced pixels and lazily materialized detector
// channels for one Stream hypothesis. Keeping both behind one frame seam lets
// observation, correction and a future resident backend share preparation.
type preparedFrame struct {
	bitmap        *core.Bitmap
	channels      [3]*core.Bitmap
	channelsReady bool
}

func newPreparedFrame(bitmap *core.Bitmap) *preparedFrame {
	detect.BalanceRGB(bitmap)
	return &preparedFrame{bitmap: bitmap}
}

func (frame *preparedFrame) detectorChannels() [3]*core.Bitmap {
	if !frame.channelsReady {
		frame.channels = detect.BinarizerRGB(frame.bitmap, nil)
		frame.channelsReady = true
	}
	return frame.channels
}

// masks is the frame's channels as the docked walk takes them, built only when
// a secondary's corner does not show in the colours.
func (frame *preparedFrame) masks() ([3]*core.Bitmap, bool) {
	return frame.detectorChannels(), true
}

// streamWork counts the work one frame actually spent. The scheduler's
// budget is a testable contract: every scheduler counter has a hard per-frame
// cap, and the exhaustive ladder's regions of interest never run. A device batch is bounded by its own
// fixed graph instead: its quad alternatives, alignment retry and corrections
// share one replay, so a batch that reads nothing leaves correctionChains
// alone and one that reads counts as a single correction, which ends the frame.
// A replay counts once however many submissions its parts take.
type streamWork struct {
	levelsBuilt         int // pyramid levels materialized
	replayAttempts      int // remembered-hypothesis replays (cap 1)
	frameScans          int // fresh whole-frame scans (cap 1)
	queuedScaleAttempts int // carried-queue scale attempts (cap 1)
	enlargedAttempts    int // enlarged single-scale attempts (cap 1)
	alignmentRetries    int // host alignment-pattern resamples after a failed correction (cap 1)
	correctionChains    int // payload corrections spent, a reading batch as one (cap 1)
	deviceReplays       int // level batches replayed on the device (cap 2 a scan)
	deviceDocked        int // docked primaries a batch corrected whose code stayed incomplete there (cap 1)
	secondaryReads      int // docked symbols the host tried, for every device attempt it walked; each may correct twice
}

const (
	streamRingCap    = 3  // remembered hypotheses kept
	streamPendingCap = 16 // carried hypotheses kept
)

// LastReadOnGPU reports whether the GPU read the message of the frame that
// completed last.
func (s *Stream) LastReadOnGPU() bool { return s.readOnGPU.Load() }

// NewStreamOnly returns an empty stream restricted to variant for internal
// oracle tests. The zero Stream uses every decoder compiled into this build.
func NewStreamOnly(variant wire.Variant) *Stream {
	return &Stream{capabilities: variant.Mask(), forced: true}
}

// Reset discards every retained hypothesis and evidence group. An
// oracle-restricted stream keeps its selected capability; an ordinary stream
// returns to the same state as its zero value. Frames still in flight finish
// but write nothing back.
func (s *Stream) Reset() {
	s.mu.Lock()
	session := s.resetLocked()
	s.mu.Unlock()
	if session != nil {
		_ = session.Close()
	}
}

func (s *Stream) resetLocked() *detect.GPUDecodeSession {
	session := s.detachGPULocked()
	if !s.forced {
		s.capabilities = 0
	}
	s.routeCursor, s.routeFailures = 0, 0
	s.ring, s.pending, s.group, s.ownCorrecting = nil, nil, evidenceGroup{}, 0
	s.gen, s.enlargedGen, s.work = 0, 0, streamWork{}
	s.epoch++
	s.readOnGPU.Store(false)
	return session
}

// Close releases the optional resident GPU workspace. The zero Stream remains
// usable after Close and will reopen a session when a later frame qualifies.
// A frame holding the session when Close takes it finishes on what its device
// reads already returned, and closes whatever session it then holds.
func (s *Stream) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	session := s.detachGPULocked()
	s.mu.Unlock()
	if session == nil {
		return nil
	}
	return session.Close()
}

// detachGPULocked takes the session away from the stream for the caller to
// close, and frees the device for the next frame.
func (s *Stream) detachGPULocked() *detect.GPUDecodeSession {
	session := s.gpuSession
	s.gpuSession = nil
	s.gpuWidth, s.gpuHeight, s.gpuLevelCount = 0, 0, 0
	s.gpuPreparing, s.gpuHeld, s.gpuFrame = false, false, nil
	s.gpuDetached++
	return session
}

// prepareGPULevels records, off the frames' path, every level batch the
// stream's device reads can ask for, so a frame that loses its lock and
// rescans other levels pays only for their device work. The keys match
// readDevice's. It stops at the first error, which is how it ends once the
// session closes; whatever it did not record, a frame records on demand.
func prepareGPULevels(session *detect.GPUDecodeSession, levels int,
	capabilities wire.Capabilities, wanted detect.FinderFamilySet) {
	current, currentCount := currentObservationVariants(capabilities)
	historical, historicalCount := historicalObservationVariants(capabilities)
	go func() {
		for level := range levels {
			if wanted.Has(detect.FinderFamilyCurrent) && session.PrepareLevelReplay(
				level, current[:currentCount], nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect,
			) != nil {
				return
			}
		}
		if !wanted.Has(detect.FinderFamilyBSI) || historicalCount == 0 {
			return
		}
		for level := range levels {
			if session.PrepareLevelReplay(
				level, nil, historical[:historicalCount], detect.FinderFamilyBSI.Mask(), detect.IntensiveDetect,
			) != nil {
				return
			}
		}
	}()
}

// deviceRead reads one level of the frame on the device, or reports false
// when the frame reads on the host only. The device is held for this step
// alone: the step's results are copies, so the seeded host read after it
// leaves the device to the stream's other frames.
func (f *streamFrame) deviceRead(img image.Image, p *pyramid, hyp streamHyp,
	wanted detect.FinderFamilySet, capabilities wire.Capabilities) (streamDeviceRead, bool) {
	if hyp.enlarged {
		return streamDeviceRead{}, false
	}
	// Deferred before the take: a hold that a panic in taking it, converting
	// the frame or opening a session, left set would keep every later frame
	// of the stream off the device.
	defer f.releaseGPU(capabilities, wanted)
	session := f.takeGPU(img, p)
	if session == nil {
		return streamDeviceRead{}, false
	}
	return f.readDevice(session, streamGPULevel(p, hyp.side), wanted, capabilities), true
}

// takeGPU gives the frame the stream's device session holding img, or nil:
// without a device, with the routes switched off, or while another frame's
// step holds it. That frame scans on the host meanwhile rather than waiting,
// so the cores the device's work leaves free keep reading; holding the device
// per step rather than per frame keeps a frame from finding it held during
// another frame's host work. The next step of the frame tries the device
// again. A frame begun before the last Reset finishes on the host: the
// session it would open or replace belongs to the new sequence.
func (f *streamFrame) takeGPU(img image.Image, p *pyramid) *detect.GPUDecodeSession {
	if f.noGPU || f.route == DecodeCPU {
		return nil
	}
	levels := 1
	if p != nil {
		levels = p.count()
	}
	s := f.s
	s.mu.Lock()
	if s.epoch != f.epoch {
		s.mu.Unlock()
		f.noGPU = true
		f.noteGPUReplayError(errStreamReset)
		return nil
	}
	if s.gpuHeld {
		s.mu.Unlock()
		f.noteGPUReplayError(errStreamGPUBusy)
		return nil
	}
	// A live session is refreshed rather than reacquired, so the acquisition
	// switch would never be consulted again once a stream had one. Checking it
	// here instead makes the switch take effect on the next frame, which is the
	// only point a stream can change route without discarding coherence.
	if detect.GPURoutesDisabled() {
		session := s.detachGPULocked()
		s.mu.Unlock()
		if session != nil {
			_ = session.Close()
		}
		f.noGPU = true
		f.noteGPUReplayError(errStreamGPUDisabled)
		return nil
	}
	s.gpuHeld = true
	session, holder := s.gpuSession, s.gpuFrame
	width, height, count := s.gpuWidth, s.gpuHeight, s.gpuLevelCount
	f.gpuHeld, f.gpuDetached = true, s.gpuDetached
	s.mu.Unlock()

	if session != nil && holder == f && session.Resume() {
		f.gpu = session
		return session
	}
	if f.base == nil {
		f.base = core.BitmapFromImage(nrgbaBase(img))
	}
	base := f.base
	if session != nil && width == base.Width && height == base.Height && count == levels &&
		session.ReplaceBase(base) == nil {
		f.gpu = session
	} else {
		if session != nil {
			// The old session holds the workspace lease and, in the browser,
			// its own pyramid; acquiring the new one before releasing them
			// would wait on this stream.
			_ = session.Close()
		}
		open := detect.NewAutomaticGPUDecodeSession
		if f.route == DecodeGPU {
			open = detect.NewRequiredGPUDecodeSession
		}
		if fresh, err := open(base, levels); err == nil {
			f.gpu = fresh
		} else {
			f.noteGPUReplayError(err)
		}
	}
	s.mu.Lock()
	if s.gpuDetached == f.gpuDetached {
		if f.gpu != session {
			s.gpuSession = f.gpu
			s.gpuWidth, s.gpuHeight, s.gpuLevelCount = 0, 0, 0
			s.gpuPreparing = false
			if f.gpu != nil {
				s.gpuWidth, s.gpuHeight, s.gpuLevelCount = base.Width, base.Height, levels
			}
		}
		s.gpuFrame = f
		if f.gpu == nil {
			s.gpuHeld, s.gpuFrame = false, nil
		}
	}
	s.mu.Unlock()
	if f.gpu == nil {
		f.gpuHeld, f.noGPU = false, true
	}
	return f.gpu
}

// releaseGPU hands the step's session back to the stream. The stream keeps
// it but lets another read take the workspace while it is parked; the next
// step's Resume or ReplaceBase finds out which happened. Once a frame has
// replayed on the device its kernels are compiled, and the levels it did not
// read are recorded ahead, once per session. The session is parked before
// the next step can take it, which parking would otherwise mark idle while
// that step reads on it. A session Close or Reset took away meanwhile is the
// frame's to close.
func (f *streamFrame) releaseGPU(capabilities wire.Capabilities, wanted detect.FinderFamilySet) {
	if !f.gpuHeld {
		return
	}
	f.gpuHeld = false
	s := f.s
	session := f.gpu
	f.gpu = nil
	s.mu.Lock()
	detached := s.gpuDetached != f.gpuDetached
	// A take that panicked holds no session yet.
	prepare := session != nil && !detached && !s.gpuPreparing && f.work.deviceReplays > 0
	if prepare {
		s.gpuPreparing = true
	}
	levels := s.gpuLevelCount
	s.mu.Unlock()
	if detached {
		_ = session.Close()
		return
	}
	if prepare {
		prepareGPULevels(session, levels, capabilities, wanted)
	}
	if session != nil {
		session.Park()
	}
	s.mu.Lock()
	if s.gpuDetached == f.gpuDetached {
		s.gpuHeld = false
	}
	s.mu.Unlock()
}

// capabilitySet and the route methods after it read or write the shared
// state; their callers hold s.mu.
func (s *Stream) capabilitySet() wire.Capabilities {
	compiled := compiledCapabilities()
	if s.forced {
		return s.capabilities & compiled
	}
	return compiled
}

func streamRoutes(capabilities wire.Capabilities) ([4]streamRoute, int) {
	var routes [4]streamRoute
	n := 0
	current, currentCount := currentObservationVariants(capabilities)
	for _, variant := range current[:currentCount] {
		routes[n] = streamRoute{family: detect.FinderFamilyCurrent, variant: variant}
		n++
	}
	historical, historicalCount := historicalObservationVariants(capabilities)
	for _, variant := range historical[:historicalCount] {
		routes[n] = streamRoute{family: detect.FinderFamilyBSI, variant: variant}
		n++
	}
	return routes, n
}

// orderedRoutes reads the route order the frames share.
func (f *streamFrame) orderedRoutes(capabilities wire.Capabilities) ([4]streamRoute, int) {
	f.s.mu.Lock()
	defer f.s.mu.Unlock()
	return f.s.orderedRoutes(capabilities)
}

func (s *Stream) orderedRoutes(capabilities wire.Capabilities) ([4]streamRoute, int) {
	routes, n := streamRoutes(capabilities)
	if n < 2 {
		return routes, n
	}
	start := int(s.routeCursor) % n
	var ordered [4]streamRoute
	for i := range n {
		ordered[i] = routes[(start+i)%n]
	}
	return ordered, n
}

func (s *Stream) selectRoute(capabilities wire.Capabilities, selected streamRoute) {
	routes, n := streamRoutes(capabilities)
	for i, route := range routes[:n] {
		if route == selected {
			s.routeCursor = uint8(i)
			s.routeFailures = 0
			return
		}
	}
}

func (s *Stream) failRoute(capabilities wire.Capabilities, attempted streamRoute) {
	// ISO-base observations are the only routes with a defined cross-frame
	// evidence model. Keep that route for one additional correction when its
	// first failed frame established a real group, so the next complementary
	// frame can exercise the two-frame fusion gate. A second failure advances
	// to the next compiled interpretation instead of starving it indefinitely.
	if attempted.variant.UsesISO23634Base() && s.routeFailures == 0 && len(s.group.snaps) > 0 {
		s.routeFailures = 1
		return
	}
	s.routeFailures = 0
	s.advanceRoute(capabilities, attempted)
}

func (s *Stream) advanceRoute(capabilities wire.Capabilities, attempted streamRoute) {
	routes, n := streamRoutes(capabilities)
	if n == 0 {
		s.routeCursor = 0
		return
	}
	for i, route := range routes[:n] {
		if route == attempted {
			s.routeCursor = uint8((i + 1) % n)
			return
		}
	}
	s.routeCursor = 0
}

func streamFinderFamilies(capabilities wire.Capabilities) detect.FinderFamilySet {
	var wanted detect.FinderFamilySet
	routes, n := streamRoutes(capabilities)
	for _, route := range routes[:n] {
		wanted |= route.family.Mask()
	}
	return wanted
}

// Decode reads one frame within the per-frame quota. On success the winning
// hypothesis moves to the ring's front; on failure the ring is kept - a
// single blurred or occluded frame should not throw away a working lock -
// and the frame's unspent hypotheses wait in the queue for the next frame.
func (s *Stream) Decode(img image.Image) ([]byte, error) {
	message, err := s.DecodeMessage(img)
	return messageTransmission(message), err
}

// DecodeMessage reads one frame and returns paired raw data and reader
// transmission from the winning correction. Where a docked code reads in part the
// error is a *PartialError.
func (s *Stream) DecodeMessage(img image.Image) (*Message, error) {
	return recoverStreamDecodeMessage(s, img)
}

func recoverStreamDecodeMessage(s *Stream, img image.Image) (message *Message, err error) {
	f := &streamFrame{s: s}
	before := s.saveSearch()
	defer func() {
		if recover() != nil {
			s.restoreSearch(before, f)
			message = nil
			err = errInvalidImage
		}
	}()
	message, err = f.decodeMessage(img)
	if err != nil && f.parts != nil {
		err = &PartialError{Parts: f.parts}
	}
	return message, err
}

// begin numbers the frame and returns the capabilities it reads with.
func (f *streamFrame) begin() wire.Capabilities {
	s := f.s
	s.mu.Lock()
	defer s.mu.Unlock()
	s.gen++
	s.writes++
	f.gen, f.epoch, f.writes = s.gen, s.epoch, 1
	f.route = s.decodeRoute
	return s.capabilitySet()
}

// finish publishes the frame's work and route as the last completed frame's.
func (f *streamFrame) finish() {
	s := f.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.epoch != f.epoch {
		return
	}
	s.work = f.work
	s.readOnGPU.Store(f.readOnGPU)
}

func (f *streamFrame) decodeMessage(img image.Image) (*Message, error) {
	if err := validateImage(img); err != nil {
		return nil, err
	}
	capabilities := f.begin()
	defer f.finish()
	requiredGPU := f.route == DecodeGPU
	wantedFinders := streamFinderFamilies(capabilities)
	if wantedFinders == 0 {
		return nil, errDecodeFailed
	}

	p := newPyramid(img)
	f.work.levelsBuilt = 1
	if p != nil {
		f.work.levelsBuilt = p.count()
	}
	b := img.Bounds()
	src := image.Pt(b.Dx(), b.Dy())

	type canvasKey struct {
		side int
	}
	tried := map[canvasKey]bool{}
	keyOf := func(hyp streamHyp) canvasKey {
		lb := hypothesisBounds(src, p, hyp)
		return canvasKey{min(lb.Dx(), lb.Dy())}
	}

	// canvas returns the host's prepared balanced bitmap for one hypothesis,
	// built on first use: a level the device reads to a verdict never needs
	// it. scan runs the full locate-and-read on the hypothesis, banking
	// winning geometry in frame coordinates so the next frame can seed from it
	// directly. Locate-only geometry stays out of the ring: promoting an
	// unproven quad over a working lock misdirects the replay (cross-frame
	// evidence banking is the accumulation step's separate store).
	canvas := func(hyp streamHyp) func() *preparedFrame {
		var frame *preparedFrame
		return func() *preparedFrame {
			if frame == nil {
				var lvl image.Image
				if hyp.enlarged {
					lvl = detect.UpscaleNRGBA(nrgbaBase(img), enlargeFactor)
				} else {
					lvl = nearestLevelImage(img, p, hyp.side)
				}
				frame = newPreparedFrame(core.BitmapFromImage(lvl))
			}
			return frame
		}
	}
	f.levels = p
	scan := func(hyp streamHyp, frame func() *preparedFrame) (*Message, bool) {
		lb := hypothesisBounds(src, p, hyp)
		key := keyOf(hyp)
		if tried[key] {
			return nil, false
		}
		tried[key] = true
		toFrame := func(found *finding) {
			found.scale(float64(src.X)/float64(lb.Dx()), float64(src.Y)/float64(lb.Dy()))
		}
		wanted := wantedFinders
		f.deviceAligned = false
		if read, ok := f.deviceRead(img, p, hyp, wanted, capabilities); ok {
			if read.data != nil {
				f.readOnGPU = true
				f.work.correctionChains++
				rf := read.f
				toFrame(&rf)
				rf.payload = nil
				f.write(func(s *Stream) {
					s.selectDeviceRoute(capabilities, read.f.family, read.data.Variant)
					// The group's evidence predates a read that needed none of it.
					s.group = evidenceGroup{}
					s.remember(streamPrior{side: key.side, f: rf, src: src})
				})
				return read.data, true
			}
			if read.docked != nil {
				// The device corrected this primary, perhaps only by its own
				// alignment retry, which the host's seeded read would not
				// repeat. It stands, with the secondaries that read on the
				// device's canvas, and only the missing ones are read on.
				f.work.correctionChains++
				f.work.deviceDocked++
				var data *Message
				var ok bool
				if requiredGPU {
					f.parts = read.docked.parts()
				} else {
					data, ok = f.finishDocked(frame, image.Pt(lb.Dx(), lb.Dy()), read.docked, false)
				}
				if !ok && f.parts == nil {
					return nil, false
				}
				rf := read.f
				toFrame(&rf)
				f.write(func(s *Stream) {
					s.selectDeviceRoute(capabilities, read.f.family, read.docked.nodes[0].symbol.WireVariant)
					s.group = evidenceGroup{}
					s.remember(streamPrior{side: f.provenSide(key.side), f: rf, src: src})
				})
				return data, ok
			}
			switch {
			case requiredGPU:
				return nil, false
			case read.sampled:
				before := f.work.correctionChains
				data, rf, ok := f.readSeeded(frame(), read, toFrame, src, capabilities)
				if ok || f.parts != nil {
					rf.payload = nil
					f.remember(streamPrior{side: f.provenSide(key.side), f: rf, src: src})
					return data, ok
				}
				// A seeded read that reached a correction has answered for the
				// frame. One that could not sample or admit the batch's quad
				// leaves the host's own locate.
				if f.work.correctionChains > before {
					return nil, false
				}
			case read.unjudged == 0:
				return nil, false
			default:
				wanted = read.unjudged
			}
		}
		if requiredGPU {
			return nil, false
		}
		// A batch that failed on the device spent no host correction, so a
		// host locate that finds nothing leaves the frame its other scans.
		var rf finding
		host := frame()
		observed := f.observePreparedFrame(host, &rf, capabilities, wanted)
		if observed == nil {
			return nil, false
		}
		if rf.located {
			toFrame(&rf)
		}
		data, ok := f.finishStreamObservation(host, observed, rf, src, capabilities)
		// An enlarged lock is not remembered: the ring replays on native-scale
		// levels, so a quad in enlarged coordinates has no canvas to seed from,
		// and the enlargement itself is the cost a replay would still pay. A
		// small frame re-earns the enlarged attempt through the carried
		// hypothesis on a later frame.
		if (ok || f.parts != nil) && rf.located && !hyp.enlarged {
			rf.payload = nil
			f.remember(streamPrior{side: f.provenSide(key.side), f: rf, src: src})
		}
		return data, ok
	}
	attempt := func(hyp streamHyp) (*Message, bool) {
		return scan(hyp, canvas(hyp))
	}

	// Replay the most recent remembered hypothesis: a located quad seeds the
	// sample directly first (no finder search; the strict validity pre-check
	// is the cheap miss), and on a seed miss the same replay slot spends one
	// re-locating scan on the SAME prepared canvas - the finder search is
	// what survives hand-held drift the stale quad cannot. A miss keeps the
	// entry: geometry decays on repeated disagreement, not on one bad frame.
	r, havePrior := f.latestPrior()
	var recoveryCanvas func() *preparedFrame
	if havePrior {
		f.work.replayAttempts++
		hyp := streamHyp{side: r.side}
		frame := canvas(hyp)
		if !requiredGPU && r.f.located && r.src == src {
			if r.f.family == detect.FinderFamilyCurrent {
				recoveryCanvas = frame
			}
			if data, ok := f.replayQuad(frame(), hypothesisBounds(src, p, hyp), r, capabilities); ok {
				return data, nil
			}
			if f.work.correctionChains >= 1 {
				return nil, f.undecoded.err()
			}
		}
		if data, ok := scan(hyp, frame); ok {
			return data, nil
		}
		if f.gpuErr != nil && requiredGPU {
			return nil, f.gpuErr
		}
		if f.work.correctionChains >= 1 {
			return nil, f.undecoded.err()
		}
	}

	// One fresh whole-frame scan at the coarsest scale (deduplicated against
	// the replay when that already was the coarse one).
	f.work.frameScans++
	if data, ok := attempt(streamHyp{side: coarsestSide(p, min(src.X, src.Y))}); ok {
		return data, nil
	}
	if f.gpuErr != nil && requiredGPU {
		return nil, f.gpuErr
	}
	if f.work.correctionChains >= 1 {
		return nil, f.undecoded.err()
	}

	// One probe-selected rotated (or finer-level) attempt: carried
	// hypotheses first, then a fresh probe of the coarse level. Whatever the
	// budget cannot try now waits for the following frames. Concurrent frames
	// take different carried hypotheses, so they search side by side.
	scanned := func(hyp streamHyp) bool { return tried[keyOf(hyp)] || requiredGPU && hyp.enlarged }
	if hyp, ok := f.nextPending(p, min(src.X, src.Y), scanned); ok {
		if hyp.enlarged {
			f.work.enlargedAttempts++
		} else {
			f.work.queuedScaleAttempts++
		}
		if data, ok := attempt(hyp); ok {
			return data, nil
		}
	}

	if f.gpuErr != nil && requiredGPU {
		return nil, f.gpuErr
	}
	if recoveryCanvas != nil && f.work.correctionChains == 0 {
		if data, ok := f.relocateNearPrior(recoveryCanvas(), r, src, capabilities); ok {
			return data, nil
		}
	}
	return nil, f.undecoded.err()
}

// relocateNearPrior excludes unrelated finders when hand drift invalidates a
// remembered quad. Docked symbols still read from the full level after the
// primary has been located.
func (f *streamFrame) relocateNearPrior(frame *preparedFrame, prior streamPrior, src image.Point,
	capabilities wire.Capabilities) (*Message, bool) {
	bm := frame.bitmap
	sx, sy := float64(bm.Width)/float64(src.X), float64(bm.Height)/float64(src.Y)
	quad := prior.f
	quad.scale(sx, sy)
	x0, y0, x1, y1 := quad.quad[0].X, quad.quad[0].Y, quad.quad[0].X, quad.quad[0].Y
	for _, pt := range quad.quad[1:] {
		x0, y0 = min(x0, pt.X), min(y0, pt.Y)
		x1, y1 = max(x1, pt.X), max(y1, pt.Y)
	}
	marginX, marginY := (x1-x0)/4, (y1-y0)/4
	bounds := image.Rect(0, 0, bm.Width, bm.Height)
	region := image.Rect(int(math.Floor(x0-marginX)), int(math.Floor(y0-marginY)),
		int(math.Ceil(x1+marginX)), int(math.Ceil(y1+marginY))).Intersect(bounds)
	if region.Empty() || region.Eq(bounds) {
		return nil, false
	}
	crop := detect.CropImage(bm.NRGBA(), region)
	var rf finding
	observed := f.observePreparedFrame(newPreparedFrame(core.BitmapFromImage(crop)), &rf,
		capabilities, prior.f.family.Mask())
	if observed == nil {
		return nil, false
	}
	rf.toImage(region.Min)
	observed.symbols[0].PatternPositions = rf.quad
	rf.scale(1/sx, 1/sy)
	data, ok := f.finishStreamObservation(frame, observed, rf, src, capabilities)
	if ok || f.parts != nil {
		rf.payload = nil
		f.remember(streamPrior{side: f.provenSide(prior.side), f: rf, src: src})
	}
	return data, ok
}

// streamDeviceRead is what one batched device read of a level answers for a
// stream frame, with every quad in that level's coordinates.
type streamDeviceRead struct {
	data       *Message
	f          finding // the decoded quad
	attempt    detect.PrimaryBatchAttempt
	family     detect.FinderFamily
	sampled    bool                   // attempt is a symbol the device sampled and could not read
	docked     *dockedTree            // a primary the device corrected, with those of its secondaries that read
	unjudged   detect.FinderFamilySet // wanted families the device gave no verdict on
	deviceOnly bool
}

// readDevice reads one retained level on the replayed device batch: locate,
// sampling, metadata and correction in one replay, whose parts are submitted
// as its batch status asks for them, each with its result download. The
// current family goes first and the historical families run in their own
// batch only on a level where the current one located nothing, as an ordinary
// read runs them only after the current pyramid fails: their lane and
// recursive secondary queue would otherwise be paid by every frame. A family
// the batch did not weigh is left unjudged for the host canvas to read.
func (f *streamFrame) readDevice(session *detect.GPUDecodeSession, level int,
	wanted detect.FinderFamilySet, capabilities wire.Capabilities) (read streamDeviceRead) {
	read.unjudged = wanted
	read.deviceOnly = f.route == DecodeGPU
	if wanted.Has(detect.FinderFamilyCurrent) {
		current, count := currentObservationVariants(capabilities)
		d, batch, _, err := session.ReplayLevelBatch(
			level, current[:count], nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect,
		)
		if err == nil {
			f.work.deviceReplays++
		}
		f.noteGPUReplayError(err)
		if err != nil || d == nil {
			return read
		}
		if read.readCurrentBatch(d, batch, capabilities, &f.work) &&
			(!read.deviceOnly || read.data != nil || read.docked != nil) {
			return read
		}
	}
	if !wanted.Has(detect.FinderFamilyBSI) {
		return read
	}
	historical, count := historicalObservationVariants(capabilities)
	d, batch, _, err := session.ReplayLevelBatch(
		level, nil, historical[:count], detect.FinderFamilyBSI.Mask(), detect.IntensiveDetect,
	)
	if err != nil || d == nil {
		f.noteGPUReplayError(err)
		return read
	}
	f.work.deviceReplays++
	docked := dockedBatch{deviceOnly: read.deviceOnly}
	data, _, _, tried := decodeGPUSecondFamilyBatch(d, batch, wanted, &read.f, capabilities, &docked)
	f.work.secondaryReads += docked.tried
	if tried {
		read.settle(data, &docked, batch.Second.Attempts, detect.FinderFamilyBSI, batch.Second.Weighed)
	}
	return read
}

func (f *streamFrame) noteGPUReplayError(err error) {
	if err != nil && f.route == DecodeGPU {
		f.gpuErr = fmt.Errorf("%w: %w", ErrGPUUnavailable, err)
	}
}

// readCurrentBatch reports whether the level can stop before the historical
// batch. A corrected primary can finish or preserve a partial even with
// incomplete scan coverage. Without a usable read, the host locates again.
func (read *streamDeviceRead) readCurrentBatch(
	d *detect.PrimaryDetector, batch detect.PrimaryBatch, capabilities wire.Capabilities, work *streamWork,
) (stop bool) {
	docked := dockedBatch{deviceOnly: read.deviceOnly}
	data, _, _, _ := decodeGPUPrimaryBatchTraced(
		d, batch.Attempts, batch.Weighed, &read.f, capabilities, detect.FinderFamilyCurrent, nil, &docked,
	)
	work.secondaryReads += docked.tried
	return read.settle(data, &docked, batch.Attempts, detect.FinderFamilyCurrent, batch.Weighed)
}

// settle keeps decoded results independently of search coverage. An unweighed
// batch without an agreed read leaves the family's locate to the host.
func (read *streamDeviceRead) settle(
	data *Message, docked *dockedBatch, attempts []detect.PrimaryBatchAttempt, family detect.FinderFamily, weighed bool,
) (stop bool) {
	if data != nil {
		read.data, read.unjudged = data, 0
		return true
	}
	// Candidates that contradict each other, as whole messages or in a docked
	// symbol, leave nothing to go on with: picking one would let the order of
	// the batch's slots decide what the frame shows.
	merged, agreed := mergeDockedAttempts(docked.incomplete)
	if docked.contradicted || len(docked.incomplete) > 0 && !agreed {
		if weighed {
			read.unjudged = 0
		}
		return true
	}
	if agreed {
		read.f.locateFromBatch(merged.attempt, family)
		if merged.tree.complete() {
			// What one attempt missed another read, so the batch gave the whole
			// message, as a single complete attempt would have.
			if data, ok := merged.tree.message(); ok {
				read.data, read.unjudged = data, 0
				return true
			}
		}
		read.docked = merged.tree
	}
	if !weighed {
		return true
	}
	read.unjudged &^= family.Mask()
	read.keepSampled(attempts, family)
	return read.docked != nil || read.sampled
}

// keepSampled retains the symbol the host's seeded read starts from, unless an
// earlier family already gave one: the first whose primary the device corrected,
// or else the first it sampled.
func (read *streamDeviceRead) keepSampled(attempts []detect.PrimaryBatchAttempt, family detect.FinderFamily) {
	if read.sampled {
		return
	}
	for _, attempt := range attempts {
		if attempt.AlignmentRetry || attempt.Side.X <= 0 || attempt.Side.Y <= 0 ||
			read.sampled && !attempt.Result.PayloadOK {
			continue
		}
		read.attempt, read.family, read.sampled = attempt, family, true
		if attempt.Result.PayloadOK {
			return
		}
	}
}

// selectDeviceRoute makes the family the device read the stream's first
// route. The message names the variant it parsed under, which can be the
// narrower one an observation route normalizes to, so the family's first
// route stands in where no route carries that variant. Its caller holds s.mu.
func (s *Stream) selectDeviceRoute(capabilities wire.Capabilities, family detect.FinderFamily, variant wire.Variant) {
	routes, n := streamRoutes(capabilities)
	selected, found := streamRoute{}, false
	for _, route := range routes[:n] {
		if route.family != family {
			continue
		}
		if !found || route.variant == variant {
			selected, found = route, true
		}
		if route.variant == variant {
			break
		}
	}
	if found {
		s.selectRoute(capabilities, selected)
	}
}

// readSeeded is the host's seeded read of a symbol a device batch sampled and
// could not read: the batch's finder quad and print regime over the host's
// own canvas, sampled by the host with its side-size walk and channel
// offsets, then the frame's correction and the evidence group. It is the
// stream's form of the CPU seeded route an ordinary read takes after a failed
// batch, a different sampler and corrector rather than the batch again.
func (f *streamFrame) readSeeded(frame *preparedFrame, read streamDeviceRead,
	toFrame func(*finding), src image.Point,
	capabilities wire.Capabilities) (*Message, finding, bool) {
	family := read.family
	f.deviceAligned = family == detect.FinderFamilyCurrent && !read.unjudged.Has(family)
	defer func() { f.deviceAligned = false }()
	d := &detect.PrimaryDetector{BM: frame.bitmap, Mode: detect.IntensiveDetect}
	d.PublishPrimaryBatchAttempt(read.attempt, family)
	var rf finding
	var sample streamSample
	sampled := false
	routes, n := f.orderedRoutes(capabilities)
	for _, route := range routes[:n] {
		if route.family != family {
			continue
		}
		if !sampled {
			sampled = true
			matrix, stage := sampleLocatedPrimaryTraced(d, family, &sample.base, &rf, nil)
			if stage != readSampled {
				return nil, rf, false
			}
			sample.matrix = matrix
		}
		var observed streamObservation
		if observeStreamRoute(sample, route, capabilities, &observed) {
			toFrame(&rf)
			data, ok := f.finishStreamObservation(frame, &observed, rf, src, capabilities)
			return data, rf, ok
		}
	}
	if sampled && family == detect.FinderFamilyCurrent {
		f.noteUndecoded(sample, capabilities)
	}
	return nil, rf, false
}

// observePreparedFrame runs one integrated finder traversal on a prepared,
// balanced canvas. Each quad a physical family publishes is sampled once; the
// shared sample is then offered to applicable wire interpretations in the
// stream's deterministic route order until one is plausible enough to spend
// the frame's correction slot.
//
// A quad the row walk located is sampled before any other scan direction is
// walked, and the directions run only when no interpretation admits that
// sample. A stray corner in the rows' quad, which the sampler's consensus
// replaces, then does not hand the frame to a later direction's quad.
func (f *streamFrame) observePreparedFrame(frame *preparedFrame, rf *finding, capabilities wire.Capabilities,
	wantedFinders detect.FinderFamilySet) *streamObservation {
	ch := frame.detectorChannels()
	d := &detect.PrimaryDetector{BM: frame.bitmap, Ch: ch, Mode: detect.IntensiveDetect,
		DeferDirections: true, RawPassOnly: true}
	found := d.LocateFinderFamilies(wantedFinders)
	if observed := f.observeLocatedDetector(frame.bitmap, d, found, rf, capabilities); observed != nil {
		return observed
	}
	retried := d.RetryDirections()
	if retried == 0 {
		return nil
	}
	*rf = finding{}
	return f.observeLocatedDetector(frame.bitmap, d, retried, rf, capabilities)
}

func (f *streamFrame) observeLocatedDetector(bitmap *core.Bitmap, d *detect.PrimaryDetector,
	found detect.FinderFamilySet, rf *finding,
	capabilities wire.Capabilities) *streamObservation {
	routes, routeCount := f.orderedRoutes(capabilities)
	var samples [2]streamSample
	var sampled, sampleOK [2]bool
	observed := new(streamObservation)

	for _, route := range routes[:routeCount] {
		if !found.Has(route.family) {
			continue
		}
		familyIndex := int(route.family)
		if familyIndex >= len(samples) {
			continue
		}
		if !sampled[familyIndex] {
			sampled[familyIndex] = true
			if !d.SelectFinderFamily(route.family) {
				continue
			}
			base := core.DecodedSymbol{}
			matrix, stage := sampleLocatedPrimaryTraced(d, route.family, &base, rf, nil)
			if stage != readSampled {
				continue
			}
			samples[familyIndex] = streamSample{matrix: matrix, base: base}
			sampleOK[familyIndex] = true
		}
		if !sampleOK[familyIndex] {
			continue
		}
		if observeStreamRoute(samples[familyIndex], route, capabilities, observed) {
			return observed
		}
	}
	if current := int(detect.FinderFamilyCurrent); sampleOK[current] {
		f.noteUndecoded(samples[current], capabilities)
	}
	return nil
}

func observeStreamRoute(sample streamSample, route streamRoute, capabilities wire.Capabilities,
	observed *streamObservation) bool {
	if route.family == detect.FinderFamilyCurrent {
		// An ISO read comes before another interpretation's correction. The
		// route order can stand on another current-family interpretation
		// after corrections failed on damaged ISO frames, and a clean ISO
		// frame's metadata reads under that one too; the ISO observation goes
		// first wherever its payload bits sit nearer a codeword than chance.
		if !route.variant.UsesISO23634Base() {
			var iso streamObservation
			if isoRoute, compiled := isoCurrentRoute(capabilities); compiled &&
				observeCurrentRoute(sample, isoRoute, capabilities, &iso) &&
				isoCodewordPlausible(iso.primary) {
				*observed = iso
				return true
			}
		}
		return observeCurrentRoute(sample, route, capabilities, observed)
	}
	if route.family == detect.FinderFamilyBSI {
		symbols, correction, ok, seedAdmitted := observeHistoricalStreamSampled(sample.matrix, sample.base, route.variant)
		if !ok {
			return false
		}
		return setHistoricalStreamObservation(observed, symbols, correction, route, seedAdmitted)
	}
	return false
}

func observeCurrentRoute(sample streamSample, route streamRoute, capabilities wire.Capabilities,
	observed *streamObservation) bool {
	if route.family != detect.FinderFamilyCurrent {
		return false
	}
	symbols := make([]core.DecodedSymbol, maxSymbolNumber)
	symbols[0] = sample.base
	symbols[0].WireVariant = route.variant
	observation, result := decode.ObservePrimary(sample.matrix, &symbols[0])
	normalizeCurrentVariant(&symbols[0], nil, capabilities, 0)
	if result != core.Success || observation == nil || !observation.AdmitPayloadCorrection() {
		return false
	}
	*observed = streamObservation{
		symbols: symbols, primary: observation,
		route: route,
	}
	return true
}

// isoCurrentRoute is the ISO-base route of the current finder family among the
// stream's capabilities. The zero route is itself a valid ISO route, so whether
// there is one is told apart from which.
func isoCurrentRoute(capabilities wire.Capabilities) (route streamRoute, ok bool) {
	variants, n := currentObservationVariants(capabilities)
	for _, variant := range variants[:n] {
		if variant.UsesISO23634Base() {
			return streamRoute{family: detect.FinderFamilyCurrent, variant: variant}, true
		}
	}
	return streamRoute{}, false
}

// isoCodewordPlausible reports whether an ISO-base observation's payload
// hard decisions sit nearer a codeword than chance. Under a wrong
// interpretation or on a misread grid the bits a parity check takes are
// unrelated, so it fails as often as their number of ones is odd; a correct
// read fails far fewer checks. The midpoint between the two separates them
// without spending a correction.
//
// That chance is half only where ones and zeros are even. A short message in a
// large symbol leaves mostly zeros, which satisfy most checks under any
// interpretation, so the chance is taken at the share of ones the bits have.
func isoCodewordPlausible(obs *decode.PrimaryObservation) bool {
	snap := obs.Snapshot()
	frame := snapshotFrameEvidence(snap)
	if len(frame) == 0 {
		return false
	}
	bits := hardDecisions(frame)
	unsatisfied, checks, valid := ecc.LDPCSyndromeWeight(bits, snap.Meta.ECL.X, snap.Meta.ECL.Y)
	ones := 0
	for _, bit := range bits {
		ones += int(bit)
	}
	balance := 1 - 2*float64(ones)/float64(len(bits))
	oddParity := (1 - math.Pow(balance, float64(snap.Meta.ECL.Y))) / 2
	return valid && float64(unsatisfied) < oddParity*float64(checks)/2
}

// replayQuad seeds a read directly from a remembered frame-coordinate quad
// on a prepared, already balanced canvas of the remembered level: no finder
// search, one direct sample, and a strict validity pre-check as the cheap
// miss - a drifted or stale quad is refused before any payload correction.
// A miss before the correction falls to the re-locating scan on the same
// canvas.
func (f *streamFrame) replayQuad(frame *preparedFrame, lb image.Rectangle, r streamPrior, capabilities wire.Capabilities) (data *Message, ok bool) {
	bm := frame.bitmap
	// The canvas is the level itself, so scaling the frame-coordinate quad
	// into it is the whole mapping.
	seed := r.f
	seed.scale(float64(lb.Dx())/float64(r.src.X), float64(lb.Dy())/float64(r.src.Y))
	sample, sampled := sampleQuad(bm, seed)
	if !sampled {
		return nil, false
	}
	routes, routeCount := f.orderedRoutes(capabilities)
	if routeCount == 0 || routes[0].family != r.f.family {
		return nil, false
	}
	var observed streamObservation
	observedOK := false
	for _, route := range routes[:routeCount] {
		if route.family != r.f.family {
			break
		}
		if observeStreamRoute(sample, route, capabilities, &observed) {
			observedOK = true
			break
		}
	}
	if !observedOK {
		if r.f.family == detect.FinderFamilyCurrent {
			f.noteUndecoded(sample, capabilities)
		}
		return nil, false
	}
	// Validity pre-check, stricter than the general admission gate: a
	// hand-drifted quad still reads clean metadata syndromes (the short
	// metadata codes tolerate misalignment the data modules do not), so
	// without this a stale seed would spend the frame's only correction
	// chain on a doomed sample and starve the re-locating scan behind it.
	// Only a nearly perfect fixed-pattern read may pay for correction here.
	if observed.primary != nil {
		const seedMinFixedAgreement = 0.9
		if agree, checked := observed.primary.FixedPatternAgreement(); checked == 0 || float64(agree) < seedMinFixedAgreement*float64(checked) {
			return nil, false
		}
	} else if !historicalSeedAdmitted(&observed) {
		return nil, false
	}
	// The binarized channels are only needed once a docked secondary's corner
	// does not show in the colours; the direct sample reads the balanced bitmap.
	return f.finishStreamObservation(frame, &observed, r.f, r.src, capabilities)
}

// sampleQuad samples the symbol a located finder quad frames, with the quad
// in the canvas's own coordinates, and no finder search.
func sampleQuad(bm *core.Bitmap, f finding) (streamSample, bool) {
	pt := core.PerspectiveTransform(f.quad[0], f.quad[1], f.quad[2], f.quad[3], f.side)
	matrix := detect.SampleSymbol(bm, pt, f.side)
	if matrix == nil {
		return streamSample{}, false
	}
	return streamSample{matrix: matrix, base: core.DecodedSymbol{
		SideSize:         f.side,
		ModuleSize:       (f.sizes[0] + f.sizes[1] + f.sizes[2] + f.sizes[3]) / 4,
		PatternPositions: f.quad,
	}}, true
}

func (f *streamFrame) finishStreamObservation(frame *preparedFrame, observed *streamObservation,
	found finding, src image.Point, capabilities wire.Capabilities) (data *Message, ok bool) {
	correctionsBefore := f.work.correctionChains
	if observed.primary != nil {
		data, ok = f.finishObservation(frame, observed.symbols, observed.primary, found, src)
	} else {
		data, ok = f.finishHistoricalObservation(frame, observed)
	}
	switch {
	case ok || f.parts != nil:
		f.write(func(s *Stream) { s.selectRoute(capabilities, observed.route) })
	case f.work.correctionChains > correctionsBefore:
		f.write(func(s *Stream) { s.failRoute(capabilities, observed.route) })
	}
	return data, ok
}

// finishObservation admits at most one immutable observation per input frame,
// reuses a confirmed payload only under exact strong-sign agreement, and
// spends the frame's single correction chain either on materially changed
// aggregate evidence or on the current observation. Aggregate correction is
// primary-only; a docked-symbol result disables it for that content group.
func (f *streamFrame) finishObservation(frame *preparedFrame, symbols []core.DecodedSymbol,
	obs *decode.PrimaryObservation, found finding, src image.Point) (data *Message, ok bool) {
	if f.work.correctionChains >= 1 {
		return nil, false
	}
	snap := obs.Snapshot()
	if snap == nil {
		return nil, false
	}
	// The evidence is computed here, not under the stream's lock.
	observed := newGroupedFrame(snap)
	answered := false
	f.write(func(s *Stream) { data, ok, answered = f.groupEvidence(s, observed, found, src) })
	if answered && (ok || f.work.correctionChains == 0) {
		return data, ok
	}
	if f.ownCorrecting {
		// Deferred so a panicking correction still ends the count, and after
		// the confirmation below, so a duplicate finds the payload confirmed
		// rather than held back.
		defer f.write(func(s *Stream) { s.ownCorrecting-- })
	}

	corrected := false
	if !answered {
		f.work.correctionChains++
		corrected = correctPrimaryPayload(obs, nil) == core.Success
	}
	if !corrected {
		if obs = f.correctAligned(frame, &symbols[0]); obs == nil {
			return nil, false
		}
		observed = newGroupedFrame(obs.Snapshot())
	}
	if symbols[0].Meta.DockedPosition != 0 {
		return f.finishDockedOn(frame, symbols[0])
	}
	data, ok = decodeSymbols(nil, nil, symbols, 1)
	if !ok {
		return nil, false
	}
	f.write(func(s *Stream) {
		if found.located && s.group.restart(observed, found, src) {
			a := s.group.accumulatedEvidence()
			s.group.confirm(data, &a)
		}
	})
	return data, true
}

// correctAligned resamples a primary whose correction failed along its alignment
// patterns and corrects that sample, returning its observation, or nil where it
// does not correct either. The finder quad alone places the modules of a large
// symbol through one perspective, which a lens's distortion or a display's
// slight bend pulls off them between the corners; dense colors read wrong there
// first. The patterns are looked for in the colours, then along the channel masks,
// which also settles the side of a default-mode symbol. A device batch makes the
// latter retry, so a frame that had one does not go on here.
func (f *streamFrame) correctAligned(frame *preparedFrame, symbol *core.DecodedSymbol) *decode.PrimaryObservation {
	version := symbol.Meta.SideVersion
	if f.deviceAligned || f.work.alignmentRetries > 0 || version.X < 1 || version.X > 32 || version.Y < 1 || version.Y > 32 ||
		max(version.X, version.Y) < tables.FirstAlignmentVersion {
		return nil
	}
	f.work.alignmentRetries++
	finders := make([]detect.FinderPattern, len(symbol.PatternPositions))
	for i, center := range symbol.PatternPositions {
		finders[i] = detect.FinderPattern{Typ: i, FoundCount: 1, Center: center, ModuleSize: symbol.ModuleSize}
	}
	symbol.SideSize = image.Pt(spec.VersionToSize(version.X), spec.VersionToSize(version.Y))
	matrix := detect.SampleByPatternsInColor(frame.bitmap, symbol)
	if matrix == nil {
		d := &detect.PrimaryDetector{BM: frame.bitmap, Ch: frame.detectorChannels(), FPs: finders, Mode: detect.IntensiveDetect}
		matrix = samplePrimaryByAlignment(d.SampleByAlignment, symbol, d.FPs, nil, nil)
	}
	if matrix == nil {
		return nil
	}
	obs, ret := decode.ObservePrimary(matrix, symbol)
	if ret != core.Success || obs == nil || !obs.AdmitPayloadCorrection() ||
		correctPrimaryPayload(obs, nil) != core.Success {
		return nil
	}
	return obs
}

// finishDockedOn reads the symbols docked to a primary that corrected on the host
// canvas frame. Aggregate correction is primary-only, so a docked code leaves no
// evidence for it, however much of the code reads.
func (f *streamFrame) finishDockedOn(frame *preparedFrame, primary core.DecodedSymbol) (*Message, bool) {
	bm := frame.bitmap
	data, ok := f.finishDocked(func() *preparedFrame { return frame }, image.Pt(bm.Width, bm.Height), newDockedTree(primary), true)
	if ok || f.parts != nil {
		f.write(func(s *Stream) { s.group = evidenceGroup{} })
	}
	return data, ok
}

// finishDocked reads what a docked code's tree still misses: first on canvas, of
// the given size, which the tree's positions are in, unless that was tried and
// fresh is false, and then on the finer levels. A secondary has no finder
// patterns, and its small corner patterns stop resolving at a scale where the
// primary still reads. The primary stands, so this spends no correction: a frame
// that gave up at the coarse scale would spend its correction there every time
// and never reach a finer one.
func (f *streamFrame) finishDocked(canvas func() *preparedFrame, size image.Point, tree *dockedTree, fresh bool) (*Message, bool) {
	level, start := 0, min(size.X, size.Y)
	for {
		side := min(size.X, size.Y)
		for f.levels != nil && level < f.levels.count() && f.levels.side(level) <= side {
			level++
		}
		if fresh || side != start {
			frame := canvas()
			f.work.secondaryReads += tree.read(func() *core.Bitmap { return frame.bitmap }, frame.masks)
			if side != start {
				f.dockedSide = side
			}
		}
		if tree.complete() {
			return tree.message()
		}
		if f.levels == nil || level == f.levels.count() {
			f.parts = tree.parts()
			return nil, false
		}
		finer := f.levels.dim(level)
		tree.scale(float64(finer.X)/float64(size.X), float64(finer.Y)/float64(size.Y))
		size = finer
		pixels := f.levels.level(level)
		canvas = func() *preparedFrame { return newPreparedFrame(core.BitmapFromImage(pixels)) }
	}
}

// groupEvidence admits one frame's observation to the evidence group, once per
// frame. answered reports that the group settled the frame: a confirmed
// payload, an aggregate correction whichever way it went, or evidence the
// group holds back from a single-frame correction because it already carries
// it or now outweighs it. A frame whose own evidence is more consistent than
// the pool's corrects its own. Its caller holds s.mu, through an aggregate
// correction too, so the group a correction reads is the one it confirms.
func (f *streamFrame) groupEvidence(s *Stream, observed groupedFrame, found finding,
	src image.Point) (data *Message, ok, answered bool) {
	grouped, changed := false, false
	frame := observed.evidence
	if found.located && !f.banked && len(frame) > 0 {
		f.banked = true
		grouped, changed = s.group.admit(observed, found, src)
	}
	if !grouped {
		return nil, false, false
	}
	if s.group.confirmedMatch(frame) {
		return cloneMessage(s.group.confirmedMessage), true, true
	}
	a := s.group.accumulatedEvidence()
	own := s.group.frameMoreConsistent(frame, &a)
	if !own && changed && s.group.correctionDue(&a) {
		f.work.correctionChains++
		s.group.recordAttempt(&a)
		symbol, ret := observed.snap.CorrectEvidence(a.signed)
		if ret != core.Success || symbol == nil {
			return nil, false, true
		}
		if symbol.Meta.DockedPosition != 0 {
			s.group.aggregateDisabled = true
			return nil, false, true
		}
		message, ok := decode.DecodeMessageVariant(symbol.Data, symbol.WireVariant)
		if !ok {
			return nil, false, true
		}
		message.Symbols = symbolInfos([]core.DecodedSymbol{*symbol})
		data := &message
		s.group.confirm(data, &a)
		return data, true, true
	}
	if s.group.aggregateDisabled {
		return nil, false, false
	}
	// Holding evidence back is sound only once every frame that went on to
	// correct its own observation from the group has finished: until then the
	// group cannot know that what it carries failed, and with frames in
	// flight a duplicate of a frame still correcting would otherwise fail
	// unread.
	if !own && (!changed || a.frames > 1) && s.ownCorrecting == 0 {
		return nil, false, true
	}
	s.ownCorrecting++
	f.ownCorrecting = true
	return nil, false, false
}

// latestPrior reads the ring's front, the hypothesis the frame replays.
func (f *streamFrame) latestPrior() (streamPrior, bool) {
	s := f.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.ring) == 0 {
		return streamPrior{}, false
	}
	return s.ring[0], true
}

// nextPending takes the carried queue's first hypothesis the frame has not
// already scanned, refilling the queue when it runs empty, at most once. One
// the frame scanned is spent, since the frame answered it: with frames in
// flight the replay and the coarse scan often cover the queue's front, and
// taking it again would spend the frame's last scan on a level it already
// read.
func (f *streamFrame) nextPending(p *pyramid, baseSide int,
	scanned func(streamHyp) bool) (hyp streamHyp, ok bool) {
	f.write(func(s *Stream) {
		refilled := false
		for !ok {
			if len(s.pending) == 0 {
				if refilled {
					return
				}
				s.refillPending(p, baseSide)
				refilled = true
				continue
			}
			hyp = s.pending[0]
			s.pending = s.pending[1:]
			ok = !scanned(hyp)
		}
		// The cadence is counted in the generation enlargedDue measures it
		// against, the stream's newest frame: with frames in flight this
		// frame's own number may be older, which would make the next
		// enlargement due early.
		if hyp.enlarged {
			s.enlargedGen = s.gen
		}
	})
	return hyp, ok
}

func (f *streamFrame) remember(p streamPrior) {
	f.write(func(s *Stream) { s.remember(p) })
}

// remember moves a hypothesis to the ring's front, deduplicated by scale and
// angle, bounded. Its caller holds s.mu, as for refillPending, enlargedDue and
// enqueue after it.
func (s *Stream) remember(p streamPrior) {
	kept := s.ring[:0:0]
	kept = append(kept, p)
	for _, r := range s.ring {
		if r.side != p.side && len(kept) < streamRingCap {
			kept = append(kept, r)
		}
	}
	s.ring = kept
}

// refillPending enqueues fresh hypotheses once the carried queue is empty:
// the finer levels' whole-frame routes, the cross-frame escalation for symbols too small
// for the coarse scan. There are no orientation hypotheses - the scan finds
// orientation itself - so what a frame can still offer is scale.
func (s *Stream) refillPending(p *pyramid, baseSide int) {
	if p != nil {
		// The finer levels enqueue by dimensions alone; their pixels stay
		// unbuilt until a later frame actually tries the hypothesis.
		for i := 1; i < p.count(); i++ {
			s.enqueue(streamHyp{side: p.side(i)})
		}
	} else if baseSide < detect.SmallestVerifiableFrame() && s.enlargedDue() {
		// A single-scale frame too small to present a maximum primary symbol's
		// modules at the cross-check floor has no finer level to escalate to;
		// the enlarged detection scale is its one cross-frame fallback. It is
		// carried like any other hypothesis, so it only reaches the drain on a
		// frame whose cheaper attempts already found no finder.
		s.enqueue(streamHyp{side: enlargeFactor * baseSide, enlarged: true})
	}
}

// enlargedDue rate-limits the enlarged scale against the rest of the search.
// Being carried is not by itself a bound: a single-scale frame has no finer
// level to enqueue, so the enlarged entry sits alone in the queue, which then
// refills and fires on every single frame. The enlargement costs the square of
// its factor in pixels, so spending it at most once per that many frames holds
// its amortized cost to one native-scale attempt per frame. The cadence counts
// frame generations, so it stays a pure function of the sequence.
func (s *Stream) enlargedDue() bool {
	return s.enlargedGen == 0 || s.gen-s.enlargedGen >= enlargeFactor*enlargeFactor
}

func (s *Stream) enqueue(h streamHyp) {
	if len(s.pending) >= streamPendingCap {
		return
	}
	for _, p := range s.pending {
		if p == h {
			return
		}
	}
	s.pending = append(s.pending, h)
}

// nearestLevelImage picks the pyramid level whose shorter side is closest to
// the wanted scale, or the frame itself when there is no pyramid. Selection
// runs on the level dimensions; only the chosen level materializes.
func nearestLevelImage(img image.Image, p *pyramid, side int) image.Image {
	if p == nil {
		return img
	}
	return p.level(nearestLevel(p, side))
}

func nearestLevel(p *pyramid, side int) int {
	best := 0
	for i := 1; i < p.count(); i++ {
		if absInt(p.side(i)-side) < absInt(p.side(best)-side) {
			best = i
		}
	}
	return best
}

// streamGPULevel is the retained device level of the hypothesis' canvas. The
// device ladder counts from the full frame, the host pyramid from the
// coarsest level.
func streamGPULevel(p *pyramid, side int) int {
	if p == nil {
		return 0
	}
	return p.count() - 1 - nearestLevel(p, side)
}

// hypothesisBounds is the size of the canvas a hypothesis reads, from the
// frame's and the pyramid's dimensions alone, so nothing is built to learn
// it. It takes the frame's size rather than the frame, since it also runs
// under the stream's lock, where a caller's Bounds method must not run.
func hypothesisBounds(src image.Point, p *pyramid, hyp streamHyp) image.Rectangle {
	switch {
	case hyp.enlarged:
		return image.Rect(0, 0, enlargeFactor*src.X, enlargeFactor*src.Y)
	case p == nil:
		return image.Rect(0, 0, src.X, src.Y)
	}
	return image.Rectangle{Max: p.dim(nearestLevel(p, hyp.side))}
}

// coarsestSide is the shorter side of the coarsest pyramid level, or of the
// frame itself when there is no pyramid.
func coarsestSide(p *pyramid, baseSide int) int {
	if p == nil {
		return baseSide
	}
	return p.side(0)
}

func shorterSide(img *image.NRGBA) int { return min(img.Rect.Dx(), img.Rect.Dy()) }

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}
