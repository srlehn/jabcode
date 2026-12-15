package read

import (
	"image"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// Stream decodes one ordered, coherent frame sequence under a fixed per-frame
// work quota. Unlike the single-image Decode, which escalates
// through regions of interest and an alignment-pattern fallback until
// everything failed, a Stream frame spends at most one replay of a remembered
// hypothesis, one whole-frame scan, one queued scale attempt and one
// admission-gated payload correction on the host, then returns and waits
// for the next frame: in a coherent sequence the next frame is usually cheaper
// than searching this one harder. Hypotheses the budget could not try carry over
// to the following frames in deterministic order, so a hard first lock
// (rotated, or small in the frame) is found across a few frames instead of
// inside one. The zero value is ready to use; a Stream is not safe for
// concurrent use (frames are supplied in sequence order).
//
// Each frame's result is deterministic given the frames decoded before it:
// the ring and the hypothesis queue are pure functions of the sequence, and
// every attempt is deterministic.
//
// Emission is per frame. DecodeMessage returns the payload currently on screen
// for every frame that yields one, and an error for a frame that does not,
// including a transition frame showing two codes at once, which never decodes.
// A frame that re-shows an already-returned code returns it again (cheaply,
// without a correction, when the frame's own evidence still confirms it), and a
// code that reappears later in the sequence is decoded afresh: the Stream never
// withholds a payload because it emitted those bytes before. Cross-frame
// deduplication, loop-occurrence identity and whole-message reassembly are the
// caller's responsibility, above this decoder. Frame order is the caller's
// supply order, which the Stream neither reorders nor tags, so a caller
// correlates payloads to frames by the order it supplied them.
type Stream struct {
	capabilities  wire.Capabilities // zero selects every decoder compiled into this build
	forced        bool              // capabilities is an explicit internal oracle selection
	routeCursor   uint8             // next irreducible wire interpretation in deterministic order
	routeFailures uint8             // consecutive corrections spent on the selected route
	ring          []streamPrior     // remembered hypotheses, most recent first
	pending       []streamHyp       // untried hypotheses carried across frames, FIFO
	group         evidenceGroup     // fixed-anchor content evidence, separate from the search ring
	gen           uint64            // frame generation, monotonic
	bankedGen     uint64            // generation whose one canonical observation was offered
	enlargedGen   uint64            // generation that last spent the enlarged attempt, 0 for none
	work          streamWork        // work counters of the current frame
	gpuSession    *detect.GPUDecodeSession
	gpuWidth      int
	gpuHeight     int
	gpuLevelCount int
	gpuPreparing  bool // the session's level batches are being recorded ahead
	readOnGPU     bool // the GPU read the current frame's message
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

// streamWork counts the work one frame actually spent. The scheduler's
// budget is a testable contract: every scheduler counter has a hard per-frame
// cap, and the exhaustive ladder's host stages (regions of interest,
// alignment-pattern fallback) never run. A device batch is bounded by its own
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
	correctionChains    int // payload corrections spent, a reading batch as one (cap 1)
	deviceReplays       int // level batches replayed on the device (cap 2 a scan)
}

const (
	streamRingCap    = 3  // remembered hypotheses kept
	streamPendingCap = 16 // carried hypotheses kept
)

// LastReadOnGPU reports whether the GPU read the last frame's message.
func (s *Stream) LastReadOnGPU() bool { return s.readOnGPU }

// NewStreamOnly returns an empty stream restricted to variant for internal
// oracle tests. The zero Stream uses every decoder compiled into this build.
func NewStreamOnly(variant wire.Variant) Stream {
	return Stream{capabilities: variant.Mask(), forced: true}
}

// Reset discards every retained hypothesis and evidence group. An
// oracle-restricted stream keeps its selected capability; an ordinary stream
// returns to the same state as its zero value.
func (s *Stream) Reset() {
	_ = s.closeGPU()
	if !s.forced {
		*s = Stream{}
		return
	}
	*s = Stream{capabilities: s.capabilities, forced: true}
}

// Close releases the optional resident GPU workspace. The zero Stream remains
// usable after Close and will reopen a session when a later frame qualifies.
func (s *Stream) Close() error {
	if s == nil {
		return nil
	}
	return s.closeGPU()
}

func (s *Stream) closeGPU() error {
	if s.gpuSession == nil {
		return nil
	}
	err := s.gpuSession.Close()
	s.gpuSession = nil
	s.gpuWidth, s.gpuHeight, s.gpuLevelCount = 0, 0, 0
	s.gpuPreparing = false
	return err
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

func (s *Stream) parkGPU() {
	if s.gpuSession != nil {
		s.gpuSession.Park()
	}
}

func (s *Stream) refreshGPU(img image.Image, p *pyramid) *detect.GPUDecodeSession {
	levels := 1
	if p != nil {
		levels = p.count()
	}
	// A live session is refreshed rather than reacquired, so the acquisition
	// switch would never be consulted again once a stream had one. Checking it
	// here instead makes the switch take effect on the next frame, which is the
	// only point a stream can change route without discarding coherence.
	if detect.GPURoutesDisabled() {
		_ = s.closeGPU()
		return nil
	}
	base := core.BitmapFromImage(nrgbaBase(img))
	if s.gpuSession != nil {
		if s.gpuWidth == base.Width && s.gpuHeight == base.Height && s.gpuLevelCount == levels {
			if err := s.gpuSession.ReplaceBase(base); err == nil {
				return s.gpuSession
			}
		}
		// The old session holds the workspace lease and, in the browser, its
		// own pyramid; acquiring the new one before releasing them would wait
		// on this stream.
		_ = s.closeGPU()
	}
	session, err := detect.NewAutomaticGPUDecodeSession(base, levels)
	if err != nil || session == nil {
		return nil
	}
	s.gpuSession = session
	s.gpuWidth, s.gpuHeight, s.gpuLevelCount = base.Width, base.Height, levels
	return session
}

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
// transmission from the winning correction.
func (s *Stream) DecodeMessage(img image.Image) (*Message, error) {
	return recoverStreamDecodeMessage(s, img)
}

func recoverStreamDecodeMessage(s *Stream, img image.Image) (message *Message, err error) {
	before := *s
	defer func() {
		if recover() != nil {
			*s = before
			message = nil
			err = errInvalidImage
		}
	}()
	return s.decodeMessage(img)
}

func (s *Stream) decodeMessage(img image.Image) (*Message, error) {
	if err := validateImage(img); err != nil {
		return nil, err
	}
	s.gen++
	s.work = streamWork{}
	s.readOnGPU = false
	capabilities := s.capabilitySet()
	wantedFinders := streamFinderFamilies(capabilities)
	if wantedFinders == 0 {
		return nil, errDecodeFailed
	}

	p := newPyramid(img)
	gpuSession := s.refreshGPU(img, p)
	// Between frames the stream keeps the session but lets another read take
	// the workspace; the next frame's ReplaceBase finds out which happened.
	defer s.parkGPU()
	// Once a frame has replayed on the device its kernels are compiled, and
	// the levels it did not read are recorded ahead while the caller is busy
	// with other work.
	defer func() {
		if gpuSession != nil && gpuSession == s.gpuSession && !s.gpuPreparing &&
			s.work.deviceReplays > 0 {
			s.gpuPreparing = true
			prepareGPULevels(gpuSession, s.gpuLevelCount, capabilities, wantedFinders)
		}
	}()
	s.work.levelsBuilt = 1
	if p != nil {
		s.work.levelsBuilt = p.count()
	}
	b := img.Bounds()
	src := image.Pt(b.Dx(), b.Dy())

	type canvasKey struct {
		side int
	}
	tried := map[canvasKey]bool{}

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
	scan := func(hyp streamHyp, frame func() *preparedFrame) (*Message, bool) {
		lb := hypothesisBounds(img, p, hyp)
		key := canvasKey{min(lb.Dx(), lb.Dy())}
		if tried[key] {
			return nil, false
		}
		tried[key] = true
		toFrame := func(f *finding) {
			f.scale(float64(src.X)/float64(lb.Dx()), float64(src.Y)/float64(lb.Dy()))
		}
		wanted := wantedFinders
		if gpuSession != nil && !hyp.enlarged {
			read := s.readDevice(gpuSession, streamGPULevel(p, hyp.side), wanted, capabilities)
			if read.data != nil {
				s.readOnGPU = true
				s.work.correctionChains++
				s.selectDeviceRoute(capabilities, read.f.family, read.data.Variant)
				// The group's evidence predates a read that needed none of it.
				s.group = evidenceGroup{}
				rf := read.f
				toFrame(&rf)
				rf.payload = nil
				s.remember(streamPrior{side: key.side, f: rf, src: src})
				return read.data, true
			}
			switch {
			case read.sampled:
				before := s.work.correctionChains
				data, rf, ok := s.readSeeded(frame(), read.attempt, read.family, toFrame, src, capabilities)
				if ok {
					rf.payload = nil
					s.remember(streamPrior{side: key.side, f: rf, src: src})
					return data, true
				}
				// A seeded read that reached a correction has answered for the
				// frame. One that could not sample or admit the batch's quad
				// leaves the host's own locate.
				if s.work.correctionChains > before {
					return nil, false
				}
			case read.unjudged == 0:
				return nil, false
			default:
				wanted = read.unjudged
			}
		}
		// A batch that failed on the device spent no host correction, so a
		// host locate that finds nothing leaves the frame its other scans.
		var rf finding
		host := frame()
		observed := s.observePreparedFrame(host, &rf, capabilities, wanted)
		if observed == nil {
			return nil, false
		}
		if rf.located {
			toFrame(&rf)
		}
		data, ok := s.finishStreamObservation(
			host.bitmap, host.detectorChannels, observed, rf, src, capabilities,
		)
		// An enlarged lock is not remembered: the ring replays on native-scale
		// levels, so a quad in enlarged coordinates has no canvas to seed from,
		// and the enlargement itself is the cost a replay would still pay. A
		// small frame re-earns the enlarged attempt through the carried
		// hypothesis on a later frame.
		if ok && rf.located && !hyp.enlarged {
			rf.payload = nil
			s.remember(streamPrior{side: key.side, f: rf, src: src})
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
	if len(s.ring) > 0 {
		r := s.ring[0]
		s.work.replayAttempts++
		hyp := streamHyp{side: r.side}
		frame := canvas(hyp)
		if r.f.located && r.src == src {
			if data, ok := s.replayQuad(frame(), hypothesisBounds(img, p, hyp), r, capabilities); ok {
				return data, nil
			}
			if s.work.correctionChains >= 1 {
				return nil, errDecodeFailed
			}
		}
		if data, ok := scan(hyp, frame); ok {
			return data, nil
		}
		if s.work.correctionChains >= 1 {
			return nil, errDecodeFailed
		}
	}

	// One fresh whole-frame scan at the coarsest scale (deduplicated against
	// the replay when that already was the coarse one).
	s.work.frameScans++
	if data, ok := attempt(streamHyp{side: coarsestSide(p, min(src.X, src.Y))}); ok {
		return data, nil
	}
	if s.work.correctionChains >= 1 {
		return nil, errDecodeFailed
	}

	// One probe-selected rotated (or finer-level) attempt: carried
	// hypotheses first, then a fresh probe of the coarse level. Whatever the
	// budget cannot try now waits for the following frames.
	if len(s.pending) == 0 {
		s.refillPending(img, p, min(src.X, src.Y))
	}
	if len(s.pending) > 0 {
		hyp := s.pending[0]
		s.pending = s.pending[1:]
		if hyp.enlarged {
			s.work.enlargedAttempts++
			s.enlargedGen = s.gen
		} else {
			s.work.queuedScaleAttempts++
		}
		if data, ok := attempt(hyp); ok {
			return data, nil
		}
	}

	return nil, errDecodeFailed
}

// streamDeviceRead is what one batched device read of a level answers for a
// stream frame, with every quad in that level's coordinates.
type streamDeviceRead struct {
	data     *Message
	f        finding // the decoded quad
	attempt  detect.PrimaryBatchAttempt
	family   detect.FinderFamily
	sampled  bool                   // attempt is a symbol the device sampled and could not read
	unjudged detect.FinderFamilySet // wanted families the device gave no verdict on
}

// readDevice reads one retained level on the replayed device batch: locate,
// sampling, metadata and correction in one replay, whose parts are submitted
// as its batch status asks for them, each with its result download. The
// current family goes first and the historical families run in their own
// batch only on a level where the current one located nothing, as an ordinary
// read runs them only after the current pyramid fails: their lane and
// recursive secondary queue would otherwise be paid by every frame. A family
// the batch did not weigh is left unjudged for the host canvas to read.
func (s *Stream) readDevice(session *detect.GPUDecodeSession, level int,
	wanted detect.FinderFamilySet, capabilities wire.Capabilities) (read streamDeviceRead) {
	read.unjudged = wanted
	if wanted.Has(detect.FinderFamilyCurrent) {
		current, count := currentObservationVariants(capabilities)
		d, batch, _, err := session.ReplayLevelBatch(
			level, current[:count], nil, detect.FinderFamilyCurrent.Mask(), detect.IntensiveDetect,
		)
		if err == nil {
			s.work.deviceReplays++
		}
		if err != nil || d == nil || read.readCurrentBatch(d, batch, capabilities) {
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
		return read
	}
	s.work.deviceReplays++
	if data, _, _, tried := decodeGPUSecondFamilyBatch(d, batch, wanted, &read.f, capabilities); tried {
		read.unjudged &^= detect.FinderFamilyBSI.Mask()
		if data != nil {
			read.data, read.unjudged = data, 0
			return read
		}
		read.keepSampled(batch.Second.Attempts, detect.FinderFamilyBSI)
	}
	return read
}

// readCurrentBatch reports whether the level can stop before the historical
// batch. A complete message can finish the level even with incomplete scan
// coverage. Without a message, incomplete coverage goes to the host locate.
func (read *streamDeviceRead) readCurrentBatch(
	d *detect.PrimaryDetector, batch detect.PrimaryBatch, capabilities wire.Capabilities,
) (stop bool) {
	if data, _, _, _ := decodeGPUPrimaryBatch(
		d, batch.Attempts, batch.Weighed, &read.f, capabilities, detect.FinderFamilyCurrent,
	); data != nil {
		read.data, read.unjudged = data, 0
		return true
	}
	if !batch.Weighed {
		return true
	}
	read.unjudged &^= detect.FinderFamilyCurrent.Mask()
	read.keepSampled(batch.Attempts, detect.FinderFamilyCurrent)
	return read.sampled
}

// keepSampled retains the first symbol a family's batch sampled, the one the
// host's seeded read starts from, unless an earlier family already gave one.
func (read *streamDeviceRead) keepSampled(attempts []detect.PrimaryBatchAttempt, family detect.FinderFamily) {
	if read.sampled {
		return
	}
	for _, attempt := range attempts {
		if attempt.AlignmentRetry || attempt.Side.X <= 0 || attempt.Side.Y <= 0 {
			continue
		}
		read.attempt, read.family, read.sampled = attempt, family, true
		return
	}
}

// selectDeviceRoute makes the family the device read the stream's first
// route. The message names the variant it parsed under, which can be the
// narrower one an observation route normalizes to, so the family's first
// route stands in where no route carries that variant.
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
func (s *Stream) readSeeded(frame *preparedFrame, attempt detect.PrimaryBatchAttempt,
	family detect.FinderFamily, toFrame func(*finding), src image.Point,
	capabilities wire.Capabilities) (*Message, finding, bool) {
	d := &detect.PrimaryDetector{BM: frame.bitmap, Mode: detect.IntensiveDetect}
	d.PublishPrimaryBatchAttempt(attempt, family)
	var rf finding
	var sample streamSample
	sampled := false
	routes, n := s.orderedRoutes(capabilities)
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
			data, ok := s.finishStreamObservation(
				frame.bitmap, frame.detectorChannels, &observed, rf, src, capabilities,
			)
			return data, rf, ok
		}
	}
	return nil, rf, false
}

// observePreparedFrame runs one integrated finder traversal on a prepared,
// balanced canvas. Each located physical family is sampled at most once; the
// shared sample is then offered to applicable wire interpretations in the
// stream's deterministic route order until one is plausible enough to spend
// the frame's correction slot.
func (s *Stream) observePreparedFrame(frame *preparedFrame, f *finding, capabilities wire.Capabilities,
	wantedFinders detect.FinderFamilySet) *streamObservation {
	ch := frame.detectorChannels()
	d := &detect.PrimaryDetector{BM: frame.bitmap, Ch: ch, Mode: detect.IntensiveDetect}
	found := d.LocateFinderFamilies(wantedFinders)
	return s.observeLocatedDetector(frame.bitmap, d, found, f, capabilities)
}

func (s *Stream) observeLocatedDetector(bitmap *core.Bitmap, d *detect.PrimaryDetector,
	found detect.FinderFamilySet, f *finding,
	capabilities wire.Capabilities) *streamObservation {
	routes, routeCount := s.orderedRoutes(capabilities)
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
			matrix, stage := sampleLocatedPrimaryTraced(d, route.family, &base, f, nil)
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
	return nil
}

func observeStreamRoute(sample streamSample, route streamRoute, capabilities wire.Capabilities,
	observed *streamObservation) bool {
	if route.family == detect.FinderFamilyCurrent {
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
	if route.family == detect.FinderFamilyBSI {
		symbols, correction, ok, seedAdmitted := observeHistoricalStreamSampled(sample.matrix, sample.base, route.variant)
		if !ok {
			return false
		}
		return setHistoricalStreamObservation(observed, symbols, correction, route, seedAdmitted)
	}
	return false
}

// replayQuad seeds a read directly from a remembered frame-coordinate quad
// on a prepared, already balanced canvas of the remembered level: no finder
// search, one direct sample, and a strict validity pre-check as the cheap
// miss - a drifted or stale quad is refused before any payload correction.
// There is no alignment-pattern fallback; a miss falls to the re-locating scan
// on the same canvas.
func (s *Stream) replayQuad(frame *preparedFrame, lb image.Rectangle, r streamPrior, capabilities wire.Capabilities) (data *Message, ok bool) {
	bm := frame.bitmap
	// The canvas is the level itself, so scaling the frame-coordinate quad
	// into it is the whole mapping.
	seed := r.f
	seed.scale(float64(lb.Dx())/float64(r.src.X), float64(lb.Dy())/float64(r.src.Y))
	sample, sampled := sampleQuad(bm, seed)
	if !sampled {
		return nil, false
	}
	routes, routeCount := s.orderedRoutes(capabilities)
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
	// The binarized channels are only needed once a docked secondary has to
	// be detected; the direct sample reads the balanced bitmap.
	return s.finishStreamObservation(
		bm, frame.detectorChannels, &observed, r.f, r.src, capabilities,
	)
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

func (s *Stream) finishStreamObservation(bm *core.Bitmap, chFn func() [3]*core.Bitmap, observed *streamObservation,
	f finding, src image.Point, capabilities wire.Capabilities) (data *Message, ok bool) {
	correctionsBefore := s.work.correctionChains
	if observed.primary != nil {
		data, ok = s.finishObservation(
			bm, chFn, observed.symbols, observed.primary, f, src,
		)
	} else {
		data, ok = s.finishHistoricalObservation(bm, chFn, observed)
	}
	if ok {
		s.selectRoute(capabilities, observed.route)
	} else if s.work.correctionChains > correctionsBefore {
		s.failRoute(capabilities, observed.route)
	}
	return data, ok
}

// finishObservation admits at most one immutable observation per input frame,
// reuses a confirmed payload only under exact strong-sign agreement, and
// spends the frame's single correction chain either on materially changed
// aggregate evidence or on the current observation. Aggregate correction is
// primary-only; a docked-symbol result disables it for that content group.
func (s *Stream) finishObservation(bm *core.Bitmap, chFn func() [3]*core.Bitmap, symbols []core.DecodedSymbol,
	obs *decode.PrimaryObservation, f finding, src image.Point) (data *Message, ok bool) {
	if s.work.correctionChains >= 1 {
		return nil, false
	}
	snap := obs.Snapshot()
	if snap == nil {
		return nil, false
	}
	if data, ok, answered := s.groupEvidence(snap, f, src); answered {
		return data, ok
	}

	s.work.correctionChains++
	if correctPrimaryPayload(obs, nil) != core.Success {
		return nil, false
	}
	var ch [3]*core.Bitmap
	if symbols[0].Meta.DockedPosition != 0 {
		ch = chFn()
	}
	data, ok = decodeSymbols(func() *core.Bitmap { return bm }, ch, symbols, 1)
	if !ok {
		return nil, false
	}
	if symbols[0].Meta.DockedPosition == 0 && f.located && s.group.restart(snap, f, src) {
		a := s.group.accumulatedEvidence()
		s.group.confirm(data, &a)
	} else if symbols[0].Meta.DockedPosition != 0 {
		s.group = evidenceGroup{}
	}
	return data, true
}

// groupEvidence admits one frame's observation to the evidence group, once per
// frame. answered reports that the group settled the frame: a confirmed
// payload, an aggregate correction whichever way it went, or evidence the
// group holds back from a single-frame correction because it already carries
// it or now outweighs it.
func (s *Stream) groupEvidence(snap *decode.ObservationSnapshot, f finding,
	src image.Point) (data *Message, ok, answered bool) {
	grouped, changed := false, false
	if f.located && s.bankedGen != s.gen && len(snapshotFrameEvidence(snap)) > 0 {
		s.bankedGen = s.gen
		grouped, changed = s.group.admit(snap, f, src)
	}
	if !grouped {
		return nil, false, false
	}
	if s.group.confirmedMatch(snapshotFrameEvidence(snap)) {
		return cloneMessage(s.group.confirmedMessage), true, true
	}
	a := s.group.accumulatedEvidence()
	if changed && s.group.correctionDue(&a) {
		s.work.correctionChains++
		s.group.recordAttempt(&a)
		symbol, ret := snap.CorrectEvidence(a.signed)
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
	return nil, false, !changed || a.frames > 1
}

// remember moves a hypothesis to the ring's front, deduplicated by scale and
// angle, bounded.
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
func (s *Stream) refillPending(img image.Image, p *pyramid, baseSide int) {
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
// pyramid's dimensions alone, so nothing is built to learn it.
func hypothesisBounds(img image.Image, p *pyramid, hyp streamHyp) image.Rectangle {
	b := img.Bounds()
	switch {
	case hyp.enlarged:
		return image.Rect(0, 0, enlargeFactor*b.Dx(), enlargeFactor*b.Dy())
	case p == nil:
		return image.Rect(0, 0, b.Dx(), b.Dy())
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
