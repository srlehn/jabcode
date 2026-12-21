package jabcode

import (
	"image"

	"github.com/srlehn/jabcode/internal/read"
)

// Stream decodes successive images from one coherent frame sequence. Frames
// may come from a live camera, network video, or a decoded recording. Each
// frame has a fixed work budget: recent geometry is replayed first, unused
// search hypotheses carry forward, and the exhaustive single-image ladder is
// never entered implicitly. Four- and
// eight-colour primary-only symbols may also combine bounded, compatible
// module evidence across frames when no individual frame is sufficient.
// Consequently one frame can return a decode error even when the exhaustive
// Decode function would succeed; later frames can complete the bounded search
// or add the missing evidence.
//
// Stream automatically accepts every decoder capability compiled into the
// build. Optional finder signatures are classified inside the same image
// traversal, and compatible wire variants share the physical-family sample.
// Disabled capabilities add no stream route.
//
// What a frame's budget buys depends on where it is read. On the CPU the
// scheduler chooses at most one irreducible wire correction per frame. A GPU
// reads each scale the frame scans in at most one recorded batch per finder
// signature, which corrects every symbol outline it located there. The batch
// takes at most three submissions of recorded work, and before it records a
// part on a fresh context or after a failure on it, a submission that
// prepares the device caches. Where the batch reads nothing, the CPU's one
// correction is still available. The two can therefore succeed on different
// frames of one sequence, where Decode is held to the same outcome on both.
//
// The zero value is ready to use. A Stream is safe for concurrent use, and
// concurrent calls decode their frames in parallel: a frame is numbered when
// its call begins, so calls started in capture order number frames in capture
// order, and results can complete in any order. The GPU serves one frame's
// device step at a time, and a frame that finds it busy reads on the CPU
// instead of waiting. Called
// one frame at a time, results are deterministic for a given frame sequence
// read on the same hardware route; concurrent calls trade that for
// throughput, since which frame reads which retained state depends on timing.
// For isolated images or an exhaustive attempt use Decode.
type Stream struct {
	s read.Stream
}

// NewStream returns a Stream ready for its first frame.
func NewStream() *Stream { return &Stream{} }

// DecodeRoute selects where a Stream searches and reads camera frames.
type DecodeRoute = read.DecodeRoute

const (
	// DecodeAuto lets the stream use the GPU or CPU according to availability.
	DecodeAuto = read.DecodeAuto
	// DecodeGPU requires device search and correction. A device miss stays a
	// decode miss, and a device partial is returned without host retries.
	DecodeGPU = read.DecodeGPU
	// DecodeCPU reads on the host without acquiring a GPU session.
	DecodeCPU = read.DecodeCPU
)

// ErrGPUUnavailable indicates that a forced GPU frame could not run its
// device route. Use errors.Is to distinguish it from a completed GPU miss.
var ErrGPUUnavailable = read.ErrGPUUnavailable

// SetDecodeRoute selects the route for subsequent frames. Changing it clears
// retained search and correction state so a measurement starts on the selected
// route's own evidence. In-flight frames keep their selected route.
func (st *Stream) SetDecodeRoute(route DecodeRoute) error { return st.s.SetDecodeRoute(route) }

// LastReadOnGPU reports whether the GPU read the message of the frame that
// completed last. A frame the stream reads at the symbol position an earlier
// frame found is read on the CPU, as are frames without a GPU and frames that
// found it busy. It stands in for a per-frame report and is
// removed when that exists.
func (st *Stream) LastReadOnGPU() bool { return st.s.LastReadOnGPU() }

// Reset discards retained geometry, pending searches, and cross-frame evidence.
// Call it before reusing a Stream for a different coherent frame sequence.
func (st *Stream) Reset() { st.s.Reset() }

// Decode reads one frame within the stream's fixed work budget, reusing
// geometry and compatible evidence retained from earlier frames.
func (st *Stream) Decode(img image.Image) ([]byte, error) {
	return guardImage(func() ([]byte, error) { return st.s.Decode(img) })
}

// DecodeMessage reads one frame once and returns raw application data alongside
// its standards-facing reader transmission.
func (st *Stream) DecodeMessage(img image.Image) (Message, error) {
	return guardImage(func() (Message, error) {
		message, err := st.s.DecodeMessage(img)
		if err != nil {
			return Message{}, err
		}
		return publicMessage(message), nil
	})
}

// PartialError is the error of a frame whose docked code read only in part. It
// holds the bits of each symbol that did read.
type PartialError = read.PartialError

// SymbolPart is what one symbol of a partly read code carried.
type SymbolPart = read.SymbolPart
