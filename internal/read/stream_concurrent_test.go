package read

import (
	"bytes"
	"image"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestStreamConcurrentFramesReadOnlyTheirPayloads feeds one stream from
// several goroutines at once, with resets racing them. Under the race
// detector it checks that frames share the search state only under the
// stream's lock; in any run, that a frame reads only the payload it shows,
// never one a concurrent frame showed, and that every undamaged frame reads
// on every attempt, whatever the frames beside it left in the shared state.
func TestStreamConcurrentFramesReadOnlyTheirPayloads(t *testing.T) {
	frames, shows, undamaged := mixedStreamFrames(t)
	const workers, rounds = 4, 3
	var stream Stream
	defer func() { _ = stream.Close() }()
	reads := make([]atomic.Int32, len(frames))
	type wrongRead struct {
		frame int
		data  []byte
	}
	wrong := make(chan wrongRead, workers*rounds*len(frames))
	var wg sync.WaitGroup
	for worker := range workers {
		wg.Go(func() {
			for round := range rounds {
				for i := range frames {
					j := (i + worker + round) % len(frames)
					message, err := stream.DecodeMessage(frames[j])
					if err != nil {
						continue
					}
					reads[j].Add(1)
					if shows[j] == nil || !bytes.Equal(message.Data, shows[j]) {
						wrong <- wrongRead{j, message.Data}
					}
				}
			}
		})
	}
	wg.Go(func() {
		for range rounds {
			stream.Reset()
		}
	})
	wg.Wait()
	close(wrong)
	for w := range wrong {
		t.Errorf("frame %d read bytes it does not show: %x", w.frame, w.data)
	}
	for j := range undamaged {
		if got := reads[j].Load(); shows[j] != nil && got != workers*rounds {
			t.Errorf("undamaged frame %d read %d of %d times", j, got, workers*rounds)
		}
	}
}

// TestStreamCleanFramesReadAfterFailedCorrections reads the same frames one
// at a time in rotating order. The damaged frames spend failing corrections,
// which can move the stream's route order to another compiled wire
// interpretation; a clean ISO frame after them must still read every time.
func TestStreamCleanFramesReadAfterFailedCorrections(t *testing.T) {
	frames, shows, undamaged := mixedStreamFrames(t)
	const rounds = 3
	var stream Stream
	defer func() { _ = stream.Close() }()
	for round := range rounds {
		for i := range frames {
			j := (i + round) % len(frames)
			message, err := stream.DecodeMessage(frames[j])
			switch {
			case err == nil && (shows[j] == nil || !bytes.Equal(message.Data, shows[j])):
				t.Errorf("round %d: frame %d read bytes it does not show: %x", round, j, message.Data)
			case err != nil && j < undamaged && shows[j] != nil:
				t.Errorf("round %d: undamaged frame %d did not read: %v", round, j, err)
			}
		}
	}
}

// TestStreamReadsCurrentCCodes feeds a stream only current C-reference codes
// where the build reads them. The route order starts on ISO, which admits a C
// frame's metadata, and turns to the C interpretation after failed
// corrections; from there the ISO interpretation goes first only where its
// payload bits are plausible, so every later C frame reads. A byte alone in the
// largest symbol is nearly all zeros, which satisfy most parity checks under
// either interpretation.
func TestStreamReadsCurrentCCodes(t *testing.T) {
	if !currentCReadEnabled {
		t.Skip("current C-reference reading is not compiled")
	}
	for _, test := range []struct {
		name     string
		side     int
		payloads [][]byte
	}{
		{"filled", 7, [][]byte{
			bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24),
			bytes.Repeat([]byte{0x00, 0x5c, 0x42, 0x80}, 24),
		}},
		{"padded", 32, [][]byte{{0x41}, {0x42}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
			detect.SetGPURoutesDisabled(true)
			var codes []image.Image
			for _, payload := range test.payloads {
				codes = append(codes, encodeStreamTestSide(t, wire.EncodeCurrentC, payload, test.side))
			}
			var stream Stream
			defer func() { _ = stream.Close() }()
			const frames = 8
			firstRead := -1
			for i := range frames {
				message, err := stream.DecodeMessage(codes[i%2])
				switch {
				case err != nil && firstRead >= 0:
					t.Errorf("frame %d: C-reference code did not read after frame %d did: %v", i, firstRead, err)
				case err != nil:
				case !bytes.Equal(message.Data, test.payloads[i%2]) || message.Variant != wire.CurrentC:
					t.Errorf("frame %d: read %d bytes as %v, want the C-reference payload", i, len(message.Data), message.Variant)
				case firstRead < 0:
					firstRead = i
				}
			}
			if firstRead < 0 {
				t.Fatalf("no C-reference code read in %d frames", frames)
			}
		})
	}
}

// TestRestrictedStreamReadsNoOtherVariant shows a stream restricted to the C
// interpretation a clean ISO code, which it must leave unread.
func TestRestrictedStreamReadsNoOtherVariant(t *testing.T) {
	if !currentCReadEnabled {
		t.Skip("current C-reference reading is not compiled")
	}
	code := encodeStreamTestCode(t, wire.EncodeISO23634, bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24))
	stream := NewStreamOnly(wire.CurrentC)
	defer func() { _ = stream.Close() }()
	for i := range 4 {
		if message, err := stream.DecodeMessage(code); err == nil {
			t.Fatalf("frame %d read as %v", i, message.Variant)
		}
	}
}

// mixedStreamFrames is a frame set mixing two clean ISO codes, the same
// codes moved in the frame, frames showing no code, and complementary damaged
// frames of both codes that read only from pooled evidence. shows is the
// payload each frame shows, nil for one that shows none; the first undamaged
// frames read on their own.
func mixedStreamFrames(t *testing.T) (frames []image.Image, shows [][]byte, undamaged int) {
	t.Helper()
	payloadA := bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24)
	payloadB := bytes.Repeat([]byte{0x00, 0x5c, 0x42, 0x80}, 24)
	cleanA := encodeStreamTestCode(t, wire.EncodeISO23634, payloadA)
	cleanB := encodeStreamTestCode(t, wire.EncodeISO23634, payloadB)
	frames = []image.Image{
		cleanA,
		offsetFrame(cleanA, image.Pt(-17, 23)),
		deterministicNoise(image.Rect(0, 0, 301, 217), 3),
		cleanB,
		finderLikeFrame(image.Rect(13, -9, 332, 232)),
		offsetFrame(cleanB, image.Pt(31, -15)),
	}
	shows = [][]byte{payloadA, payloadA, nil, payloadB, nil, payloadB}
	undamaged = len(frames)
	for _, payload := range [][]byte{payloadA, payloadB} {
		for _, frame := range complementaryDamageFrames(t, payload) {
			frames = append(frames, frame)
			shows = append(shows, payload)
		}
	}
	return frames, shows, undamaged
}

func encodeStreamTestCode(t *testing.T, format wire.Encoding, payload []byte) image.Image {
	t.Helper()
	return encodeStreamTestSide(t, format, payload, 7)
}

func encodeStreamTestSide(t *testing.T, format wire.Encoding, payload []byte, side int) image.Image {
	t.Helper()
	version := image.Pt(side, side)
	img, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 5, ECCLevel: spec.DefaultECCLevel,
		Format: format, Opaque: true, SymbolNumber: 1,
		SymbolPositions: []int{0}, SymbolVersions: []image.Point{version},
		SymbolECCLevels: []int{spec.DefaultECCLevel},
	}, payload)
	if err != nil {
		t.Fatalf("encode %v: %v", format, err)
	}
	return img
}

// TestStreamSimultaneousDuplicateFramesAllRead starts the same clean frame
// on several goroutines of a fresh stream at once, as frames of a code held
// still arrive while earlier ones are still decoding. The evidence group
// holds back a duplicate of evidence it carries, which is sound only once the
// frame that carried it in has finished its own correction; every copy must
// read.
func TestStreamSimultaneousDuplicateFramesAllRead(t *testing.T) {
	payload := bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24)
	clean := encodeStreamTestCode(t, wire.EncodeISO23634, payload)
	const runs, copies = 20, 4
	var failed atomic.Int32
	for range runs {
		var stream Stream
		var start, wg sync.WaitGroup
		start.Add(1)
		for range copies {
			wg.Go(func() {
				start.Wait()
				message, err := stream.DecodeMessage(clean)
				if err != nil || !bytes.Equal(message.Data, payload) {
					failed.Add(1)
				}
			})
		}
		start.Done()
		wg.Wait()
	}
	if n := failed.Load(); n != 0 {
		t.Errorf("%d of %d simultaneous copies did not read", n, runs*copies)
	}
}

// TestStreamDecodeLetsImageMethodsUseTheStream decodes a frame whose Bounds
// method closes the stream, as a caller's image may run any code in its
// methods. The stream must call no method of the caller's image under its
// lock, or the frame deadlocks.
func TestStreamDecodeLetsImageMethodsUseTheStream(t *testing.T) {
	var stream Stream
	img := closingBoundsImage{deterministicNoise(image.Rect(0, 0, 301, 217), 3), &stream}
	done := make(chan struct{})
	go func() {
		_, _ = stream.DecodeMessage(img)
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Minute):
		t.Fatal("decode deadlocked on a Bounds method that uses the stream")
	}
}

type closingBoundsImage struct {
	*image.NRGBA
	s *Stream
}

func (c closingBoundsImage) Bounds() image.Rectangle {
	_ = c.s.Close()
	return c.NRGBA.Bounds()
}
