package read

import (
	"bytes"
	"image"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestStreamConcurrentFramesReadOnlyTheirPayloads feeds one stream from
// several goroutines at once, with resets racing them. Under the race
// detector it checks that frames share the search state only under the
// stream's lock; in any run, that a frame reads only the payload it shows,
// never one a concurrent frame showed, and that clean frames still read.
func TestStreamConcurrentFramesReadOnlyTheirPayloads(t *testing.T) {
	payloadA := bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24)
	payloadB := bytes.Repeat([]byte{0x00, 0x5c, 0x42, 0x80}, 24)
	version := image.Pt(7, 7)
	cfg := encode.Config{
		Colors: 8, ModuleSize: 5, ECCLevel: spec.DefaultECCLevel,
		Format: wire.EncodeISO23634, Opaque: true, SymbolNumber: 1,
		SymbolPositions: []int{0}, SymbolVersions: []image.Point{version},
		SymbolECCLevels: []int{spec.DefaultECCLevel},
	}
	cleanA, err := encode.Run(cfg, payloadA)
	if err != nil {
		t.Fatalf("encode A: %v", err)
	}
	cleanB, err := encode.Run(cfg, payloadB)
	if err != nil {
		t.Fatalf("encode B: %v", err)
	}
	// shows is the payload each frame shows, nil for one that shows none.
	frames := []image.Image{
		cleanA,
		offsetFrame(cleanA, image.Pt(-17, 23)),
		deterministicNoise(image.Rect(0, 0, 301, 217), 3),
		cleanB,
		finderLikeFrame(image.Rect(13, -9, 332, 232)),
		offsetFrame(cleanB, image.Pt(31, -15)),
	}
	shows := [][]byte{payloadA, payloadA, nil, payloadB, nil, payloadB}
	for _, payload := range [][]byte{payloadA, payloadB} {
		for _, frame := range complementaryDamageFrames(t, payload) {
			frames = append(frames, frame)
			shows = append(shows, payload)
		}
	}

	const workers, rounds = 4, 3
	var stream Stream
	defer func() { _ = stream.Close() }()
	var reads atomic.Int32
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
					reads.Add(1)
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
	if reads.Load() == 0 {
		t.Fatal("no frame read")
	}
}

// TestStreamSimultaneousDuplicateFramesAllRead starts the same clean frame
// on several goroutines of a fresh stream at once, as frames of a code held
// still arrive while earlier ones are still decoding. The evidence group
// holds back a duplicate of evidence it carries, which is sound only once the
// frame that carried it in has finished its own correction; every copy must
// read.
func TestStreamSimultaneousDuplicateFramesAllRead(t *testing.T) {
	payload := bytes.Repeat([]byte{0x00, 0x5c, 0x41, 0xff}, 24)
	version := image.Pt(7, 7)
	clean, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: 5, ECCLevel: spec.DefaultECCLevel,
		Format: wire.EncodeISO23634, Opaque: true, SymbolNumber: 1,
		SymbolPositions: []int{0}, SymbolVersions: []image.Point{version},
		SymbolECCLevels: []int{spec.DefaultECCLevel},
	}, payload)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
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
