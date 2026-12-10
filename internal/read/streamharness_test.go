//go:build jabharness

package read

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math/rand"
	"testing"
	"time"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/testutil"
)

// TestStreamHarness measures what the previous-frame prior is worth on
// synthetic hand-held preview streams: the same rotated symbol re-rendered
// over a sequence of frames with per-frame angle jitter, position drift and
// sensor noise. Every sequence is decoded twice - fresh through Decode, as
// if each frame were an isolated image, and through one Stream carrying its
// prior across frames - and the table reports per-frame wall time and the
// success count for both. Two regimes: a steady clearly-rotated hand, where
// the winning hypothesis is stable and the prior should carry every frame,
// and a sequence at the row-walk detection boundary, where the winner flickers
// between the row walk and a turned scan and every flip costs a prior miss
// plus a full re-search - the prior's adversarial case.
//
//	go test -tags jabharness -run TestStreamHarness -v ./internal/read
func TestStreamHarness(t *testing.T) {
	payload := []byte("stream harness: previous-frame hypothesis reuse 0123456789")
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, payload)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	wantPayload := isoPayload(payload)

	const frameCount = 24
	sequences := []struct {
		name         string
		base, jitter float64
	}{
		{"steady-30deg", 30, 1.5},
		{"boundary-26deg", 26, 2},
	}
	for _, seq := range sequences {
		rng := rand.New(rand.NewSource(1))
		frames := make([]image.Image, frameCount)
		for i := range frames {
			angle := seq.base + seq.jitter*rng.Float64()
			rot := testutil.RotateImage(symbol, angle)
			frame := image.NewNRGBA(image.Rect(0, 0, 1280, 960))
			draw.Draw(frame, frame.Bounds(), image.NewUniform(color.NRGBA{R: 212, G: 212, B: 212, A: 255}), image.Point{}, draw.Src)
			off := image.Pt(320+i*4+int(6*rng.Float64()), 200+i*3+int(6*rng.Float64()))
			draw.Draw(frame, rot.Bounds().Add(off), rot, image.Point{}, draw.Over)
			frames[i] = gaussianNoise(frame, 8, rng)
		}

		decodeAll := func(decode func(image.Image) ([]byte, error)) (times []time.Duration, oks []bool, okCount int) {
			times = make([]time.Duration, len(frames))
			oks = make([]bool, len(frames))
			for i, f := range frames {
				start := time.Now()
				out, err := decode(f)
				times[i] = time.Since(start)
				if err == nil {
					if !bytes.Equal(out, wantPayload) {
						t.Fatalf("%s frame %d: wrong payload %q", seq.name, i, out)
					}
					oks[i] = true
					okCount++
				}
			}
			return times, oks, okCount
		}

		freshTimes, _, freshOK := decodeAll(Decode)
		var s Stream
		streamTimes, streamOKs, streamOK := decodeAll(s.Decode)
		// A live stream holds the process's device workspace, which the next
		// sequence's fresh decodes wait for.
		if err := s.Close(); err != nil {
			t.Fatalf("%s: close stream: %v", seq.name, err)
		}

		stats := func(times []time.Duration) (mean, worst time.Duration) {
			var sum time.Duration
			for _, d := range times {
				sum += d
				worst = max(worst, d)
			}
			return sum / time.Duration(len(times)), worst
		}
		freshMean, freshWorst := stats(freshTimes)
		streamMean, streamWorst := stats(streamTimes)

		var report bytes.Buffer
		fmt.Fprintf(&report, "%-8s %10s %10s %8s\n", "decoder", "mean", "worst", "ok")
		fmt.Fprintf(&report, "%-8s %10s %10s %5d/%2d\n", "fresh", freshMean.Round(time.Millisecond), freshWorst.Round(time.Millisecond), freshOK, frameCount)
		fmt.Fprintf(&report, "%-8s %10s %10s %5d/%2d\n", "stream", streamMean.Round(time.Millisecond), streamWorst.Round(time.Millisecond), streamOK, frameCount)
		t.Logf("stream harness %s (%d frames, 1280x960, noise sd 8):\n%s", seq.name, frameCount, report.String())

		// Sequence contract for the bounded scheduler: it deliberately does
		// less work per frame than the exhaustive single-image decoder and
		// banks a hard frame for the next one, so per-frame success parity
		// with fresh decoding is NOT required (the fresh column stays as the
		// informational comparator). What binds instead: the stream locks
		// within a small declared frame budget, recovers from any miss
		// within the same budget, and never returns a wrong payload (the
		// wrong-payload check is inside decodeAll).
		const lockBudget = 3
		firstLock := -1
		for i, ok := range streamOKs {
			if ok {
				firstLock = i
				break
			}
		}
		if firstLock == -1 || firstLock >= lockBudget {
			t.Errorf("%s: stream first lock at frame %d, budget %d", seq.name, firstLock, lockBudget)
		}
		missRun := 0
		for i := max(firstLock, 0); i < len(streamOKs); i++ {
			if streamOKs[i] {
				missRun = 0
				continue
			}
			if missRun++; missRun >= lockBudget {
				t.Errorf("%s: stream lost the lock for %d consecutive frames around frame %d", seq.name, missRun, i)
			}
		}
		_ = freshOK
	}
}
