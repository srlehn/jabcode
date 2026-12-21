package read

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"math"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestStreamReadsBentCodesOnTheHost shows a stream codes bent the way a lens
// bends them, with the device routes off. The finders still frame the code, but
// the modules between them sit off the one perspective the finders give, so
// only a sample along the alignment patterns corrects. Every frame must read,
// since a frame that finds the device busy has no other reader.
func TestStreamReadsBentCodesOnTheHost(t *testing.T) {
	defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
	detect.SetGPURoutesDisabled(true)
	var stream Stream
	defer func() { _ = stream.Close() }()
	for i, fill := range []byte{0x41, 0x42, 0x43} {
		payload := bytes.Repeat([]byte{0x00, 0x5c, fill, 0xff}, 300)
		frame := bend(encodeStreamTestSide(t, wire.EncodeISO23634, payload, 20), bentPixels)
		message, err := stream.DecodeMessage(frame)
		if err != nil {
			t.Fatalf("frame %d: %v", i, err)
		}
		if !bytes.Equal(message.Data, payload) {
			t.Fatalf("frame %d read as %d other bytes", i, len(message.Data))
		}
	}
}

// TestStreamHostScanForgetsTheDeviceVerdict leaves a frame the mark of a device
// batch that judged the level before, then has it read on the host. The batch's
// alignment retry was for that level, so this scan still needs its own.
func TestStreamHostScanForgetsTheDeviceVerdict(t *testing.T) {
	payload := bytes.Repeat([]byte{0x00, 0x5c, 0x44, 0xff}, 300)
	f := &streamFrame{s: &Stream{}, noGPU: true, deviceAligned: true}
	message, err := f.decodeMessage(bend(encodeStreamTestSide(t, wire.EncodeISO23634, payload, 20), bentPixels))
	if err != nil || !bytes.Equal(message.Data, payload) {
		t.Fatalf("the bent code did not read: %v", err)
	}
	if f.work.alignmentRetries != 1 {
		t.Errorf("%d alignment retries, want one", f.work.alignmentRetries)
	}
}

func TestStreamHostLocateCanAlignAfterDeviceSeedMiss(t *testing.T) {
	payload := bytes.Repeat([]byte{0x00, 0x5c, 0x44, 0xff}, 300)
	img := bend(encodeStreamTestSide(t, wire.EncodeISO23634, payload, 20), bentPixels)
	frame := newPreparedFrame(core.BitmapFromImage(img))
	f := &streamFrame{s: &Stream{}}
	capabilities := f.begin()
	family := detect.FinderFamilyCurrent

	// Hold a sampled device quad whose grid does not overlap this canvas.
	attempt := detect.PrimaryBatchAttempt{Side: image.Pt(97, 97)}
	for i, center := range []core.PointF{{X: -500, Y: -500}, {X: -50, Y: -500},
		{X: -50, Y: -50}, {X: -500, Y: -50}} {
		attempt.Patterns[i] = detect.FinderPattern{Center: center, ModuleSize: 5, Typ: i}
	}
	read := streamDeviceRead{sampled: true, family: family, attempt: attempt}
	src := img.Bounds().Size()
	if _, _, ok := f.readSeeded(frame, read, func(*finding) {}, src, capabilities); ok ||
		f.work.correctionChains != 0 {
		t.Fatal("the device seed did not leave the host free to locate")
	}
	var rf finding
	observed := f.observePreparedFrame(frame, &rf, capabilities, family.Mask())
	if observed == nil {
		t.Fatal("the host could not locate the bent code")
	}
	message, ok := f.finishStreamObservation(frame, observed, rf, src, capabilities)
	if !ok || !bytes.Equal(message.Data, payload) || f.work.alignmentRetries != 1 {
		t.Fatalf("the independently located quad did not read with alignment: %+v", f.work)
	}
}

// bentPixels is how far bend moves the code's center: most of a module of the
// five pixels encodeStreamTestSide draws, past what a module's sample tolerates.
const bentPixels = 4

// bend draws code on a white frame with its inside bowed sideways and down by up
// to shift pixels, not at all at the code's edges.
func bend(code image.Image, shift float64) image.Image {
	const margin = 40
	size := code.Bounds().Size()
	flat := image.NewNRGBA(image.Rect(0, 0, size.X+2*margin, size.Y+2*margin))
	draw.Draw(flat, flat.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(flat, image.Rectangle{Max: size}.Add(image.Pt(margin, margin)), code, image.Point{}, draw.Src)
	out := image.NewNRGBA(flat.Bounds())
	for y := range out.Rect.Dy() {
		for x := range out.Rect.Dx() {
			u, v := float64(x-margin)/float64(size.X), float64(y-margin)/float64(size.Y)
			bow := 0.0
			if u > 0 && u < 1 && v > 0 && v < 1 {
				bow = shift * math.Sin(math.Pi*u) * math.Sin(math.Pi*v)
			}
			out.SetNRGBA(x, y, bilinear(flat, float64(x)-bow, float64(y)-bow))
		}
	}
	return out
}

func bilinear(img *image.NRGBA, x, y float64) color.NRGBA {
	x0, y0 := math.Floor(x), math.Floor(y)
	fx, fy := x-x0, y-y0
	var sum [3]float64
	for _, c := range []struct{ dx, dy, w float64 }{
		{0, 0, (1 - fx) * (1 - fy)}, {1, 0, fx * (1 - fy)}, {0, 1, (1 - fx) * fy}, {1, 1, fx * fy},
	} {
		p := img.NRGBAAt(int(x0+c.dx), int(y0+c.dy))
		sum[0] += c.w * float64(p.R)
		sum[1] += c.w * float64(p.G)
		sum[2] += c.w * float64(p.B)
	}
	return color.NRGBA{R: uint8(sum[0] + .5), G: uint8(sum[1] + .5), B: uint8(sum[2] + .5), A: 255}
}
