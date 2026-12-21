package read

import (
	"bytes"
	"image"
	"image/draw"
	"sync"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// displacedRow frames the docked row with its right symbol moved away from the
// primary by gap modules, past the reach of the colour search along the
// primary's grid but within the mask search's.
func displacedRow(t *testing.T, size image.Point, gap int) (intact, displaced *image.NRGBA, payload []byte) {
	t.Helper()
	const module = 6
	code, payload, _, right := dockedRow(t, module)
	intact = framed(code, size)
	displaced = framed(code, size)
	r := right.Add(size.Sub(code.Bounds().Size()).Div(2))
	piece := image.NewNRGBA(r)
	draw.Draw(piece, r, displaced, r.Min, draw.Src)
	draw.Draw(displaced, r, image.White, image.Point{}, draw.Src)
	draw.Draw(displaced, r.Add(image.Pt(gap*module, 0)), piece, r.Min, draw.Src)
	return intact, displaced, payload
}

// TestDockedSecondaryAsksForMasksOnlyWhereColoursMiss reads a docked code's
// secondaries with masks that count how often they are asked for. Where every
// corner shows in the colours none is; where a secondary sits off the primary's
// grid the masks are what recover it, and without them it does not read.
func TestDockedSecondaryAsksForMasksOnlyWhereColoursMiss(t *testing.T) {
	intact, displaced, payload := displacedRow(t, image.Pt(1280, 720), 5)
	for _, test := range []struct {
		name      string
		frame     *image.NRGBA
		withMasks bool
		reads     bool
	}{
		{"intact", intact, true, true},
		{"displaced", displaced, true, true},
		{"displaced without masks", displaced, false, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			canvas := newPreparedFrame(core.BitmapFromImage(test.frame))
			var rf finding
			observed := (&streamFrame{s: &Stream{}}).observePreparedFrame(canvas, &rf, wire.ISO23634.Mask(), detect.FinderFamilyCurrent.Mask())
			if observed == nil || correctPrimaryPayload(observed.primary, nil) != core.Success {
				t.Fatal("the primary does not read")
			}
			asked := 0
			masks := func() ([3]*core.Bitmap, bool) {
				asked++
				if !test.withMasks {
					return [3]*core.Bitmap{}, false
				}
				return canvas.masks()
			}
			tree := newDockedTree(observed.symbols[0])
			tree.read(func() *core.Bitmap { return canvas.bitmap }, masks)
			if tree.complete() != test.reads {
				t.Fatalf("%d symbols read, complete %t, want %t", len(tree.nodes), tree.complete(), test.reads)
			}
			if test.reads {
				message, ok := tree.message()
				if !ok || !bytes.Equal(message.Data, payload) {
					t.Fatal("the code does not read as encoded")
				}
			}
			if test.frame == intact && asked != 0 {
				t.Errorf("masks asked for %d times where every corner shows in the colours", asked)
			}
			if test.frame == displaced && asked == 0 {
				t.Error("the displaced secondary read without the masks, so this proves nothing")
			}
		})
	}
}

// TestConcurrentFramesKeepTheirOwnMasks reads frames that need the masks
// beside frames that do not, several at a time on one stream. Masks taken from
// another frame would put the displaced secondary where the intact frame has it.
func TestConcurrentFramesKeepTheirOwnMasks(t *testing.T) {
	defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
	detect.SetGPURoutesDisabled(true)
	intact, displaced, payload := displacedRow(t, image.Pt(1280, 720), 5)
	frames := []*image.NRGBA{intact, displaced}
	var stream Stream
	defer func() { _ = stream.Close() }()
	const workers, rounds = 4, 2
	var wg sync.WaitGroup
	for worker := range workers {
		wg.Go(func() {
			for round := range rounds {
				frame := (worker + round) % len(frames)
				message, err := stream.DecodeMessage(frames[frame])
				if err != nil || !bytes.Equal(message.Data, payload) {
					t.Errorf("worker %d round %d: frame %d did not read as encoded: %v", worker, round, frame, err)
				}
			}
		})
	}
	wg.Wait()
}
