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
	"github.com/srlehn/jabcode/internal/encode"
)

// drawModules draws the block of r's modules that starts at module from and spans
// size, module pixels a module, turned by deg about its centre, which lands on at.
func drawModules(dst *image.NRGBA, r encode.Rendered, from, size image.Point, at core.PointF, module, deg float64) {
	sin, cos := math.Sincos(deg * math.Pi / 180)
	half := core.PointF{X: float64(size.X) / 2, Y: float64(size.Y) / 2}
	reach := int(math.Hypot(half.X, half.Y)*module) + 1
	for y := int(at.Y) - reach; y <= int(at.Y)+reach; y++ {
		for x := int(at.X) - reach; x <= int(at.X)+reach; x++ {
			dx, dy := float64(x)+0.5-at.X, float64(y)+0.5-at.Y
			mx := (dx*cos+dy*sin)/module + half.X
			my := (-dx*sin+dy*cos)/module + half.Y
			if mx < 0 || my < 0 || mx >= float64(size.X) || my >= float64(size.Y) || !image.Pt(x, y).In(dst.Bounds()) {
				continue
			}
			idx := int(r.Matrix[(from.Y+int(my))*r.SideSize.X+from.X+int(mx)])
			c := r.Palette[3*idx : 3*idx+3]
			dst.SetNRGBA(x, y, color.NRGBA{c[0], c[1], c[2], 255})
		}
	}
}

// strayCorner is a copy of one of the symbol's finder corners, the 7 by 7
// modules around a finder, drawn somewhere else in the frame.
type strayCorner struct {
	finder int // 0 to 3, clockwise from the top left
	at     core.PointF
	module float64
	deg    float64
}

// strayFrame draws the symbol at 8 pixels a module, turned by deg about centre,
// with the stray corners around it.
func strayFrame(r encode.Rendered, centre core.PointF, deg float64, strays ...strayCorner) *image.NRGBA {
	frame := image.NewNRGBA(image.Rect(0, 0, 700, 700))
	draw.Draw(frame, frame.Bounds(), image.White, image.Point{}, draw.Src)
	drawModules(frame, r, image.Point{}, r.SideSize, centre, 8, deg)
	for _, s := range strays {
		from := [4]image.Point{{}, {X: r.SideSize.X - 7}, r.SideSize.Sub(image.Pt(7, 7)), {Y: r.SideSize.Y - 7}}[s.finder]
		drawModules(frame, r, from, image.Pt(7, 7), s.at, s.module, s.deg)
	}
	return frame
}

func rowQuadSymbol(t *testing.T, payload string) encode.Rendered {
	t.Helper()
	r, err := encode.Render(encode.Config{
		Colors: 8, ModuleSize: 1, SymbolNumber: 1, SymbolVersions: []image.Point{{X: 4, Y: 4}},
	}, []byte(payload))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func streamReadsOnHost(t *testing.T, frame image.Image, payload string) {
	t.Helper()
	defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
	detect.SetGPURoutesDisabled(true)
	stream := &Stream{}
	defer stream.Close()
	data, err := stream.Decode(frame)
	if err != nil {
		t.Fatalf("a fresh stream does not read the frame: %v", err)
	}
	if want := isoPayload([]byte(payload)); !bytes.Equal(data, want) {
		t.Fatalf("read %q, want %q", data, want)
	}
}

// TestStreamKeepsARowQuadThatReads has a large stray FP2 beside an upright
// symbol outvote the real one on the image rows, so the rows' quad is
// inconsistent, and the sampler's consensus puts the real FP2 back. Two more
// stray corners, turned 15 degrees, let that direction assemble a consistent
// quad with one real corner, which samples a symbol of the wrong size. A stream
// that walks the directions before it samples the rows' quad publishes that one
// instead.
func TestStreamKeepsARowQuadThatReads(t *testing.T) {
	const payload = "the row quad reads despite a stray corner"
	r := rowQuadSymbol(t, payload)
	frame := strayFrame(r, core.PointF{X: 164, Y: 164}, 0,
		strayCorner{finder: 2, at: core.PointF{X: 480, Y: 560}, module: 16},
		strayCorner{finder: 2, at: core.PointF{X: 592, Y: 84}, module: 9, deg: 15},
		strayCorner{finder: 0, at: core.PointF{X: 292, Y: 384}, module: 9, deg: 15},
	)
	streamReadsOnHost(t, frame, payload)
}

// TestStreamRetriesDirectionsAfterAMisleadingRowQuad gives the rows three stray
// upright corners, one of them twice the size of the others, beside a symbol
// turned 30 degrees, which the rows do not see. The quad they complete samples
// no symbol, so the directions must still be walked. The top-left corner stays
// out: with the metadata beside it the strays would be a symbol of their own.
func TestStreamRetriesDirectionsAfterAMisleadingRowQuad(t *testing.T) {
	const payload = "a misleading row quad leaves the directions"
	r := rowQuadSymbol(t, payload)
	frame := strayFrame(r, core.PointF{X: 490, Y: 490}, 30,
		strayCorner{finder: 1, at: core.PointF{X: 280, Y: 60}, module: 8},
		strayCorner{finder: 2, at: core.PointF{X: 280, Y: 280}, module: 16},
		strayCorner{finder: 3, at: core.PointF{X: 60, Y: 280}, module: 8},
	)
	streamReadsOnHost(t, frame, payload)
}
