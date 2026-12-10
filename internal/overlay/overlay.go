// Package overlay draws the diagnostic marks `--diag` writes over a frame: the
// finder and grid recipes and the primitives every other mark is drawn with.
// One recipe serves both routes. The CPU route draws into a host image, while
// the device route records the same marks as segments for the device to draw
// where its pixels already are, so a mark means the same on either.
package overlay

import (
	"image"
	"image/color"
	"math"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
)

// Canvas is what a recipe draws on. Every mark reduces to thick segments, and
// a dot is a segment from a point to itself.
type Canvas interface {
	Bounds() image.Rectangle
	Line(a, b core.PointF, th int, c color.NRGBA)
}

// Image draws on a host image.
type Image struct{ *image.NRGBA }

// Line draws a straight segment from a to b, stamping a filled th-sided square
// at every whole-pixel step so the stroke has no gaps at any angle.
func (dst Image) Line(a, b core.PointF, th int, c color.NRGBA) {
	steps := int(math.Hypot(b.X-a.X, b.Y-a.Y)) + 1
	for i := 0; i <= steps; i++ {
		t := float64(i) / float64(steps)
		dst.fill(int(a.X+t*(b.X-a.X)), int(a.Y+t*(b.Y-a.Y)), th, c)
	}
}

func (dst Image) fill(x, y, th int, c color.NRGBA) {
	b := dst.NRGBA.Bounds()
	for dy := -th / 2; dy <= th/2; dy++ {
		for dx := -th / 2; dx <= th/2; dx++ {
			px, py := x+dx, y+dy
			if px >= b.Min.X && px < b.Max.X && py >= b.Min.Y && py < b.Max.Y {
				dst.SetNRGBA(px, py, c)
			}
		}
	}
}

// Segments records marks for the device to draw. Later segments cover earlier
// ones, as later strokes do on a host image.
type Segments struct {
	Frame image.Rectangle
	List  []detect.OverlaySegment
}

// Bounds is the frame the segments are drawn over.
func (s *Segments) Bounds() image.Rectangle { return s.Frame }

// Line records one segment.
func (s *Segments) Line(a, b core.PointF, th int, c color.NRGBA) {
	s.List = append(s.List, detect.OverlaySegment{A: a, B: b, Thickness: th, Color: c})
}

// Overlay colours are picked off the eight module hues (which are the RGB cube
// corners), so annotations stay tellable from symbol content.
var (
	ColQuad = color.NRGBA{0, 255, 128, 255} // spring green
	ColGrid = color.NRGBA{255, 128, 0, 255} // orange
	ColType = [4]color.NRGBA{               // finder candidates by type
		{255, 128, 0, 255}, // FP0 orange
		{0, 255, 128, 255}, // FP1 spring green
		{255, 0, 128, 255}, // FP2 pink
		{128, 0, 255, 255}, // FP3 violet
	}
	// ColScan colours one quad per scan direction. The finder log names the
	// same colour per direction, which is what makes an outline in the image
	// traceable back to the direction and the gates that produced it.
	ColScan = [6]color.NRGBA{
		{255, 0, 0, 255},   // red
		{255, 255, 0, 255}, // yellow
		{0, 255, 255, 255}, // cyan
		{255, 0, 255, 255}, // magenta
		{0, 128, 255, 255}, // azure
		{128, 255, 0, 255}, // chartreuse
	}
	ColScanName = [6]string{"red", "yellow", "cyan", "magenta", "azure", "chartreuse"}
	// ColFinal is reserved for the quad sampling actually used, and is
	// deliberately not in the scan palette. A selection outline is a proposal;
	// only this one produced the grid in the neighbouring image, and reading a
	// proposal as the sampled quad has already caused one wrong diagnosis.
	ColFinal = color.NRGBA{255, 255, 255, 255} // white
)

// Stroke derives the overlay line thickness from the canvas size, so
// annotations stay visible on high-resolution captures.
func Stroke(b image.Rectangle) int {
	return max(2, max(b.Dx(), b.Dy())/500)
}

// Rect draws the outline of r.
func Rect(dst Canvas, r image.Rectangle, th int, c color.NRGBA) {
	tl := core.Pt(float64(r.Min.X), float64(r.Min.Y))
	tr := core.Pt(float64(r.Max.X-1), float64(r.Min.Y))
	br := core.Pt(float64(r.Max.X-1), float64(r.Max.Y-1))
	bl := core.Pt(float64(r.Min.X), float64(r.Max.Y-1))
	dst.Line(tl, tr, th, c)
	dst.Line(tr, br, th, c)
	dst.Line(br, bl, th, c)
	dst.Line(bl, tl, th, c)
}

// CrossMark draws a diagonal cross centred at p - diagonal so it stays
// tellable from the axis-aligned grid and box overlays.
func CrossMark(dst Canvas, p core.PointF, arm, th int, c color.NRGBA) {
	a := float64(arm)
	dst.Line(core.Pt(p.X-a, p.Y-a), core.Pt(p.X+a, p.Y+a), th, c)
	dst.Line(core.Pt(p.X-a, p.Y+a), core.Pt(p.X+a, p.Y-a), th, c)
}

// Circle draws a circle outline of radius r centred at p. The step keeps
// consecutive samples under a pixel apart so the outline stays closed at any
// radius the module size produces.
func Circle(dst Canvas, p core.PointF, r float64, th int, c color.NRGBA) {
	if r < 1 {
		return
	}
	steps := max(16, int(2*math.Pi*r))
	for i := range steps {
		a := 2 * math.Pi * float64(i) / float64(steps)
		dot := core.Pt(float64(int(p.X+r*math.Cos(a))), float64(int(p.Y+r*math.Sin(a))))
		dst.Line(dot, dot, th, c)
	}
}

// SquareAt is the axis-aligned box of half-extent r around p, which boxes a
// mark that would otherwise be one more ring among hundreds.
func SquareAt(p core.PointF, r float64) image.Rectangle {
	return image.Rect(int(p.X-r), int(p.Y-r), int(p.X+r)+1, int(p.Y+r)+1)
}

// FinderCoreRadius is how far a finder core reaches from its centre, in
// modules: three full layers plus the half module the centre sits in.
const FinderCoreRadius = 3.5

// QuadOutline draws a finder quad's perimeter in placement order - FP0
// top-left, FP1 top-right, FP2 bottom-right, FP3 bottom-left - and rings each
// corner at its own measured scale. The corner cross keeps its type colour, so
// one mark says both which direction found the quad and which finder it took
// that corner to be.
func QuadOutline(dst Canvas, quad []detect.FinderPattern, th int, c color.NRGBA) {
	// A selection with a hole in it has no perimeter worth drawing, but its
	// corners are still evidence: three true corners and one gap is the shape of
	// a direction that was discarded with the symbol under it.
	whole := true
	for i := range 4 {
		if quad[i].FoundCount == 0 {
			whole = false
		}
	}
	if whole {
		for i := range 4 {
			dst.Line(quad[i].Center, quad[(i+1)%4].Center, th, c)
		}
	}
	for _, p := range quad {
		if p.FoundCount == 0 {
			continue
		}
		Circle(dst, p.Center, p.ModuleSize*FinderCoreRadius, th, c)
		CrossMark(dst, p.Center, max(4*th, int(p.ModuleSize*2.5)), th, ColType[p.Typ&3])
	}
}

// Finders is one family's finder evidence for a pass: every candidate it
// generated, the quad it published, and the quad each scan direction offered
// with the matching per-direction stats.
type Finders struct {
	Cands []detect.FinderPattern
	Quad  []detect.FinderPattern
	Scans []detect.FinderScanTrace
	Stats []detect.FinderFamilyScanStats
	// Final is the quad the attempt actually sampled, which is not always one of
	// the selections above: recovery paths can replace it after selection ends.
	Final []detect.FinderPattern
}

// DrawFinders marks every finder candidate of the pass by a cross and a
// module-size circle coloured per type, plus one outline per scan direction
// that produced a quad.
//
// The circle is drawn at the 3.5 modules a finder core spans, so a measured
// module size that disagrees with the symbol is visible against the pattern
// itself rather than only as a number. That is what distinguishes a candidate
// sitting on background clutter from one on a real finder, and it is why the
// alternatives are drawn at all: a direction whose quad hugs the symbol while
// the published one cuts across it identifies a selection failure directly.
func DrawFinders(dst Canvas, o Finders) {
	th := Stroke(dst.Bounds())
	for _, c := range o.Cands {
		arm := max(3*th, int(c.ModuleSize*2.5))
		CrossMark(dst, c.Center, arm, th, ColType[c.Typ&3])
		Circle(dst, c.Center, c.ModuleSize*FinderCoreRadius, th, ColType[c.Typ&3])
	}
	drawn := false
	for _, sc := range o.Scans {
		if len(sc.Quad) != 4 || sc.Scan < 0 || sc.Scan >= len(o.Stats) {
			continue
		}
		st := o.Stats[sc.Scan]
		col := ColScan[sc.Scan%len(ColScan)]
		// The published quad is the one the pass acted on, so it is drawn
		// heavier; every other outline is an alternative that existed and lost.
		w := th
		if st.Published {
			w = th + 2
			drawn = true
		}
		// A corner the outvoted-type prune deleted is boxed where it stood. This
		// is the difference between "that corner was never found" and "it was
		// found and discarded for being rarer than the others", which the
		// selection numbers alone cannot separate. The centre test matters as
		// much as the count: a pruned corner can be replaced by an interpolated
		// estimate somewhere else entirely, and that reads as present.
		for t := range 4 {
			if t < len(sc.Pre) && sc.Pre[t].FoundCount > 0 &&
				(sc.Quad[t].FoundCount == 0 || sc.Quad[t].Center != sc.Pre[t].Center) {
				p := sc.Pre[t]
				Circle(dst, p.Center, p.ModuleSize*FinderCoreRadius, w, col)
				Rect(dst, SquareAt(p.Center, p.ModuleSize*FinderCoreRadius), w, col)
				CrossMark(dst, p.Center, max(4*w, int(p.ModuleSize*2.5)), w, ColType[t])
			}
		}
		QuadOutline(dst, sc.Quad, w, col)
	}
	// Without a trace, or where the row walk published without a directional
	// scan, the published quad is all there is.
	if !drawn && len(o.Quad) == 4 {
		QuadOutline(dst, o.Quad, th+2, ColQuad)
	}
	// Drawn last and heaviest: this is the one the grid and sampled images came
	// from, and every other outline on this frame is a proposal that did not.
	if len(o.Final) == 4 {
		QuadOutline(dst, o.Final, th+3, ColFinal)
	}
}

// DrawAlignment marks an alignment resample: the expected pattern positions,
// the patterns found and the alignment-grid rectangles its blocks were
// sampled from.
func DrawAlignment(dst Canvas, trace *detect.AlignmentTrace) {
	th := Stroke(dst.Bounds())
	for _, p := range trace.Expected {
		arm := max(3*th, int(p.ModuleSize*2))
		CrossMark(dst, p.Center, arm, th, ColGrid)
	}
	for _, p := range trace.Patterns {
		if p.FoundCount <= 0 {
			continue
		}
		arm := max(4*th, int(p.ModuleSize*2.5))
		CrossMark(dst, p.Center, arm, th+1, ColQuad)
	}
	if trace.Grid.X <= 0 {
		return
	}
	for _, r := range trace.Rectangles {
		tl := r.TopLeft.Y*trace.Grid.X + r.TopLeft.X
		tr := r.TopLeft.Y*trace.Grid.X + r.BottomRight.X
		br := r.BottomRight.Y*trace.Grid.X + r.BottomRight.X
		bl := r.BottomRight.Y*trace.Grid.X + r.TopLeft.X
		if tl < 0 || tr < 0 || br < 0 || bl < 0 ||
			tl >= len(trace.Patterns) || tr >= len(trace.Patterns) ||
			br >= len(trace.Patterns) || bl >= len(trace.Patterns) {
			continue
		}
		q := [4]core.PointF{
			trace.Patterns[tl].Center, trace.Patterns[tr].Center,
			trace.Patterns[br].Center, trace.Patterns[bl].Center,
		}
		for i := range 4 {
			dst.Line(q[i], q[(i+1)%4], th, ColType[2])
		}
	}
}

// DrawChannelOffsets marks the sparse per-channel sample positions of
// print-aware sampling. Red uses a horizontal mark, green a vertical mark and
// blue a diagonal cross, so coincident zero-offset positions remain visible.
func DrawChannelOffsets(dst Canvas, pt core.Perspective, side image.Point, delta [3]core.PointF) {
	th := max(1, Stroke(dst.Bounds())/2)
	arm := max(2, th*2)
	stride := max(1, max(side.X, side.Y)/16)
	cols := [3]color.NRGBA{{255, 0, 0, 255}, {0, 255, 0, 255}, {0, 96, 255, 255}}
	for y := 0; y < side.Y; y += stride {
		for x := 0; x < side.X; x += stride {
			p := pt.Warp(core.Pt(float64(x)+0.5, float64(y)+0.5))
			for c := range 3 {
				q := core.Pt(p.X+delta[c].X, p.Y+delta[c].Y)
				dst.Line(p, q, th, cols[c])
				a := float64(arm)
				switch c {
				case 0:
					dst.Line(core.Pt(q.X-a, q.Y), core.Pt(q.X+a, q.Y), th, cols[c])
				case 1:
					dst.Line(core.Pt(q.X, q.Y-a), core.Pt(q.X, q.Y+a), th, cols[c])
				case 2:
					CrossMark(dst, q, arm, th, cols[c])
				}
			}
		}
	}
}

// DrawGrid marks the module grid warped through the same transform sampling
// uses; a misaligned grid shows a bad quad or side size immediately.
func DrawGrid(dst Canvas, pt core.Perspective, side image.Point) {
	th := max(1, Stroke(dst.Bounds())/2)
	// Perspective bends module rows/columns, so each grid line is drawn as a
	// polyline through every module boundary rather than one segment.
	for x := 0; x <= side.X; x++ {
		prev := pt.Warp(core.Pt(float64(x), 0))
		for y := 1; y <= side.Y; y++ {
			p := pt.Warp(core.Pt(float64(x), float64(y)))
			dst.Line(prev, p, th, ColGrid)
			prev = p
		}
	}
	for y := 0; y <= side.Y; y++ {
		prev := pt.Warp(core.Pt(0, float64(y)))
		for x := 1; x <= side.X; x++ {
			p := pt.Warp(core.Pt(float64(x), float64(y)))
			dst.Line(prev, p, th, ColGrid)
			prev = p
		}
	}
}
