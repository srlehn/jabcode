package detect

import (
	"image"
	"math"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

// findPatternInColor looks for an alignment pattern near where the grid puts it. A
// pattern is a core in a ring of six modules: cyan in
// yellow at a secondary's corners, yellow in cyan inside a symbol (apx).
// antiDiagonal tells which of the two diagonals the ring closes on.
//
// The walks along the channel masks need the core to survive thresholding. Below
// about five pixels a module it does not: a camera stores colour at half the
// resolution of brightness, so a single cyan module between yellow ones comes out
// green, which the red mask cannot tell from yellow. The ring keeps its colour,
// and six modules of it in place are rare enough in data to tell the pattern.
func findPatternInColor(bm *core.Bitmap, grid core.Perspective, at core.PointF, apType int, antiDiagonal bool) (FinderPattern, bool) {
	const (
		// The least a ring module must have of the ring's colour and the ring
		// must differ from the core, of the 255 of a pure colour. Data in a ring
		// module's place falls below it in all but the palette's likest colours.
		minRing, minContrast = 64, 64
		// The grid is seldom off by a module, so a likeness further out counts
		// for less: by this much for each module.
		distanceCost = 20
	)
	if !bm.HasPixels() || bm.Channels < 3 {
		return FinderPattern{}, false
	}
	center, right, below := grid.Warp(at), grid.Warp(core.Pt(at.X+1, at.Y)), grid.Warp(core.Pt(at.X, at.Y+1))
	u, v := core.Pt(right.X-center.X, right.Y-center.Y), core.Pt(below.X-center.X, below.Y-center.Y)
	place := func(x, y float64) core.PointF {
		return core.Pt(center.X+x*u.X+y*v.X, center.Y+x*u.Y+y*v.Y)
	}

	diagonal := 1.0
	if antiDiagonal {
		diagonal = -1
	}
	ring := [6]core.PointF{{X: -1}, {X: 1}, {Y: -1}, {Y: 1}, {X: -1, Y: -diagonal}, {X: 1, Y: diagonal}}

	// Yellow and cyan are each other's image with red and blue exchanged.
	lit, dark := 0, 2
	if apType == apx {
		lit, dark = 2, 0
	}
	judge := func(x, y float64) (score, weakest, contrast float64) {
		weakest = math.Inf(1)
		for _, m := range ring {
			c := meanModuleColor(bm, place, x+m.X, y+m.Y)
			likeness := min(c[lit], c[1]) - c[dark]
			weakest = min(weakest, likeness)
			contrast += likeness / float64(len(ring))
		}
		c := meanModuleColor(bm, place, x, y)
		contrast += min(c[dark], c[1]) - c[lit]
		return contrast + weakest - distanceCost*math.Hypot(x, y), weakest, contrast
	}

	// The first window holds nearly every pattern. The second is for the far
	// corner of an outer symbol, which a lens draws in by more.
	for _, reach := range [2]float64{1.5, 3} {
		var best core.PointF
		bestScore := math.Inf(-1)
		climb := func(reach, step float64) {
			from := best
			for y := -reach; y <= reach; y += step {
				for x := -reach; x <= reach; x += step {
					if score, _, _ := judge(from.X+x, from.Y+y); score > bestScore {
						best, bestScore = core.Pt(from.X+x, from.Y+y), score
					}
				}
			}
		}
		climb(reach, 0.5)
		for step := 0.25; step > 0.03; step /= 2 {
			climb(step, step)
		}
		if _, weakest, contrast := judge(best.X, best.Y); weakest >= minRing && contrast >= minContrast {
			return FinderPattern{
				Typ: apType, FoundCount: 1, Center: place(best.X, best.Y),
				ModuleSize: (math.Hypot(u.X, u.Y) + math.Hypot(v.X, v.Y)) / 2,
			}, true
		}
	}
	return FinderPattern{}, false
}

// SampleByPatternsInColor samples a symbol whose corner patterns and side are
// known along the alignment patterns inside it, found in the colours. One
// perspective through the corners alone puts the modules between them off by up
// to half a module where a lens bends a long symbol. It returns nil for a symbol
// that has no patterns inside or where none is found.
func SampleByPatternsInColor(bm *core.Bitmap, symbol *core.DecodedSymbol) *core.Bitmap {
	side := symbol.SideSize
	vx, vy := spec.SizeToVersion(side.X)-1, spec.SizeToVersion(side.Y)-1
	if vx < 0 || vy < 0 || vx >= len(tables.APNum) || vy >= len(tables.APNum) {
		return nil
	}
	corners := symbol.PatternPositions
	grid := core.PerspectiveTransform(corners[0], corners[1], corners[2], corners[3], side)
	columns, rows := tables.APNum[vx], tables.APNum[vy]
	patterns := make([]FinderPattern, columns*rows)
	found := false
	for y := range rows {
		for x := range columns {
			if (x == 0 || x == columns-1) && (y == 0 || y == rows-1) {
				corner := [2][2]int{{0, 1}, {3, 2}}[min(y, 1)][min(x, 1)]
				patterns[y*columns+x] = FinderPattern{Typ: corner, FoundCount: 1, Center: corners[corner], ModuleSize: symbol.ModuleSize}
				continue
			}
			at := core.Pt(float64(tables.APPos[vx][x])-0.5, float64(tables.APPos[vy][y])-0.5)
			// The encoder alternates the two diagonals across the grid.
			if ap, ok := findPatternInColor(bm, grid, at, apx, (x+y)%2 == 1); ok {
				patterns[y*columns+x], found = ap, true
			}
		}
	}
	if !found {
		return nil
	}
	sample := func(side image.Point, blocks []AlignmentBlock) *core.Bitmap {
		return SampleAlignmentBlocks(bm, side, blocks)
	}
	return sampleAlignmentRects(sample, patterns, patterns, symbol, nil, vx, vy, columns, rows)
}

// meanModuleColor averages the inner part of the module centered at (x, y), where
// place maps module positions to pixels. Its edges are left out because a
// neighbour's colour runs into them.
func meanModuleColor(bm *core.Bitmap, place func(x, y float64) core.PointF, x, y float64) (mean [3]float64) {
	offsets := [3]float64{-0.3, 0, 0.3}
	for _, dy := range offsets {
		for _, dx := range offsets {
			p := place(x+dx, y+dy)
			c := colorBetweenPixels(bm, p.X-0.5, p.Y-0.5)
			for i := range mean {
				mean[i] += c[i] / float64(len(offsets)*len(offsets))
			}
		}
	}
	return mean
}

// colorBetweenPixels interpolates the first three channels, with whole numbers at
// pixel centers. Outside the image it is black. The comparison is written so that
// a degenerate transform's NaN counts as outside.
func colorBetweenPixels(bm *core.Bitmap, x, y float64) (c [3]float64) {
	if !(x >= 0 && y >= 0 && x < float64(bm.Width-1) && y < float64(bm.Height-1)) {
		return c
	}
	ix, iy := int(x), int(y)
	fx, fy := x-float64(ix), y-float64(iy)
	upper := bm.Offset(ix, iy)
	lower := bm.Offset(ix, iy+1)
	for i := range c {
		a := float64(bm.Pix[upper+i])*(1-fx) + float64(bm.Pix[upper+bm.Channels+i])*fx
		b := float64(bm.Pix[lower+i])*(1-fx) + float64(bm.Pix[lower+bm.Channels+i])*fx
		c[i] = a*(1-fy) + b*fy
	}
	return c
}
