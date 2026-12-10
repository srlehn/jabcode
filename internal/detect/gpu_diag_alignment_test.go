//go:build !js

package detect

import (
	"encoding/binary"
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/tables"
)

// TestAlignmentRectangleSpanInvertsTheDeviceRectangle holds the report's
// reading of a device rectangle to alignment_rects.wgsl's writing of it: for
// every side version with an alignment grid and every span of its cells, the
// module origin and size the shader writes lead back to the same cells.
func TestAlignmentRectangleSpanInvertsTheDeviceRectangle(t *testing.T) {
	for version := tables.FirstAlignmentVersion; version <= spec.MaxSideVersion; version++ {
		count := tables.APNum[version-1]
		pos := make([]int, count)
		for at := range pos {
			pos[at] = tables.APPos[version-1][at]
		}
		for first := 0; first < count-1; first++ {
			for last := first + 1; last < count; last++ {
				origin, size := alignmentRectangleExtent(first, last, pos)
				gotFirst, gotLast, ok := alignmentRectangleSpan(origin, size, pos)
				if !ok || gotFirst != first || gotLast != last {
					t.Fatalf("version %d cells %d..%d: origin %d size %d read back as %d..%d (%t)",
						version, first, last, origin, size, gotFirst, gotLast, ok)
				}
			}
		}
	}
}

// alignmentRectangleExtent is one axis of a rectangle as alignment_rects.wgsl
// writes it.
func alignmentRectangleExtent(first, last int, pos []int) (origin, size int) {
	size = pos[last] - pos[first] + 1
	origin = pos[first] - 1
	if first == 0 {
		size += spec.DistanceToBorder - 1
		origin = 0
	}
	if last == len(pos)-1 {
		size += spec.DistanceToBorder - 1
	}
	return origin, size
}

// TestParseAlignmentRecordOrdersRectanglesAsTheHost reads a hand-written
// device record: cells keep their found flags, a rectangle two cells share is
// reported once, and the widest comes first, as the host orders its blocks.
func TestParseAlignmentRecordOrdersRectanglesAsTheHost(t *testing.T) {
	const version = 6
	nAp := tables.APNum[version-1]
	pos := tables.APPos[version-1][:nAp]
	record := make([]byte, (gpuDiagAlignedWords-gpuDiagAlignIndirect)*4)
	put := func(index int, value int) {
		binary.LittleEndian.PutUint32(record[index*4:], uint32(value))
	}
	params := gpuDiagAlignParams - gpuDiagAlignIndirect
	cells := gpuDiagAlignCells - gpuDiagAlignIndirect
	rects := gpuDiagAlignRects - gpuDiagAlignIndirect
	put(gpuAlignIndirectState, gpuAlignStateReady)
	put(params+gpuAlignParamNAPX, nAp)
	put(params+gpuAlignParamNAPY, nAp)
	for at, p := range pos {
		put(params+gpuAlignParamAPPosX+at, p)
		put(params+gpuAlignParamAPPosY+at, p)
	}
	for cell := range nAp * nAp {
		if cell != nAp+1 {
			put(cells+cell*gpuAlignCellWords+gpuAlignCellFound, 1)
		}
	}
	writeRect := func(cell int, tl, br image.Point) {
		base := rects + cell*gpuAlignRectWords
		ox, sx := alignmentRectangleExtent(tl.X, br.X, pos)
		oy, sy := alignmentRectangleExtent(tl.Y, br.Y, pos)
		put(base+gpuAlignRectValid, 1)
		put(base+gpuAlignRectArea, (br.X-tl.X)*(br.Y-tl.Y))
		put(base+gpuAlignRectOriginX, ox)
		put(base+gpuAlignRectOriginY, oy)
		put(base+gpuAlignRectSizeX, sx)
		put(base+gpuAlignRectSizeY, sy)
	}
	// Cell (1,1) is missing, so the four cells around it widen to one shared
	// rectangle, and the far corner keeps its own.
	wide := AlignmentRectangle{TopLeft: image.Pt(0, 0), BottomRight: image.Pt(2, 2)}
	for _, cell := range []int{0, 1, nAp - 1, nAp} {
		writeRect(cell, wide.TopLeft, wide.BottomRight)
	}
	tight := AlignmentRectangle{TopLeft: image.Pt(nAp-2, nAp-2), BottomRight: image.Pt(nAp-1, nAp-1)}
	writeRect((nAp-1)*(nAp-1)-1, tight.TopLeft, tight.BottomRight)

	trace := parseAlignmentRecord(record)
	if !trace.Attempted || trace.Reason != "" || trace.Grid != image.Pt(nAp, nAp) {
		t.Fatalf("trace attempted %t reason %q grid %v", trace.Attempted, trace.Reason, trace.Grid)
	}
	if len(trace.Patterns) != nAp*nAp || trace.Patterns[nAp+1].FoundCount != 0 || trace.Patterns[0].FoundCount != 1 {
		t.Fatalf("cells %d, missing cell found %d", len(trace.Patterns), trace.Patterns[nAp+1].FoundCount)
	}
	if len(trace.Rectangles) != 2 || trace.Rectangles[0] != wide || trace.Rectangles[1] != tight {
		t.Fatalf("rectangles %v, want %v then %v", trace.Rectangles, wide, tight)
	}

	put(gpuAlignIndirectState, 0)
	if declined := parseAlignmentRecord(record); !declined.Attempted || declined.Reason == "" ||
		declined.Grid != (image.Point{}) || len(declined.Patterns) != 0 {
		t.Fatalf("a retry the device did not prepare reported %+v", declined)
	}
}
