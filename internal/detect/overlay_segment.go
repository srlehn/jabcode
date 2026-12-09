package detect

import (
	"image/color"

	"github.com/srlehn/jabcode/internal/core"
)

// OverlaySegment is one stroke of a diagnostic overlay the device draws over
// a frame it holds: a segment from A to B stamped with a filled
// Thickness-sided square at every whole-pixel step, in Color. A dot is a
// segment from a point to itself.
type OverlaySegment struct {
	A, B      core.PointF
	Thickness int
	Color     color.NRGBA
}
