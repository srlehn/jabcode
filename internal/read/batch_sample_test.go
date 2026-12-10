package read

import (
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestBatchSampleReportsTheAlignmentRetryThatDecoded holds the report to the
// attempt the read published. An alignment retry shares its failed direct
// partner's finder centres, slot and geometry, so only its identity tells the
// two samples apart; the report must show the resample that produced the
// payload, not the direct sample that failed.
func TestBatchSampleReportsTheAlignmentRetryThatDecoded(t *testing.T) {
	side := image.Pt(21, 21)
	var patterns [4]detect.FinderPattern
	for i := range patterns {
		patterns[i] = detect.FinderPattern{Center: core.PointF{X: float64(10 + 100*(i%2)), Y: float64(10 + 100*(i/2))}, ModuleSize: 4}
	}
	direct := detect.PrimaryBatchAttempt{
		Variant: wire.ISO23634, Side: side, Patterns: patterns, Corner: detect.CornerFound, Slot: 0, Geometry: 0,
	}
	aligned := direct
	aligned.AlignmentRetry = true
	aligned.Corner = detect.CornerPooled
	grid := func() *core.Bitmap { return core.NewBitmap(side.X, side.Y, 4) }
	grids := map[detect.BatchGridKey]*core.Bitmap{
		direct.GridKey():  grid(),
		aligned.GridKey(): grid(),
	}
	for _, published := range []detect.PrimaryBatchAttempt{aligned, direct} {
		var f finding
		f.locateFromBatch(published, detect.FinderFamilyCurrent)
		detail := &DiagnosticAttempt{}
		recordBatchSample(detail, []detect.PrimaryBatchAttempt{direct, aligned}, grids, &f, wire.ISO23634.Mask())
		if detail.Sampled != grids[published.GridKey()] {
			t.Fatalf("published %+v reported the sample of another attempt", published.GridKey())
		}
		if detail.FinderCorner != published.Corner {
			t.Fatalf("published %+v reported corner %v", published.GridKey(), detail.FinderCorner)
		}
	}
}
