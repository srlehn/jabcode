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
// two samples apart. The report lays them out as the staged route did: the
// direct sample as the attempt's sample, and a published retry's resample as
// the matrix of the alignment search beside it.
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
	diagnostics := detect.BatchDiagnostics{
		Grids: map[detect.BatchGridKey]*core.Bitmap{
			direct.GridKey():  grid(),
			aligned.GridKey(): grid(),
		},
		Alignments: map[detect.BatchGridKey]*detect.AlignmentTrace{
			aligned.GridKey(): {Attempted: true, Grid: image.Pt(2, 2)},
		},
	}
	for _, published := range []detect.PrimaryBatchAttempt{aligned, direct} {
		var f finding
		f.locateFromBatch(published, detect.FinderFamilyCurrent)
		f.payload = &Message{}
		detail := &DiagnosticAttempt{}
		recordBatchSample(detail, []detect.PrimaryBatchAttempt{direct, aligned}, diagnostics, &f, wire.ISO23634.Mask())
		if detail.Sampled != diagnostics.Grids[direct.GridKey()] {
			t.Fatalf("published %+v reported a sample other than the direct one", published.GridKey())
		}
		if detail.FinderCorner != published.Corner {
			t.Fatalf("published %+v reported corner %v", published.GridKey(), detail.FinderCorner)
		}
		switch {
		case !published.AlignmentRetry && len(detail.Alignments) != 0:
			t.Fatalf("published direct attempt reported %d alignment searches", len(detail.Alignments))
		case published.AlignmentRetry && (len(detail.Alignments) != 1 ||
			detail.Alignments[0].Matrix != diagnostics.Grids[aligned.GridKey()]):
			t.Fatalf("published retry did not report its own resample beside the direct sample")
		}
	}
	if diagnostics.Alignments[aligned.GridKey()].Matrix != nil {
		t.Fatal("the report wrote its matrix into the batch's own trace")
	}
}

func TestFailedBatchSampleReportsBothWireInterpretations(t *testing.T) {
	capabilities := wire.ISO23634.Mask() | wire.CurrentC.Mask()
	variants, count := currentObservationVariants(capabilities)
	if count != 2 {
		t.Skip("requires both current-family wire interpretations")
	}
	side := image.Pt(21, 21)
	grid := core.NewBitmap(side.X, side.Y, 4)
	diagnostics := detect.BatchDiagnostics{Grids: make(map[detect.BatchGridKey]*core.Bitmap)}
	attempts := make([]detect.PrimaryBatchAttempt, count)
	for slot, variant := range variants[:count] {
		attempt := detect.PrimaryBatchAttempt{
			Family: detect.FinderFamilyCurrent, Variant: variant, Side: side, Slot: slot,
		}
		attempts[slot] = attempt
		diagnostics.Grids[attempt.GridKey()] = grid
	}
	var f finding
	publishBatchGeometry(&f, attempts, detect.FinderFamilyCurrent)
	detail := &DiagnosticAttempt{}
	recordBatchSample(detail, attempts, diagnostics, &f, capabilities)
	if len(detail.Primary) != count {
		t.Fatalf("reported %d primary walks, want %d", len(detail.Primary), count)
	}
	for slot, variant := range variants[:count] {
		if got := detail.Primary[slot].Symbol.WireVariant; got != variant {
			t.Errorf("wire interpretation %d = %v, want %v", slot, got, variant)
		}
	}
}
