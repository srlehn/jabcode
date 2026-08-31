//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"image"
	"math"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
)

// TestGPUFinderBSIFoldMatchesHostSelection asks whether the resident fold graph
// can stand in for the BSI-era family's host accumulation and selection, which
// is what retiring that family's per-direction readback rests on.
//
// The BSI chain writes its outcomes in the same record format and into the same
// buffers the current family's chain uses, and the host consumer does what the
// fold does: keep survivors, merge them with saveFinderPattern, then select
// with no contextual types. This holds the device to that, over the compacted
// candidates the chain leaves where they lie.
func TestGPUFinderBSIFoldMatchesHostSelection(t *testing.T) {
	const width, height = 360, 300
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	bm := chainParityBitmap(width, height, 21, true)
	input, err := device.NewBuffer(width * height * 4)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate BSI fold input: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("new resident GPU binarizer: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close resident GPU binarizer: %v", err)
		}
		if err := input.Close(); err != nil {
			t.Errorf("close BSI fold input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close BSI fold device: %v", err)
		}
	})
	if err := resident.kernels.compileFinderChains(); err != nil {
		t.Fatalf("compile finder chains: %v", err)
	}
	if err := input.Upload(bm.Pix); err != nil {
		t.Fatalf("upload BSI fold input: %v", err)
	}
	_, hits, materialize, err := resident.Binarize(
		input, width, height, nil, false, 1<<bsiFamilySeekChannel,
	)
	if err != nil {
		t.Fatalf("binarize with the BSI chain: %v", err)
	}
	if err := materialize(); err != nil {
		t.Fatalf("materialize device masks: %v", err)
	}
	if hits == nil || !hits.valid || !hits.chained(bsiFamilySeekChannel) {
		t.Fatal("the pass did not run the BSI chain on the device")
	}

	// The host arm, exactly as processDirectionalBSIFamilyHits and
	// finishBSIFamilyScan build it from the same outcomes.
	var state primaryFamilyScan
	state.fps = make([]FinderPattern, maxFinderPatterns)
	for _, hit := range hits.hitsFor(bsiFamilySeekChannel) {
		outcome := hits.outcomes[hit.rec]
		if outcome.flags&chainFlagSurvivor == 0 {
			continue
		}
		fp := FinderPattern{
			Typ:        outcome.typ,
			ModuleSize: outcome.moduleSize,
			Center:     core.PointF{X: outcome.centerX, Y: outcome.centerY},
			FoundCount: 1,
			direction:  outcome.direction,
		}
		saveFinderPattern(&fp, state.fps, &state.total, state.typeCount[:])
		if state.total >= maxFinderPatterns-1 {
			break
		}
	}
	d := &PrimaryDetector{}
	var scan FinderFamilyScanStats
	var pre [4]FinderPattern
	wantMissing := d.selectBestPatternsFor(
		state.fps, state.total, state.typeCount[:], [4]bool{}, &scan, &pre,
	)

	lane, err := resident.leadLaneLocked()
	if err != nil {
		t.Fatalf("take the lead finder lane: %v", err)
	}
	bindings, err := resident.newFinderAssemblyCountBindings(
		lane, resident.binarizer.rowCompacted, resident.binarizer.rowSummary,
	)
	if err != nil {
		t.Fatalf("bind the BSI row assembly: %v", err)
	}
	defer func() { _ = bindings.Close() }()
	if err := resident.ResetFinderPools(); err != nil {
		t.Fatalf("reset finder pools: %v", err)
	}
	got, err := resident.FoldFinderOutcomes([]gpuFinderFoldSource{{
		Bindings:    bindings,
		Base:        bsiFamilySeekChannel * gpuRowCompactCapacity,
		Count:       gpuRowCompactCapacity,
		Stride:      gpuRowCompactWords,
		DeviceCount: true,
		CountOffset: bsiFamilySeekChannel*gpuRowSummaryWords + gpuRowSummaryCompacted,
		RequiredAt:  bsiFamilySeekChannel*gpuRowSummaryWords + gpuRowSummaryOverflow,
		RequiredMax: 0,
		// The BSI-era signature evaluates no source colour.
		NoSourceColorVerdict: true,
	}}, image.Pt(width, height), false, [4]bool{}, false)
	if err != nil {
		t.Fatalf("fold the BSI row pass: %v", err)
	}
	if got.InvalidSource || got.Deferred > 0 || got.PoolDropped > 0 {
		t.Fatalf("the device declined a BSI pass it chained itself: %+v", got)
	}

	if got.Selection.Missing != wantMissing {
		t.Fatalf("device missing = %d, host = %d", got.Selection.Missing, wantMissing)
	}
	for typ := range 4 {
		if got.TypeCount[typ] != state.typeCount[typ] {
			t.Errorf("type %d fold count: device %d, host %d",
				typ, got.TypeCount[typ], state.typeCount[typ])
		}
	}
	// The fold merges in f32 where the host accumulates in float64, so a centre
	// may differ in the last place; the gate is which pattern was selected, not
	// bit equality.
	const tolerance = 1e-2
	for typ := range 4 {
		want, have := scan.Selected[typ], got.Selection.Patterns[typ]
		if want == 0 {
			continue
		}
		host := state.fps[typ]
		if math.Abs(have.Center.X-host.Center.X) > tolerance ||
			math.Abs(have.Center.Y-host.Center.Y) > tolerance {
			t.Errorf("type %d selected centre: device (%v,%v), host (%v,%v)",
				typ, have.Center.X, have.Center.Y, host.Center.X, host.Center.Y)
		}
	}
}
