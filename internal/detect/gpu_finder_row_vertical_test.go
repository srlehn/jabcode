//go:build !js

package detect

import (
	"image"
	"testing"

	"github.com/srlehn/vulki"
)

// rowFoldPass is one summarized row pass: the resident binarizer that produced
// it and the frame it covers. count is zero for the resident-summary path: the
// fold reads the actual compacted count from the device.
//
// It scans the current family's channel alone on purpose. A pass that also
// scans the BSI channel is only summarized when that channel's chain ran too,
// which the untagged build does not compile, so a two-channel pass comes back
// as raw records and never reaches the fold this exercises.
type rowFoldPass struct {
	resident *gpuResidentBinarizer
	frame    image.Point
	step     int
	count    int
}

func rowFoldSession(t *testing.T, verify func(t *testing.T, pass rowFoldPass)) {
	t.Helper()
	const width, height = 360, 300
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	bm := chainParityBitmap(width, height, 21, true)
	input, err := device.NewBuffer(width * height * 4)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate row fold input: %v", err)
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
			t.Errorf("close row fold input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close row fold device: %v", err)
		}
	})
	// Both chains compile in the background, and a pass that beats the compiler
	// is summarized by neither. Compiling here makes every outcome below the
	// stage's rather than the compiler's.
	if err := resident.kernels.compileFinderChains(); err != nil {
		t.Fatalf("compile finder chains: %v", err)
	}
	if err := resident.kernels.compileDirectionalFinderChain(); err != nil {
		t.Fatalf("compile directional finder chain: %v", err)
	}
	if err := input.Upload(bm.Pix); err != nil {
		t.Fatalf("upload row fold input: %v", err)
	}
	_, hits, materialize, err := resident.Binarize(
		input, width, height, nil, false, 1<<currentFamilySeekChannel,
	)
	if err != nil {
		t.Fatalf("binarize with the device chain: %v", err)
	}
	if err := materialize(); err != nil {
		t.Fatalf("materialize device masks: %v", err)
	}
	if hits == nil || !hits.valid || !hits.chained(currentFamilySeekChannel) {
		t.Fatal("the pass did not run the current-family chain on the device")
	}
	if !hits.summaryOnDevice(currentFamilySeekChannel) {
		t.Fatal("the pass materialized its row summary before the fold")
	}
	verify(t, rowFoldPass{
		resident: resident,
		frame:    image.Pt(width, height),
		step:     finderRowStride(height, normalDetect),
	})
}

// rowSource is the row chain's compacted region, counted from the device
// summary. The resident batch builds the same region inside its own fold.
func (pass rowFoldPass) rowSource(t *testing.T) (gpuFinderFoldSource, func()) {
	t.Helper()
	lane, err := pass.resident.leadLaneLocked()
	if err != nil {
		t.Fatalf("take the lead finder lane: %v", err)
	}
	bindings, err := pass.resident.newFinderAssemblyCountBindings(
		lane,
		pass.resident.binarizer.rowCompacted, pass.resident.binarizer.rowSummary,
	)
	if err != nil {
		t.Fatalf("bind the row assembly: %v", err)
	}
	return gpuFinderFoldSource{
		Bindings:    bindings,
		Base:        currentFamilySeekChannel * gpuRowCompactCapacity,
		Count:       gpuRowCompactCapacity,
		Stride:      gpuRowCompactWords,
		DeviceCount: true,
		CountOffset: currentFamilySeekChannel*gpuRowSummaryWords + gpuRowSummaryCompacted,
		RequiredAt:  currentFamilySeekChannel*gpuRowSummaryWords + gpuRowSummaryOverflow,
		// A zero ceiling encodes that the overflow word must be zero.
		RequiredMax: 0,
	}, func() { _ = bindings.Close() }
}

// verticalSource is the column sweep's slot, swept here so the union below
// folds the two regions the resident batch folds together.
func (pass rowFoldPass) verticalSource(t *testing.T) (gpuFinderFoldSource, func()) {
	t.Helper()
	sweeps, err := pass.resident.ScanDirectionBatch(
		pass.frame.X, pass.frame.Y,
		[]scanDirection{newScanDirection(90)}, pass.step, currentFamilySeekChannel,
	)
	if err != nil {
		t.Fatalf("sweep 90 degrees: %v", err)
	}
	if len(sweeps) != 1 || !sweeps[0].resident {
		t.Fatal("the column sweep left nothing resident to fold")
	}
	lane, err := pass.resident.leadLaneLocked()
	if err != nil {
		t.Fatalf("take the lead finder lane: %v", err)
	}
	bindings, err := pass.resident.newFinderAssemblyCountBindings(
		lane,
		pass.resident.binarizer.dirBatchOutcomes, pass.resident.binarizer.dirBatchSummary,
	)
	if err != nil {
		t.Fatalf("bind the column assembly: %v", err)
	}
	capacity := gpuFinderDirectionalCapacity(pass.frame.X, pass.frame.Y)
	return gpuDirectionalFoldSource(bindings, sweeps[0].slot, capacity), func() { _ = bindings.Close() }
}

// TestGPUFinderVerticalSweepIsResident holds the fact the vertical rescan rests
// on: 90 degrees is an ordinary sweep direction. The production set covers
// [0,90) because of where the four finders sit relative to each other, not
// because the sweep machinery stops there, so a column sweep needs no kernel of
// its own - but that is a structural argument, and this is the measurement.
//
// It asserts the sweep comes back resident without materializing either its
// candidate count or counters. The following fold test is the behavioral gate
// for the device-held source itself.
func TestGPUFinderVerticalSweepIsResident(t *testing.T) {
	rowFoldSession(t, func(t *testing.T, pass rowFoldPass) {
		sweeps, err := pass.resident.ScanDirectionBatch(
			pass.frame.X, pass.frame.Y,
			[]scanDirection{newScanDirection(90)}, pass.step, currentFamilySeekChannel,
		)
		if err != nil {
			t.Fatalf("sweep 90 degrees: %v", err)
		}
		if len(sweeps) != 1 {
			t.Fatalf("sweeping one direction returned %d sweeps", len(sweeps))
		}
		if !sweeps[0].resident {
			t.Fatal("the column sweep came back with nothing resident to fold")
		}
		if sweeps[0].outcomes != 0 || sweeps[0].summarized {
			t.Fatalf("the column sweep materialized count=%d summarized=%v",
				sweeps[0].outcomes, sweeps[0].summarized)
		}
	})
}

// TestGPUFinderRowFoldCarriesCandidatesOnlyForATrace pins both halves of what
// the folded list is for. A tracing read gets it, because the finder overlay
// draws the population the selection chose from. An ordinary decode does not,
// because the list is close to a megabyte that would cross for nobody.
func TestGPUFinderRowFoldCarriesCandidatesOnlyForATrace(t *testing.T) {
	rowFoldSession(t, func(t *testing.T, pass rowFoldPass) {
		source, done := pass.rowSource(t)
		defer done()
		fold := func(mirror bool) gpuFinderFoldResult {
			t.Helper()
			if err := pass.resident.ResetFinderPools(); err != nil {
				t.Fatalf("reset finder pools: %v", err)
			}
			got, err := pass.resident.FoldFinderOutcomes(
				[]gpuFinderFoldSource{source}, pass.frame, false, [4]bool{}, mirror)
			if err != nil {
				t.Fatalf("fold the row pass (mirror=%v): %v", mirror, err)
			}
			if got.InvalidSource || got.Deferred > 0 || got.PoolDropped > 0 {
				t.Fatalf("the device declined a pass it chained itself (mirror=%v): %+v", mirror, got)
			}
			return got
		}
		if plain := fold(false); len(plain.Patterns) != 0 {
			t.Errorf("an ordinary fold carried %d candidates back, want none", len(plain.Patterns))
		}
		if traced := fold(true); len(traced.Patterns) == 0 {
			t.Fatal("a traced fold carried no candidates, so the overlay has nothing to draw")
		}
	})
}

// TestGPUFinderRowVerticalFoldKeepsEveryType holds the union fold to the one
// property adding a source cannot break: a type the row pass found must still
// be found once the column sweep's candidates fold in with it.
func TestGPUFinderRowVerticalFoldKeepsEveryType(t *testing.T) {
	rowFoldSession(t, func(t *testing.T, pass rowFoldPass) {
		row, doneRow := pass.rowSource(t)
		defer doneRow()
		if err := pass.resident.ResetFinderPools(); err != nil {
			t.Fatalf("reset finder pools: %v", err)
		}
		rows, err := pass.resident.FoldFinderOutcomes(
			[]gpuFinderFoldSource{row}, pass.frame, false, [4]bool{}, true)
		if err != nil {
			t.Fatalf("fold the row pass: %v", err)
		}
		if rows.InvalidSource || rows.Deferred > 0 || rows.PoolDropped > 0 {
			t.Fatalf("the device declined a pass it chained and compacted itself: %+v", rows)
		}
		vertical, doneVertical := pass.verticalSource(t)
		defer doneVertical()
		if err := pass.resident.ResetFinderPools(); err != nil {
			t.Fatalf("reset finder pools: %v", err)
		}
		// The row region comes first: the rescan adds behind the row pass's own
		// candidates and the fold counts them in the order it receives them.
		union, err := pass.resident.FoldFinderOutcomes(
			[]gpuFinderFoldSource{row, vertical}, pass.frame, false, [4]bool{}, true)
		if err != nil {
			t.Fatalf("fold the row pass with its column sweep: %v", err)
		}
		if union.InvalidSource || union.Deferred > 0 || union.PoolDropped > 0 {
			t.Fatalf("the device answered the row pass but declined it with the rescan: %+v", union)
		}
		for typ, found := range rows.TypeCount {
			if found > 0 && union.TypeCount[typ] == 0 {
				t.Errorf("type %d had %d row candidates and none after the rescan folded in: %v against %v",
					typ, found, union.TypeCount, rows.TypeCount)
			}
		}
	})
}
