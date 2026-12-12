//go:build !js

package detect

import (
	"image"
	"testing"

	"github.com/srlehn/vulki"
)

// rowFoldPass is one row pass over the current family's channel: the resident
// binarizer holding its compacted candidates and the frame it covers. The fold
// reads the candidate count from the device.
type rowFoldPass struct {
	resident *gpuResidentBinarizer
	frame    image.Point
	step     int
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
	if err := resident.kernels.compileFinderChains(); err != nil {
		t.Fatalf("compile finder chains: %v", err)
	}
	if err := resident.kernels.compileDirectionalFinderChain(); err != nil {
		t.Fatalf("compile directional finder chain: %v", err)
	}
	if err := input.Upload(bm.Pix); err != nil {
		t.Fatalf("upload row fold input: %v", err)
	}
	if _, _, _, err := resident.Binarize(
		input, width, height, nil, false, 1<<currentFamilySeekChannel,
	); err != nil {
		t.Fatalf("binarize with the device chain: %v", err)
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
	if err := pass.resident.sweepDirectionResident(
		pass.frame.X, pass.frame.Y, newScanDirection(90), pass.step,
	); err != nil {
		t.Fatalf("sweep 90 degrees: %v", err)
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
	return gpuDirectionalFoldSource(bindings, 0, capacity), func() { _ = bindings.Close() }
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
			[]gpuFinderFoldSource{row}, pass.frame, false, [4]bool{})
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
			[]gpuFinderFoldSource{row, vertical}, pass.frame, false, [4]bool{})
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
