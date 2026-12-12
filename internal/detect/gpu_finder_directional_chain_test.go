//go:build !js

package detect

import (
	"cmp"
	"math"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/srlehn/vulki"
)

// TestGPUFinderDirectionalChainParity drives the production window and chain
// kernels, then compares the candidates, counters and seeds they leave with the
// serial host chain over the same raw records, source-colour signal included.
func TestGPUFinderDirectionalChainParity(t *testing.T) {
	const width, height = 360, 300
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	input, err := device.NewBuffer(width * height * 4)
	if err != nil {
		_ = device.Close()
		t.Fatalf("allocate directional chain input: %v", err)
	}
	resident, err := newGPUResidentBinarizerWithDevice(device, width, height)
	if err != nil {
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("new directional chain resident binarizer: %v", err)
	}
	if err := resident.kernels.compileDirectionalFinderChain(); err != nil {
		_ = resident.Close()
		_ = input.Close()
		_ = device.Close()
		t.Fatalf("compile directional finder chain: %v", err)
	}
	t.Cleanup(func() {
		if err := resident.Close(); err != nil {
			t.Errorf("close directional chain resident binarizer: %v", err)
		}
		if err := input.Close(); err != nil {
			t.Errorf("close directional chain input: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close directional chain device: %v", err)
		}
	})

	bm := chainParityBitmap(width, height, 31, true)
	if err := input.Upload(bm.Pix); err != nil {
		t.Fatalf("upload directional chain input: %v", err)
	}
	var retained atomic.Uint64
	resident.binarizer.onRetainedAllocation = func(delta uint64) { retained.Add(delta) }
	for _, printLevels := range []bool{false, true} {
		channels, _, materialize, err := resident.Binarize(
			input, width, height, nil, printLevels, 1<<currentFamilySeekChannel,
		)
		if err != nil {
			t.Fatalf("binarize directional chain fixture: %v", err)
		}
		if err := materialize(); err != nil {
			t.Fatalf("materialize directional chain masks: %v", err)
		}
		for _, degrees := range []float64{15, 45, 75} {
			direction := newScanDirection(degrees)
			// The host arm needs the raw hits, which the chain folds away.
			rawSweep, err := resident.binarizer.scanDirectionHits(
				width, height, direction, 3, currentFamilySeekChannel, printLevels, false,
			)
			if err != nil {
				t.Fatalf("scan directional raw at %.0f degrees: %v", degrees, err)
			}
			if len(rawSweep.hits) == 0 {
				t.Fatalf("directional raw scan at %.0f degrees produced no hits", degrees)
			}
			// The seed histogram accumulates across every scan, so it is emptied
			// here to leave the chained sweep below as its only contributor.
			if err := resident.ResetFinderPools(); err != nil {
				t.Fatalf("reset the seed histogram: %v", err)
			}
			sweep, err := resident.binarizer.scanDirectionHits(
				width, height, direction, 3, currentFamilySeekChannel, printLevels, true,
			)
			hits := sweep.hits
			if err != nil {
				t.Fatalf("scan directional chain at %.0f degrees: %v", degrees, err)
			}
			if len(hits) == 0 {
				t.Fatalf("directional chain at %.0f degrees produced no candidates", degrees)
			}
			if sweep.summary.rawHits != len(rawSweep.hits) {
				t.Fatalf("summary counted %d raw hits, the sweep produced %d",
					sweep.summary.rawHits, len(rawSweep.hits))
			}
			if len(hits) >= sweep.summary.rawHits {
				t.Fatalf("compaction kept %d of %d hits, which is no reduction",
					len(hits), sweep.summary.rawHits)
			}
			if !printLevels && degrees == 15 {
				want := uint64(gpuFinderDirectionalRetainedBytes(gpuFinderDirectionalCapacity(
					resident.binarizer.maxWidth, resident.binarizer.maxHeight,
				)))
				if got := retained.Load(); got != want {
					t.Fatalf("directional buffers charged %d bytes, want %d", got, want)
				}
			}
			outcomes := make([]finderChainOutcome, len(hits))
			for index, hit := range hits {
				outcomes[index] = hit.outcome
			}
			got, survivors := hostConsumeOutcomes(outcomes)
			var gotStats FinderPassStats
			gotStats.RawHits = sweep.summary.rawHits
			gotStats.BranchBlue, gotStats.BranchRed = sweep.summary.branchBlue, sweep.summary.branchRed
			gotStats.RedColor, gotStats.RedClassified = sweep.summary.redColor, sweep.summary.redClassified
			gotStats.CrossSurvivors = survivors
			histogram, err := resident.SeedHistogram()
			if err != nil {
				t.Fatalf("read the seed histogram: %v", err)
			}
			seeds := 0
			for _, count := range histogram[currentFamilySeekChannel*moduleSeedsBuckets:][:moduleSeedsBuckets] {
				seeds += int(count)
			}

			slices.SortFunc(rawSweep.hits, func(a, b finderDirHit) int {
				return cmp.Or(
					cmp.Compare(a.centre.Y, b.centre.Y),
					cmp.Compare(a.centre.X, b.centre.X),
					cmp.Compare(a.module, b.module),
				)
			})
			d := &PrimaryDetector{BM: bm, Ch: channels, Mode: normalDetect, printPass: printLevels}
			d.Stats.Passes = append(d.Stats.Passes, FinderPassStats{})
			want := newPrimaryFamilyScan()
			for _, hit := range rawSweep.hits {
				d.processDirectionalFamilyHit(direction, hit.centre, hit.module, &want)
				if want.done {
					break
				}
			}
			seedDrift := math.Abs(float64(seeds - d.seedModules.len()))
			if !chainCountersAgree(gotStats, d.Stats.Passes[0]) ||
				seedDrift > chainDecisionDriftRate*float64(d.seedModules.len()) ||
				!finderPatternsAgree(got.fps[:got.total], want.fps[:want.total]) ||
				!finderPatternsNearlyAgree(got.weak, want.weak) {
				t.Fatalf("directional chain differs at %.0f degrees, print=%t\nchain stats: %#v\nhost stats:  %#v\nchain seeds: %d\nhost seeds:  %d\nchain fps: %#v\nhost fps:  %#v\nchain weak: %#v\nhost weak:  %#v",
					degrees, printLevels, gotStats, d.Stats.Passes[0], seeds, d.seedModules.len(),
					got.fps[:got.total], want.fps[:want.total], got.weak, want.weak)
			}
		}
	}
}
