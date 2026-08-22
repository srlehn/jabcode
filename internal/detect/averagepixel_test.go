package detect

import (
	"testing"

	"github.com/srlehn/jabcode/internal/core"
)

// TestAveragePixelValueShortFinderSlice checks that averaging over the finder
// patterns tolerates fewer than four of them. A family-restricted decode route
// reaches this with an empty slice, and indexing the four slots unconditionally
// panicked there. The device twin in gpu_finder_preparer.go already bounded its
// index; this pins the host side to the same tolerance.
func TestAveragePixelValueShortFinderSlice(t *testing.T) {
	bm := core.NewBitmap(32, 32, 4)
	for i := range bm.Pix {
		bm.Pix[i] = 200
	}
	pattern := FinderPattern{FoundCount: 1, ModuleSize: 2}
	pattern.Center.X, pattern.Center.Y = 8, 8

	for _, n := range []int{0, 1, 2, 3, 4} {
		fps := make([]FinderPattern, n)
		for i := range fps {
			fps[i] = pattern
		}
		got := averagePixelValue(bm, fps)
		if n == 0 {
			if got != ([3]float32{}) {
				t.Errorf("no patterns: average = %v, want the zero value", got)
			}
			continue
		}
		if got[0] <= 0 || got[1] <= 0 || got[2] <= 0 {
			t.Errorf("%d patterns: average = %v, want every channel above zero", n, got)
		}
	}
}
