//go:build jabcode_bsi || jabcode_legacy

package detect

import (
	"testing"

	"github.com/srlehn/jabcode/internal/core"
)

// TestFindBSIFamilyAlignmentPatternShapeOnlyChannels holds the search to the
// never-panic contract over masks whose pixels never reached the host.
func TestFindBSIFamilyAlignmentPatternShapeOnlyChannels(t *testing.T) {
	channels := [3]*core.Bitmap{}
	for i := range channels {
		channels[i] = &core.Bitmap{Width: 64, Height: 64, Channels: 1}
	}
	got := findBSIFamilyAlignmentPattern(channels, 32, 32, 2, ap0, [3]byte{0, 0, 0})
	if got.Typ != -1 {
		t.Fatalf("alignment search found pattern %+v in channels without pixels", got)
	}
}
