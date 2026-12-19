//go:build jabcode_bsi && jabcode_non_iso_encode

package read

import (
	"fmt"
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// bsiRow encodes a BSI primary with a symbol on its left and one on its right,
// and a message that fills all three, no two of them alike. It returns where the
// side symbols lie.
func bsiRow(t *testing.T, module int) (code image.Image, payload []byte, left, right image.Rectangle) {
	t.Helper()
	for i := range 650 {
		payload = append(payload, byte(i*i>>3)^byte(i))
	}
	v := image.Pt(6, 6)
	code, err := encode.Run(encode.Config{
		Colors: 8, ModuleSize: module, Format: wire.EncodeBSI, SymbolNumber: 3,
		SymbolPositions: []int{0, 3, 4}, SymbolVersions: []image.Point{v, v, v}, SymbolECCLevels: []int{0, 0, 0},
	}, payload)
	if err != nil {
		t.Fatal(err)
	}
	side := code.Bounds().Dy()
	return code, payload, image.Rect(0, 0, side, side), image.Rect(2*side, 0, 3*side, side)
}

// TestStreamGivesTheBitsOfAPartlyReadBSICode covers the left and then the right
// symbol of a BSI code.
func TestStreamGivesTheBitsOfAPartlyReadBSICode(t *testing.T) {
	code, payload, left, right := bsiRow(t, 8)
	size := image.Pt(1920, 1080)
	for _, host := range []bool{false, true} {
		t.Run(fmt.Sprintf("device off %t", host), func(t *testing.T) {
			defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
			detect.SetGPURoutesDisabled(host)
			checkPartialLooks(t, wire.BSI, payload,
				coveredLook{framed(code, size, left), []int{0, 4}}, coveredLook{framed(code, size, right), []int{0, 3}})
		})
	}
}
