//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/srlehn/jabcode/internal/wire"
)

func TestGPUSecondaryResultParsesBreadthFirstSymbol(t *testing.T) {
	variants := []wire.Variant{wire.BSI, wire.PreV2C}
	for _, variant := range variants {
		t.Run(variantName(variant), func(t *testing.T) {
			testGPUSecondaryResultParsesBreadthFirstSymbol(t, variant)
		})
	}
}

func testGPUSecondaryResultParsesBreadthFirstSymbol(t *testing.T, variant wire.Variant) {
	out := make([]byte, gpuPrimaryResultBatchBytes)
	one, ok := gpuSecondaryResultBytes(out, 0)
	if !ok {
		t.Fatal("secondary result pool is unavailable")
	}
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(one[index*4:], value)
	}
	put(0, gpuPrimaryResultMagic)
	put(1, gpuPrimaryResultVersion)
	put(gpuPrimaryResultMetaStatus, gpuMetadataStatusOK)
	put(gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
	put(gpuPrimaryResultNC, 2)
	put(gpuPrimaryResultColors, 8)
	put(gpuPrimaryResultVersionX, 1)
	put(gpuPrimaryResultVersionY, 1)
	put(gpuPrimaryResultECLX, 3)
	put(gpuPrimaryResultECLY, 7)
	put(gpuPrimaryResultPaletteLen, 8*2*3)
	put(gpuPrimaryResultNetBits, 3)
	put(gpuPrimaryResultSideX, 21)
	put(gpuPrimaryResultSideY, 21)
	put(gpuPrimaryResultProfile, gpuMetadataProfile(variant))
	put(gpuPrimaryResultSlot, gpuPrimaryResultFamilySlots)
	put(gpuPrimaryResultGeometry, 1)
	put(gpuPrimaryResultCorner, 0)
	put(gpuPrimaryResultDegrees, 0)
	put(gpuPrimaryResultPayload, 5)
	physical := make([]byte, 8*2*3)
	for index := range physical {
		physical[index] = byte(index + 1)
	}
	for index, value := range physical {
		word := gpuPrimaryResultHeaderWords + index/4
		shift := uint(index%4) * 8
		put(word, binary.LittleEndian.Uint32(one[word*4:])|uint32(value)<<shift)
	}
	for pattern := range 4 {
		base := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
		put(base, uint32(pattern))
		put(base+2, math.Float32bits(float32(10+pattern)))
		put(base+3, math.Float32bits(float32(20+pattern)))
		put(base+4, math.Float32bits(3))
		put(base+5, 1)
	}

	got, err := gpuSecondaryResults(out, gpuPrimaryResultFamilySlots, variant)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Index != 1 || got[0].HostIndex != 0 ||
		got[0].HostPosition != 0 || !bytes.Equal(got[0].Data, []byte{1, 0, 1}) ||
		len(got[0].Palette) != 8*4*3 {
		t.Fatalf("secondary result = %+v", got)
	}
}

func variantName(variant wire.Variant) string {
	if variant == wire.BSI {
		return "BSI"
	}
	return "PreV2C"
}
