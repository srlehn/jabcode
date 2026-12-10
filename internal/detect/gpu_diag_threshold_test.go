//go:build !js

package detect

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
)

// TestGPUThresholdCompositeMatchesHostRendering holds the device's threshold
// picture to the one the host writes from the same masks: each channel's
// mask, expanded as the host expands it, in its own colour channel, opaque.
// The sizes include frames whose pixel count is not a multiple of the eight
// pixels one packed word carries.
func TestGPUThresholdCompositeMatchesHostRendering(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		if err := kernels.Close(); err != nil {
			t.Errorf("close GPU kernel set: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	rng := rand.New(rand.NewPCG(3, 4))
	for _, size := range []struct{ w, h int }{{1, 1}, {7, 3}, {17, 5}, {64, 64}, {129, 37}} {
		shape := core.Bitmap{Width: size.w, Height: size.h}
		packed := make([]byte, ((size.w*size.h+7)/8)*4)
		for i := range packed {
			packed[i] = byte(rng.Uint32())
		}
		masks, err := device.NewBuffer(uint64(len(packed)))
		if err != nil {
			t.Fatalf("allocate masks: %v", err)
		}
		if err := masks.Upload(packed); err != nil {
			t.Fatalf("upload masks: %v", err)
		}
		got, err := composeThresholdMasks(device, kernels, masks, size.w, size.h)
		_ = masks.Close()
		if err != nil {
			t.Fatalf("%dx%d compose: %v", size.w, size.h, err)
		}
		channels := unpackGPUBinarizerMasks(&shape, packed)
		want := make([]byte, size.w*size.h*4)
		for pixel := range size.w * size.h {
			copy(want[pixel*4:], []byte{
				channels[0].Pix[pixel], channels[1].Pix[pixel], channels[2].Pix[pixel], 255,
			})
		}
		if !bytes.Equal(got.Pix, want) {
			t.Fatalf("%dx%d device threshold picture differs from the host rendering", size.w, size.h)
		}
	}
}
