//go:build !js

package detect

import (
	"bytes"
	"image"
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

// TestGPUDiagPictureMatchesHostReduction holds the device's preparation of a
// picture to the host's: DiagDownscale of the same pixels, with alpha 255
// where the picture is opaque and the source's fourth byte is not alpha. The
// sizes cover a picture under the cap, one a whole factor over it, and ones
// whose last blocks are clipped by the edge in each direction.
func TestGPUDiagPictureMatchesHostReduction(t *testing.T) {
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
	rng := rand.New(rand.NewPCG(5, 6))
	for _, size := range []struct{ w, h int }{
		{37, 21},
		{2 * DiagPictureMaxSide, 4},
		{2*DiagPictureMaxSide + 3, 5},
		{7, 3*DiagPictureMaxSide + 1},
	} {
		for _, opaque := range []bool{false, true} {
			source := image.NewNRGBA(image.Rect(0, 0, size.w, size.h))
			for i := range source.Pix {
				source.Pix[i] = byte(rng.Uint32())
			}
			buffer, err := device.NewBuffer(uint64(len(source.Pix)))
			if err != nil {
				t.Fatalf("allocate picture: %v", err)
			}
			if err := buffer.Upload(source.Pix); err != nil {
				t.Fatalf("upload picture: %v", err)
			}
			recorder, err := device.NewRecorder()
			if err != nil {
				t.Fatalf("create recorder: %v", err)
			}
			got, release, err := recordDiagPicture(device, kernels, recorder, buffer, size.w, size.h, opaque)
			if err != nil {
				t.Fatalf("%dx%d record: %v", size.w, size.h, err)
			}
			if err := submitAndWait(recorder); err != nil {
				t.Fatalf("%dx%d prepare: %v", size.w, size.h, err)
			}
			release()
			_ = recorder.Close()
			_ = buffer.Close()
			if opaque {
				for i := 3; i < len(source.Pix); i += 4 {
					source.Pix[i] = 255
				}
			}
			want := DiagDownscale(source).(*image.NRGBA)
			if got.Rect != want.Rect || !bytes.Equal(got.Pix, want.Pix) {
				t.Fatalf("%dx%d opaque=%t: device picture %v differs from the host's %v",
					size.w, size.h, opaque, got.Rect, want.Rect)
			}
		}
	}
}
