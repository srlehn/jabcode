//go:build !js

package detect

import (
	"bytes"
	"image"
	"math/rand/v2"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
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
		got, err := composeThresholdMasks(device, kernels, masks, size.w, size.h, nil)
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
			got := prepareDiagPicture(t, device, kernels, source, opaque, nil)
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

// TestGPUDiagPictureDownloadsEachPictureOnce prepares, against one read's
// pictures, a picture, an equal one from another buffer and one that differs
// in a single pixel. The equal one is the held picture and is not downloaded;
// the differing one is downloaded and kept apart.
func TestGPUDiagPictureDownloadsEachPictureOnce(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		phaseprobe.Disable()
		if err := kernels.Close(); err != nil {
			t.Errorf("close GPU kernel set: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	rng := rand.New(rand.NewPCG(7, 8))
	first := image.NewNRGBA(image.Rect(0, 0, 301, 77))
	for i := range first.Pix {
		first.Pix[i] = byte(rng.Uint32())
	}
	equal := image.NewNRGBA(first.Rect)
	copy(equal.Pix, first.Pix)
	differs := image.NewNRGBA(first.Rect)
	copy(differs.Pix, first.Pix)
	differs.Pix[4*150]++

	var pictures DiagPictures
	phaseprobe.Enable()
	got := []*image.NRGBA{
		prepareDiagPicture(t, device, kernels, first, false, &pictures),
		prepareDiagPicture(t, device, kernels, equal, false, &pictures),
		prepareDiagPicture(t, device, kernels, differs, false, &pictures),
	}
	downloads := phaseprobe.SnapshotCounts()["download.diag_picture_test"].Ops
	phaseprobe.Disable()
	if downloads != 2 {
		t.Fatalf("%d pictures came down, want 2", downloads)
	}
	if got[1] != got[0] || got[2] == got[0] {
		t.Fatal("the equal picture was not the held one, or the differing one was")
	}
	if !bytes.Equal(got[0].Pix, first.Pix) || !bytes.Equal(got[2].Pix, differs.Pix) {
		t.Fatal("a downloaded picture differs from its source")
	}
}

// prepareDiagPicture uploads source and returns the device's preparation of
// it, recorded against pictures.
func prepareDiagPicture(
	t *testing.T,
	device *vulki.Device,
	kernels *gpuDecodeKernels,
	source *image.NRGBA,
	opaque bool,
	pictures *DiagPictures,
) *image.NRGBA {
	t.Helper()
	size := source.Rect.Size()
	buffer, err := device.NewBuffer(uint64(len(source.Pix)))
	if err != nil {
		t.Fatalf("allocate picture: %v", err)
	}
	defer buffer.Close()
	if err := buffer.Upload(source.Pix); err != nil {
		t.Fatalf("upload picture: %v", err)
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("create recorder: %v", err)
	}
	defer recorder.Close()
	recording, err := recordDiagPicture(
		device, kernels, recorder, buffer, size.X, size.Y, opaque, pictures, "download.diag_picture_test",
	)
	if err != nil {
		t.Fatalf("%v record: %v", size, err)
	}
	defer recording.release()
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("%v prepare: %v", size, err)
	}
	got, err := recording.finish()
	if err != nil {
		t.Fatalf("%v finish: %v", size, err)
	}
	return got
}
