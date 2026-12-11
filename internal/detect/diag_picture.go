package detect

import (
	"image"
	"image/color"
	"sync"
)

// DiagPictures holds the pictures one diagnosed read has downloaded, by their
// size and the digest the device took of them. A picture the device prepares
// whose digest is already held, or already being downloaded, is not downloaded
// again; the held picture stands in for it. The zero value is empty and ready
// to use.
type DiagPictures struct {
	mu   sync.Mutex
	held map[diagPictureKey]*diagPictureFetch
}

type diagPictureKey struct {
	size   image.Point
	digest [4]uint32
}

// diagPictureFetch is one key's download, its result valid once done is
// closed.
type diagPictureFetch struct {
	done    chan struct{}
	picture *image.NRGBA
	err     error
}

// get returns the picture held under key, or the one fetch downloads, which it
// then holds. Callers asking for a key whose download is under way wait for it
// rather than download it again. A failed download is not held, so a later
// caller tries again.
func (pictures *DiagPictures) get(key diagPictureKey, fetch func() (*image.NRGBA, error)) (*image.NRGBA, error) {
	pictures.mu.Lock()
	if held := pictures.held[key]; held != nil {
		pictures.mu.Unlock()
		<-held.done
		return held.picture, held.err
	}
	if pictures.held == nil {
		pictures.held = make(map[diagPictureKey]*diagPictureFetch)
	}
	f := &diagPictureFetch{done: make(chan struct{})}
	pictures.held[key] = f
	pictures.mu.Unlock()

	f.picture, f.err = fetch()
	if f.err != nil {
		pictures.mu.Lock()
		delete(pictures.held, key)
		pictures.mu.Unlock()
	}
	close(f.done)
	return f.picture, f.err
}

// DiagPictureMaxSide caps a written diagnostic picture's long side. A single
// read emits hundreds of stages, and a full-resolution phone capture at every
// one of them is what makes a diagnostic run unusable rather than merely
// large.
//
// The cap is deliberately high. These pictures are read to judge whether a
// mark sits on a module or beside it, so the reduction has to stay well clear
// of the module pitch: a 4032-pixel capture halves to 2016, where a ten-pixel
// module is still five pixels across. The reduction is by whole factors for
// the same reason - a fractional resample smears exactly the edges being
// judged.
const DiagPictureMaxSide = 2048

// DiagPictureFactor is the whole factor a width by height picture is
// box-averaged down by to fit DiagPictureMaxSide, one where it already fits.
func DiagPictureFactor(width, height int) int {
	long := max(width, height)
	if long <= DiagPictureMaxSide {
		return 1
	}
	return (long + DiagPictureMaxSide - 1) / DiagPictureMaxSide
}

// DiagDownscale box-averages img down to DiagPictureMaxSide on its long side,
// each output pixel the floor of the per-channel mean over its block, clipped
// at img's edge. It is the host's reduction of a picture the device did not
// prepare; diag_picture.wgsl reduces the ones it did the same way. Averaging
// rather than dropping samples keeps a one-module feature from vanishing at
// the reductions a capture needs, which is the whole point of looking at
// these.
func DiagDownscale(img image.Image) image.Image {
	b := img.Bounds()
	n := DiagPictureFactor(b.Dx(), b.Dy())
	if n == 1 {
		return img
	}
	w, h := (b.Dx()+n-1)/n, (b.Dy()+n-1)/n
	dst := image.NewNRGBA(image.Rect(0, 0, w, h))
	// Going through the image.Image interface for every source pixel of a
	// dozen-megapixel frame costs more than the encode it feeds.
	src, _ := img.(*image.NRGBA)
	at := func(x, y int) (uint32, uint32, uint32, uint32) {
		if src != nil {
			o := src.PixOffset(b.Min.X+x, b.Min.Y+y)
			p := src.Pix[o : o+4 : o+4]
			return uint32(p[0]), uint32(p[1]), uint32(p[2]), uint32(p[3])
		}
		cr, cg, cb, ca := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
		return cr >> 8, cg >> 8, cb >> 8, ca >> 8
	}
	for y := range h {
		for x := range w {
			var r, g, bl, a, count uint32
			for sy := y * n; sy < min((y+1)*n, b.Dy()); sy++ {
				for sx := x * n; sx < min((x+1)*n, b.Dx()); sx++ {
					cr, cg, cb, ca := at(sx, sy)
					r, g, bl, a = r+cr, g+cg, bl+cb, a+ca
					count++
				}
			}
			dst.SetNRGBA(x, y, color.NRGBA{
				uint8(r / count), uint8(g / count), uint8(bl / count), uint8(a / count),
			})
		}
	}
	return dst
}
