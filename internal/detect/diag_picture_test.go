package detect

import (
	"errors"
	"image"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

// TestDiagPicturesShareAnOverlappingFetch checks that a request for a picture
// whose download is still under way waits for it instead of downloading the
// picture again, and that a failed download is not held.
func TestDiagPicturesShareAnOverlappingFetch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var pictures DiagPictures
		key := diagPictureKey{size: image.Pt(2, 1), digest: [4]uint32{1, 2, 3, 4}}
		release := make(chan struct{})
		var fetches atomic.Int32
		fetch := func() (*image.NRGBA, error) {
			fetches.Add(1)
			<-release
			return image.NewNRGBA(image.Rect(0, 0, 2, 1)), nil
		}
		var got [2]*image.NRGBA
		var group sync.WaitGroup
		for i := range got {
			group.Go(func() {
				picture, err := pictures.get(key, fetch)
				if err != nil {
					t.Errorf("request %d: %v", i, err)
				}
				got[i] = picture
			})
		}
		synctest.Wait()
		close(release)
		group.Wait()
		if n := fetches.Load(); n != 1 {
			t.Fatalf("%d downloads for one picture, want 1", n)
		}
		if got[0] == nil || got[0] != got[1] {
			t.Fatal("the overlapping requests did not share the downloaded picture")
		}

		failed := diagPictureKey{size: image.Pt(1, 1)}
		if _, err := pictures.get(failed, func() (*image.NRGBA, error) { return nil, errors.New("lost") }); err == nil {
			t.Fatal("a failed download reported no error")
		}
		retried, err := pictures.get(failed, func() (*image.NRGBA, error) { return image.NewNRGBA(image.Rect(0, 0, 1, 1)), nil })
		if err != nil || retried == nil {
			t.Fatalf("a request after a failed download was not tried again: %v", err)
		}
	})
}
