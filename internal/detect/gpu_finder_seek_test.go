//go:build !js

package detect

import (
	"encoding/binary"
	"image"
	"image/color"
	"image/draw"
	"math"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
)

// TestGPUFinderSeekMatchesHost holds the device seek to seekMissingFinderPattern
// on the same balanced pixels. Each of the four corners in turn is displaced
// from where the host located it, as an affine construction misses a corner on
// a bent print, and the two must confirm the same finder; an estimate in blank
// margin must leave the construction standing on both.
func TestGPUFinderSeekMatchesHost(t *testing.T) {
	symbol, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 9, SymbolNumber: 1},
		[]byte("the device seeks the corner the host seeks"))
	if err != nil {
		t.Fatalf("encode seek symbol: %v", err)
	}
	// White margin, so one estimate can land where there is nothing to find.
	const margin = 240
	b := symbol.Bounds()
	canvas := image.NewNRGBA(image.Rect(0, 0, b.Dx()+2*margin, b.Dy()+2*margin))
	draw.Draw(canvas, canvas.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(canvas, b.Add(image.Pt(margin, margin)), symbol, b.Min, draw.Src)
	bm := core.BitmapFromImage(canvas)
	BalanceRGB(bm)

	host := &PrimaryDetector{BM: bm, Ch: BinarizerRGB(bm, nil), Mode: IntensiveDetect}
	if !host.LocateFinders() {
		t.Fatal("the host does not locate the seek symbol")
	}
	hypotheses := host.FinderQuadHypotheses(FinderFamilyCurrent)
	if len(hypotheses) == 0 || hypotheses[0].Corner != CornerFound {
		t.Fatal("the host does not find all four corners of the seek symbol")
	}
	located := hypotheses[0].Patterns

	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		_ = kernels.Close()
		_ = device.Close()
	})
	kernel, err := kernels.finderSeek()
	if err != nil {
		t.Fatalf("compile seek: %v", err)
	}
	buffer := func(data []byte) *vulki.Buffer {
		t.Helper()
		buf, err := device.NewBuffer(uint64(len(data)))
		if err != nil {
			t.Fatalf("allocate: %v", err)
		}
		t.Cleanup(func() { _ = buf.Close() })
		if err := buf.Upload(data); err != nil {
			t.Fatalf("upload: %v", err)
		}
		return buf
	}
	params := make([]byte, gpuFinderCornerParamWords*4)
	binary.LittleEndian.PutUint32(params[0:], uint32(bm.Width))
	binary.LittleEndian.PutUint32(params[4:], uint32(bm.Height))
	paramBuf := buffer(params)
	pixels := buffer(bm.Pix)
	record := buffer(make([]byte, gpuFinderCornerWords*4))
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, paramBuf),
		vulki.BindBuffer(1, record),
		vulki.BindBuffer(2, pixels),
	)
	if err != nil {
		t.Fatalf("bind seek: %v", err)
	}
	t.Cleanup(func() { _ = bindings.Close() })

	seek := func(estimate FinderPattern, miss int) gpuFinderCornerResult {
		t.Helper()
		words := make([]byte, gpuFinderCornerWords*4)
		put := func(index int, value uint32) {
			binary.LittleEndian.PutUint32(words[index*4:], value)
		}
		put(gpuFinderCornerSource, uint32(CornerConstructed))
		put(gpuFinderCornerMiss, uint32(miss))
		put(gpuFinderCornerOK, 1)
		// Alternatives a confirmation must withdraw, as the host builds none for
		// a sought corner.
		put(gpuFinderCornerAlternatives, 2)
		at := gpuFinderCornerPattern
		put(at, uint32(estimate.Typ))
		put(at+1, uint32(int32(estimate.direction)))
		put(at+2, math.Float32bits(float32(estimate.Center.X)))
		put(at+3, math.Float32bits(float32(estimate.Center.Y)))
		put(at+4, math.Float32bits(float32(estimate.ModuleSize)))
		put(at+5, uint32(estimate.FoundCount))
		if err := record.Upload(words); err != nil {
			t.Fatalf("upload corner: %v", err)
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("new recorder: %v", err)
		}
		defer recorder.Close()
		if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
			t.Fatalf("dispatch seek: %v", err)
		}
		if err := submitAndWait(recorder); err != nil {
			t.Fatalf("run seek: %v", err)
		}
		if err := record.Download(words); err != nil {
			t.Fatalf("download corner: %v", err)
		}
		return parseGPUFinderCorner(words)
	}

	for miss := range 4 {
		ms := located[miss].ModuleSize
		for _, tc := range []struct {
			name   string
			centre core.PointF
			want   bool
		}{
			// About the miss of the print rescans: a module and a half off.
			{"displaced", core.Pt(located[miss].Center.X+1.2*ms, located[miss].Center.Y-0.9*ms), true},
			{"blank margin", core.Pt(margin/2, margin/2), false},
		} {
			fps := make([]FinderPattern, 4)
			copy(fps, located[:])
			fps[miss] = FinderPattern{
				Typ: miss, Center: tc.centre, ModuleSize: ms, FoundCount: 1, direction: 1,
			}
			estimate := fps[miss]
			found := seekMissingFinderPattern(bm, fps, miss)
			if found != tc.want {
				t.Fatalf("corner %d %s: host seek found=%t, want %t", miss, tc.name, found, tc.want)
			}
			got := seek(estimate, miss)
			if !found {
				if got.Source != CornerConstructed || len(got.Alternatives) != 2 ||
					got.Pattern.Center.X != float64(float32(estimate.Center.X)) ||
					got.Pattern.Center.Y != float64(float32(estimate.Center.Y)) {
					t.Errorf("corner %d %s: device changed the construction: %+v", miss, tc.name, got)
				}
				continue
			}
			w, g := fps[miss], got.Pattern
			if got.Source != CornerSought || len(got.Alternatives) != 0 {
				t.Fatalf("corner %d %s: device source %v with %d alternatives, want sought with none",
					miss, tc.name, got.Source, len(got.Alternatives))
			}
			if g.Typ != w.Typ || g.FoundCount != w.FoundCount || g.direction != w.direction {
				t.Fatalf("corner %d %s: typ=%d found=%d dir=%d, want typ=%d found=%d dir=%d",
					miss, tc.name, g.Typ, g.FoundCount, g.direction, w.Typ, w.FoundCount, w.direction)
			}
			if math.Abs(g.Center.X-w.Center.X) > foldTolerance(w.Center.X, w.FoundCount) ||
				math.Abs(g.Center.Y-w.Center.Y) > foldTolerance(w.Center.Y, w.FoundCount) ||
				math.Abs(g.ModuleSize-w.ModuleSize) > foldTolerance(w.ModuleSize, w.FoundCount) {
				t.Errorf("corner %d %s: (%.6f,%.6f) module %.6f, want (%.6f,%.6f) module %.6f",
					miss, tc.name, g.Center.X, g.Center.Y, g.ModuleSize,
					w.Center.X, w.Center.Y, w.ModuleSize)
			}
		}
	}
}
