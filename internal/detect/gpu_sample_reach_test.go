//go:build !js

package detect

import (
	"encoding/binary"
	"image"
	"math"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
)

// samplerBench runs both device module samplers on pixels of its own, outside
// the resident pipeline, so a test can hand them any geometry.
type samplerBench struct {
	t         *testing.T
	device    *vulki.Device
	pixels    *vulki.Buffer
	direct    *vulki.Kernel
	alignment *vulki.Kernel
}

func newSamplerBench(t *testing.T, bm *core.Bitmap) *samplerBench {
	t.Helper()
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		_ = kernels.Close()
		_ = device.Close()
	})
	bench := &samplerBench{t: t, device: device}
	if bench.direct, err = kernels.sampleSymbol(); err != nil {
		t.Fatalf("compile symbol sampler: %v", err)
	}
	if bench.alignment, err = kernels.alignmentSample(); err != nil {
		t.Fatalf("compile alignment sampler: %v", err)
	}
	bench.pixels = bench.buffer(bm.Pix)
	return bench
}

func (bench *samplerBench) buffer(data []byte) *vulki.Buffer {
	bench.t.Helper()
	buf, err := bench.device.NewBuffer(uint64(len(data)))
	if err != nil {
		bench.t.Fatalf("allocate: %v", err)
	}
	bench.t.Cleanup(func() { _ = buf.Close() })
	if err := buf.Upload(data); err != nil {
		bench.t.Fatalf("upload: %v", err)
	}
	return buf
}

// run dispatches a sampler over the grid and returns it, nil when a lane
// cleared the admission word.
func (bench *samplerBench) run(kernel *vulki.Kernel, side image.Point, inputs ...[]byte) *core.Bitmap {
	bench.t.Helper()
	grid := make([]byte, (1+side.X*side.Y)*4)
	binary.LittleEndian.PutUint32(grid, 1)
	result := bench.buffer(grid)
	binds := []vulki.BufferBinding{
		vulki.BindBuffer(0, bench.pixels),
		vulki.BindBuffer(1, result),
	}
	for i, input := range inputs {
		binds = append(binds, vulki.BindBuffer(uint32(2+i), bench.buffer(input)))
	}
	bindings, err := kernel.NewBindings(binds...)
	if err != nil {
		bench.t.Fatalf("bind sampler: %v", err)
	}
	defer bindings.Close()
	recorder, err := bench.device.NewRecorder()
	if err != nil {
		bench.t.Fatalf("new recorder: %v", err)
	}
	defer recorder.Close()
	if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{
		X: uint32((side.X*side.Y + 63) / 64), Y: 1, Z: 1,
	}); err != nil {
		bench.t.Fatalf("dispatch sampler: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		bench.t.Fatalf("run sampler: %v", err)
	}
	if err := result.Download(grid); err != nil {
		bench.t.Fatalf("download grid: %v", err)
	}
	if binary.LittleEndian.Uint32(grid) == 0 {
		return nil
	}
	return &core.Bitmap{Width: side.X, Height: side.Y, Channels: 4, Pix: grid[4:]}
}

func (bench *samplerBench) sampleDirect(width, height int, block AlignmentBlock) *core.Bitmap {
	bench.t.Helper()
	params := gpuSampleParams(width, height, block, block.Size, [3]core.PointF{})
	return bench.run(bench.direct, block.Size, params[:])
}

// sampleAlignment lays the blocks out as alignment_rects.wgsl does, with the
// given cell areas, which is what the shader ranks overlapping blocks by.
func (bench *samplerBench) sampleAlignment(
	width, height int, side image.Point, blocks []AlignmentBlock, areas []uint32,
) *core.Bitmap {
	bench.t.Helper()
	params := make([]byte, gpuAlignParamWords*4)
	put := func(buf []byte, index int, value uint32) {
		binary.LittleEndian.PutUint32(buf[index*4:], value)
	}
	put(params, gpuAlignParamWidth, uint32(width))
	put(params, gpuAlignParamHeight, uint32(height))
	put(params, gpuAlignParamNAPX, uint32(len(blocks)+1))
	put(params, gpuAlignParamNAPY, 2)
	put(params, gpuAlignParamSideX, uint32(side.X))
	put(params, gpuAlignParamSideY, uint32(side.Y))

	field := func(name string) int { return int(wgslUintConstant(bench.t, alignmentSampleWGSL, name)) }
	rects := make([]byte, gpuAlignMaxRects*gpuAlignRectWords*4)
	for i, block := range blocks {
		base := i * gpuAlignRectWords
		put(rects, base+gpuAlignRectValid, 1)
		put(rects, base+gpuAlignRectArea, areas[i])
		put(rects, base+gpuAlignRectOriginX, uint32(block.Origin.X))
		put(rects, base+gpuAlignRectOriginY, uint32(block.Origin.Y))
		put(rects, base+gpuAlignRectSizeX, uint32(block.Size.X))
		put(rects, base+gpuAlignRectSizeY, uint32(block.Size.Y))
		for word, coefficient := range block.Transform.Coefficients() {
			put(rects, base+field("RECT_TRANSFORM")+word, math.Float32bits(float32(coefficient)))
		}
		modW, modH := moduleExtent(block.Transform, block.Size)
		if min(modW, modH) >= legacySampleBelowPx {
			kx, ky := sampleGridSize(modW, modH)
			put(rects, base+field("RECT_REGIME"), gpuSampleRegimeFootprint)
			put(rects, base+field("RECT_KX"), uint32(kx))
			put(rects, base+field("RECT_KY"), uint32(ky))
		}
	}
	return bench.run(bench.alignment, side, params, rects)
}

// moduleAt is a one-module block of the given module size whose centre warps
// exactly onto the given position.
func moduleAt(centre core.PointF, module float64) AlignmentBlock {
	x, y := centre.X-module/2, centre.Y-module/2
	return AlignmentBlock{
		Transform: core.QuadToQuad(
			[4]core.PointF{{X: 0, Y: 0}, {X: 1, Y: 0}, {X: 1, Y: 1}, {X: 0, Y: 1}},
			[4]core.PointF{{X: x, Y: y}, {X: x + module, Y: y}, {X: x + module, Y: y + module}, {X: x, Y: y + module}},
		),
		Size: image.Pt(1, 1),
	}
}

// TestGPUAlignmentSampleChecksOverlappedBlocks holds the device to the host on
// a grid whose wide block leaves the image only at a module a tighter block
// supplies. The host samples every block whole and gives the grid up.
func TestGPUAlignmentSampleChecksOverlappedBlocks(t *testing.T) {
	const width, height = 100, 80
	bm := gpuTestBitmap(width, height)
	bench := newSamplerBench(t, bm)
	side := image.Pt(2, 1)
	wide := func(second float64) AlignmentBlock {
		return AlignmentBlock{
			Transform: core.QuadToQuad(
				[4]core.PointF{{X: 0.5, Y: 0}, {X: 1.5, Y: 0}, {X: 1.5, Y: 1}, {X: 0.5, Y: 1}},
				[4]core.PointF{{X: 50.5, Y: 38}, {X: second, Y: 38}, {X: second, Y: 42}, {X: 50.5, Y: 42}},
			),
			Size: side,
		}
	}
	tight := moduleAt(core.Pt(60.5, 40.5), 4)
	tight.Origin = image.Pt(1, 0)
	for _, tc := range []struct {
		name   string
		second float64
		admit  bool
	}{
		{"inside", 90.5, true},
		{"outside", 120.5, false},
	} {
		blocks := []AlignmentBlock{wide(tc.second), tight}
		if got := SampleAlignmentBlocks(bm, side, blocks) != nil; got != tc.admit {
			t.Errorf("%s: host admitted=%t, want %t", tc.name, got, tc.admit)
		}
		if got := bench.sampleAlignment(width, height, side, blocks, []uint32{2, 1}) != nil; got != tc.admit {
			t.Errorf("%s: device admitted=%t, want %t", tc.name, got, tc.admit)
		}
	}
}

// TestSamplersAdmitTheSameEdgeCentres pins where a module centre off the image
// stops being clamped to the edge and fails the sample. The positions are exact
// in single precision, so the host and both device samplers have to agree on
// every one, and the expectation is written out rather than taken from the rule
// under test.
func TestSamplersAdmitTheSameEdgeCentres(t *testing.T) {
	const width, height = 100, 80
	bm := gpuTestBitmap(width, height)
	bench := newSamplerBench(t, bm)
	for _, tc := range []struct {
		centre core.PointF
		admit  bool
	}{
		{core.Pt(50.5, 40.5), true},
		{core.Pt(-1.5, 40.5), true},
		{core.Pt(-2, 40.5), true},
		{core.Pt(-2.001953125, 40.5), true},
		{core.Pt(-2.00390625, 40.5), false},
		{core.Pt(-2.5, 40.5), false},
		{core.Pt(100.5, 40.5), true},
		{core.Pt(100.994140625, 40.5), true},
		{core.Pt(100.99609375, 40.5), false},
		{core.Pt(100.998046875, 40.5), false},
		{core.Pt(101, 40.5), false},
		{core.Pt(50.5, -2), true},
		{core.Pt(50.5, -2.00390625), false},
		{core.Pt(50.5, 80.994140625), true},
		{core.Pt(50.5, 80.998046875), false},
	} {
		// One module size on each side of the footprint threshold.
		for _, module := range []float64{4, 16} {
			block := moduleAt(tc.centre, module)
			if got := block.Transform.Warp(core.Pt(0.5, 0.5)); got != tc.centre {
				t.Fatalf("module centre warps to %v, want %v", got, tc.centre)
			}
			want := SampleSymbol(bm, block.Transform, block.Size)
			for _, sampler := range []struct {
				name string
				grid *core.Bitmap
			}{
				{"host", want},
				{"symbol sampler", bench.sampleDirect(width, height, block)},
				{"alignment sampler", bench.sampleAlignment(
					width, height, block.Size, []AlignmentBlock{block}, []uint32{1})},
			} {
				if (sampler.grid != nil) != tc.admit {
					t.Errorf("%s at %v, module %v: admitted=%t, want %t",
						sampler.name, tc.centre, module, sampler.grid != nil, tc.admit)
					continue
				}
				if !tc.admit || want == nil {
					continue
				}
				for c := range want.Pix {
					if diff := int(sampler.grid.Pix[c]) - int(want.Pix[c]); max(diff, -diff) > gpuSampleTolerance {
						t.Errorf("%s at %v, module %v: channel %d is %d, host %d",
							sampler.name, tc.centre, module, c, sampler.grid.Pix[c], want.Pix[c])
					}
				}
			}
		}
	}
}
