package read

import (
	"bytes"
	"image"
	"image/draw"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// dockedRow encodes an opaque code of a primary with a symbol on its left and one
// on its right, and returns it with the payload and where the two lie.
func dockedRow(t *testing.T, module int) (code image.Image, payload []byte, left, right image.Rectangle) {
	t.Helper()
	v := image.Pt(8, 8)
	cfg := encode.Config{
		Colors: 8, ModuleSize: module, ECCLevel: 3, Format: wire.EncodeISO23634, Opaque: true, SymbolNumber: 3,
		SymbolPositions: []int{0, 3, 4}, SymbolVersions: []image.Point{v, v, v}, SymbolECCLevels: []int{3, 0, 0},
	}
	capacities, modules, err := encode.OpaqueLayout(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range capacities {
		payload = append(payload, bytes.Repeat([]byte{byte(len(payload)), 0x5c, 0xff}, n)[:n]...)
	}
	code, err = encode.Run(cfg, payload)
	if err != nil {
		t.Fatal(err)
	}
	side := modules.Y * module
	return code, payload, image.Rect(0, 0, side, side), image.Rect(2*side, 0, 3*side, side)
}

func framed(code image.Image, size image.Point, covered ...image.Rectangle) *image.NRGBA {
	frame := image.NewNRGBA(image.Rectangle{Max: size})
	draw.Draw(frame, frame.Bounds(), image.White, image.Point{}, draw.Src)
	at := size.Sub(code.Bounds().Size()).Div(2)
	draw.Draw(frame, code.Bounds().Add(at), code, image.Point{}, draw.Src)
	for _, area := range covered {
		draw.Draw(frame, area.Add(at), image.White, image.Point{}, draw.Src)
	}
	return frame
}

func TestStreamRelocatesPrimaryWithoutCroppingSecondaries(t *testing.T) {
	code, payload, _, _ := dockedRow(t, 6)
	size := image.Pt(1280, 720)
	capabilities := wire.ISO23634.Mask()
	frame := framed(code, size)
	var prior finding
	var s Stream
	f := &streamFrame{s: &s}
	f.begin()
	if f.observePreparedFrame(newPreparedFrame(core.BitmapFromImage(frame)), &prior,
		capabilities, detect.FinderFamilyCurrent.Mask()) == nil {
		t.Fatal("could not locate the initial primary")
	}

	shift := image.Pt(30, 18)
	moved := image.NewNRGBA(frame.Bounds())
	draw.Draw(moved, moved.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(moved, frame.Bounds().Add(shift), frame, image.Point{}, draw.Src)
	canvas := newPreparedFrame(core.BitmapFromImage(moved))
	lock := streamPrior{side: size.Y, f: prior, src: size}
	if _, ok := f.replayQuad(canvas, moved.Bounds(), lock, capabilities); ok || f.work.correctionChains != 0 {
		t.Fatal("the stale quad did not leave the frame eligible for relocation")
	}
	message, ok := f.relocateNearPrior(canvas, lock, size, capabilities)
	if !ok || !bytes.Equal(message.Data, payload) {
		t.Fatal("relocation did not read the primary and both docked symbols")
	}
	got, ok := f.latestPrior()
	if !ok || got.f.quad[0].X <= prior.quad[0].X {
		t.Fatal("relocation did not remember the shifted primary in frame coordinates")
	}
}

// TestDockedTreeKeepsWhatEachScaleRead gives a frame whose halved scale lost one
// symbol and whose full scale lost the other. The two together are the whole
// code, and neither may be read a second time.
func TestDockedTreeKeepsWhatEachScaleRead(t *testing.T) {
	code, payload, left, right := dockedRow(t, 10)
	size := image.Pt(1920, 1080)
	fine, coarse := framed(code, size, left), framed(code, size, right)
	levels := newPyramid(fine)
	if levels == nil || levels.count() != 2 {
		t.Fatal("the frame has no second scale")
	}
	levels.levels[0].img = detect.HalveNRGBA(coarse)

	canvas := newPreparedFrame(core.BitmapFromImage(levels.level(0)))
	var rf finding
	f := &streamFrame{s: &Stream{}, levels: levels}
	observed := f.observePreparedFrame(canvas, &rf, wire.ISO23634.Mask(), detect.FinderFamilyCurrent.Mask())
	if observed == nil || correctPrimaryPayload(observed.primary, nil) != core.Success {
		t.Fatal("the primary does not read at the halved scale")
	}
	message, ok := f.finishDocked(func() *preparedFrame { return canvas }, levels.dim(0), newDockedTree(observed.symbols[0]), true)
	if !ok || !bytes.Equal(message.Data, payload) {
		t.Fatalf("read %t with parts %v, want the whole message", ok, len(f.parts))
	}
	if f.work.secondaryReads != 3 {
		t.Errorf("%d secondary reads, want 3: two at the halved scale and the one it missed", f.work.secondaryReads)
	}
}

// TestUnweighedBatchKeepsAndMergesDockedAttempts exercises the stream's
// coverage gate without requiring a Vulkan device.
func TestUnweighedBatchKeepsAndMergesDockedAttempts(t *testing.T) {
	code, payload, left, right := dockedRow(t, 6)
	size := image.Pt(1920, 1080)
	var attempts []dockedAttempt
	for _, covered := range []image.Rectangle{left, right} {
		canvas := newPreparedFrame(core.BitmapFromImage(framed(code, size, covered)))
		var rf finding
		observed := (&streamFrame{s: &Stream{}}).observePreparedFrame(canvas, &rf, wire.ISO23634.Mask(), detect.FinderFamilyCurrent.Mask())
		if observed == nil || correctPrimaryPayload(observed.primary, nil) != core.Success {
			t.Fatal("the primary does not read")
		}
		tree := newDockedTree(observed.symbols[0])
		if tree.read(func() *core.Bitmap { return canvas.bitmap }, canvas.masks); len(tree.nodes) != 2 {
			t.Fatalf("%d symbols read with one of three covered", len(tree.nodes))
		}
		attempts = append(attempts, dockedAttempt{tree: tree})
	}
	family := detect.FinderFamilyCurrent
	read := streamDeviceRead{unjudged: family.Mask()}
	if !read.settle(nil, &dockedBatch{incomplete: attempts[:1]}, nil, family, false) ||
		read.docked != attempts[0].tree || read.unjudged != family.Mask() {
		t.Fatal("the unweighed batch lost its corrected partial")
	}
	var f streamFrame
	if _, ok := f.finishDocked(nil, size, read.docked, false); ok || len(f.parts) != 2 || f.work.secondaryReads != 0 {
		t.Fatal("the corrected partial did not finish with two symbols and no repeated reads")
	}
	read = streamDeviceRead{unjudged: family.Mask()}
	if !read.settle(nil, &dockedBatch{incomplete: attempts}, nil, family, false) ||
		read.data == nil || !bytes.Equal(read.data.Data, payload) {
		t.Fatal("the unweighed batch did not merge its partials into a complete message")
	}
}

// TestMergeDockedAttemptsIgnoresSlotOrder offers the attempts of one batch in
// every order. The symbols they agree on and those only one has must come out the
// same; a contradiction anywhere must leave nothing.
func TestMergeDockedAttemptsIgnoresSlotOrder(t *testing.T) {
	const top, bottom, left, right = 0, 1, 2, 3
	symbol := func(data string, docked int) core.DecodedSymbol {
		s := core.DecodedSymbol{SideSize: image.Pt(49, 49), ModuleSize: 4, Data: []byte(data)}
		s.Meta.DockedPosition = docked
		return s
	}
	// Every primary announces a symbol on top, which no attempt read.
	code := func(data string, dock func(tree *dockedTree)) func() dockedAttempt {
		return func() dockedAttempt {
			tree := newDockedTree(symbol(data, 0x0f))
			dock(tree)
			return dockedAttempt{tree: tree}
		}
	}
	with := func(side int, data string) func(*dockedTree) {
		return func(tree *dockedTree) { tree.dock(0, side, symbol(data, 0)) }
	}
	// at moves a tree sideways by pixels and gives it a module size.
	at := func(x, module float64, dock func(*dockedTree)) func(*dockedTree) {
		return func(tree *dockedTree) {
			dock(tree)
			primary := &tree.nodes[0].symbol
			primary.ModuleSize = module
			for i := range primary.PatternPositions {
				primary.PatternPositions[i].X += x
			}
		}
	}
	for _, tc := range []struct {
		name     string
		attempts []func() dockedAttempt
		want     string // the merged symbols in docking order, empty for a contradiction
	}{
		{"one read nothing", []func() dockedAttempt{code("P", func(*dockedTree) {}), code("P", with(left, "L"))}, "P L"},
		{"each read another symbol", []func() dockedAttempt{
			code("P", with(left, "L")), code("P", with(right, "R")), code("P", with(bottom, "B")),
		}, "P B L R"},
		{"symbols below a shared one", []func() dockedAttempt{code("P", func(tree *dockedTree) {
			tree.dock(tree.dock(0, left, symbol("L", 0x0c)), top, symbol("A", 0))
		}), code("P", func(tree *dockedTree) {
			tree.dock(0, right, symbol("R", 0))
			tree.dock(tree.dock(0, left, symbol("L", 0x0c)), bottom, symbol("B", 0))
		})}, "P L R A B"},
		{"other primary", []func() dockedAttempt{code("P", with(left, "L")), code("Q", func(*dockedTree) {})}, ""},
		{"other secondary", []func() dockedAttempt{code("P", with(left, "L")), code("P", with(left, "M"))}, ""},
		{"other secondary in the fuller one", []func() dockedAttempt{code("P", with(left, "L")), code("P", func(tree *dockedTree) {
			tree.dock(0, right, symbol("R", 0))
			tree.dock(0, left, symbol("M", 0))
		})}, ""},
		{"other secondary in two of three", []func() dockedAttempt{
			code("P", with(left, "L")), code("P", with(right, "R")), code("P", with(left, "M")),
		}, ""},
		{"other symbols below a secondary", []func() dockedAttempt{code("P", with(left, "L")), code("P", func(tree *dockedTree) {
			s := symbol("L", 0)
			s.SecondaryMeta[left].SideVersion = image.Pt(2, 2)
			tree.dock(0, left, s)
		})}, ""},
		{"same symbols elsewhere", []func() dockedAttempt{
			code("P", with(left, "L")), code("P", at(49*4, 4, with(right, "R"))),
		}, ""},
		// Half a side is 98 pixels at the one module size and 122.5 at the other.
		{"other module sizes", []func() dockedAttempt{
			code("P", at(0, 4, with(left, "L"))), code("P", at(110, 5, with(right, "R"))),
		}, ""},
		{"two apart with a third between", []func() dockedAttempt{
			code("P", at(0, 4, with(left, "L"))), code("P", at(60, 4, with(right, "R"))), code("P", at(120, 4, with(bottom, "B"))),
		}, ""},
	} {
		for _, order := range [][]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}} {
			var attempts []dockedAttempt
			for _, i := range order {
				if i < len(tc.attempts) {
					attempts = append(attempts, tc.attempts[i]())
				}
			}
			merged, ok := mergeDockedAttempts(attempts)
			var got []string
			if ok {
				for _, node := range merged.tree.order() {
					got = append(got, string(node.symbol.Data))
				}
			}
			if strings.Join(got, " ") != tc.want {
				t.Errorf("%s, order %v: merged to %q, want %q", tc.name, order, got, tc.want)
			}
		}
	}
	if _, ok := mergeDockedAttempts(nil); ok {
		t.Error("a code came from no attempts")
	}
}

// dockedCapacity is the byte count of one symbol of dockedRow's code.
func dockedCapacity(t *testing.T, index int) int {
	t.Helper()
	v := image.Pt(8, 8)
	capacities, _, err := encode.OpaqueLayout(encode.Config{
		Colors: 8, ModuleSize: 1, ECCLevel: 3, Format: wire.EncodeISO23634, Opaque: true, SymbolNumber: 3,
		SymbolPositions: []int{0, 3, 4}, SymbolVersions: []image.Point{v, v, v}, SymbolECCLevels: []int{3, 0, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	return capacities[index]
}
