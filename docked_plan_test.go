package jabcode_test

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/tables"
	"github.com/srlehn/jabcode/internal/wire"
)

// dockedGrid arranges a primary of the middle column and row among secondaries
// that fill the rest of the grid, each side given in versions.
func dockedGrid(columns, rows []int) (version image.Point, positions []int, versions []image.Point) {
	for y, height := range rows {
		for x, width := range columns {
			at := image.Pt(x-len(columns)/2, y-len(rows)/2)
			if at == (image.Point{}) {
				version = image.Pt(width, height)
			}
			positions = append(positions, slices.Index(tables.SymbolPos[:], at))
			versions = append(versions, image.Pt(width, height))
		}
	}
	return version, positions, versions
}

// TestOpaquePlanWithDockedSymbolsReadsBack reads plans of docked layouts back at
// full capacity and with a payload that ends inside the primary, which leaves
// every secondary empty. Positions come in reading order, so the primary is not
// first.
func TestOpaquePlanWithDockedSymbolsReadsBack(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, test := range []struct {
		name          string
		columns, rows []int
		colors        int
		secondaryECC  int
		modules       image.Point
	}{
		{"grid", []int{10, 27, 10}, []int{4, 13, 4}, 8, 0, image.Pt(239, 135)},
		{"grid of 4 colors", []int{3, 8, 3}, []int{4, 12, 4}, 4, 0, image.Pt(107, 131)},
		{"row", []int{6, 18, 6}, []int{10}, 8, 0, image.Pt(171, 57)},
		{"column of stronger secondaries", []int{10}, []int{6, 18, 6}, 8, 6, image.Pt(57, 171)},
	} {
		t.Run(test.name, func(t *testing.T) {
			version, positions, versions := dockedGrid(test.columns, test.rows)
			eccLevels := make([]int, len(positions))
			for i, position := range positions {
				if position != 0 {
					eccLevels[i] = test.secondaryECC
				}
			}
			plan, err := jabcode.NewOpaquePlan(version, jabcode.WithSymbols(positions, versions, eccLevels),
				jabcode.WithColors(test.colors), jabcode.WithModuleSize(6))
			if err != nil {
				t.Fatal(err)
			}
			if plan.ModuleDimensions() != test.modules || plan.Version() != version {
				t.Fatalf("the code is %v modules with a primary of version %v, want %v and %v",
					plan.ModuleDimensions(), plan.Version(), test.modules, version)
			}
			capacities := plan.SymbolCapacities()
			if len(capacities) != len(positions) {
				t.Fatalf("%d symbols, want %d", len(capacities), len(positions))
			}
			for _, length := range []int{plan.Capacity(), capacities[0] / 2} {
				payload := make([]byte, length)
				for i := range payload {
					payload[i] = byte(rng.Uint32())
				}
				img, err := plan.Encode(payload)
				if err != nil {
					t.Fatal(err)
				}
				if got := img.Bounds().Size(); got != plan.ImageDimensions() {
					t.Fatalf("image is %v, want %v", got, plan.ImageDimensions())
				}
				message, err := jabcode.DecodeMessage(img)
				if err != nil {
					t.Fatalf("%d of %d bytes: %v", length, plan.Capacity(), err)
				}
				if !bytes.Equal(message.Data, payload) {
					t.Fatalf("%d of %d bytes read back as %d other bytes", length, plan.Capacity(), len(message.Data))
				}
			}
		})
	}
}

func TestOpaquePlanRejectsSymbolsWithoutItsPrimary(t *testing.T) {
	small, wide := image.Pt(4, 4), image.Pt(6, 4)
	for name, plan := range map[string]jabcode.Option{
		"another version": jabcode.WithSymbols([]int{0, 4}, []image.Point{wide, small}, []int{0, 0}),
		"no primary":      jabcode.WithSymbols([]int{3, 4}, []image.Point{small, small}, []int{0, 0}),
	} {
		if _, err := jabcode.NewOpaquePlan(small, plan); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

// TestStreamReadsWideDockedCodesInAFrame shows a stream a wide docked code at a pitch
// where the halved frame a stream starts from still resolves the primary but not
// every secondary. Each frame must read: one that gave up at the halved scale
// would do so on every later frame too.
func TestStreamReadsWideDockedCodesInAFrame(t *testing.T) {
	version, positions, versions := dockedGrid([]int{10, 27, 10}, []int{4, 13, 4})
	plan, err := jabcode.NewOpaquePlan(version, jabcode.WithModuleSize(7),
		jabcode.WithSymbols(positions, versions, make([]int, len(positions))))
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	stream := jabcode.NewStream()
	for code := range 3 {
		payload := make([]byte, plan.Capacity())
		for i := range payload {
			payload[i] = byte(rng.Uint32())
		}
		img, err := plan.Encode(payload)
		if err != nil {
			t.Fatal(err)
		}
		message, err := stream.DecodeMessage(frameOf(img))
		if err != nil {
			t.Fatalf("code %d: %v", code, err)
		}
		if !bytes.Equal(message.Data, payload) {
			t.Fatalf("code %d read back as %d other bytes", code, len(message.Data))
		}
	}
}

// TestStreamReturnsTheSymbolsOfAPartlyReadCode covers one symbol of a docked code
// and expects the others' bytes at their positions, without those whose host is
// the covered one. A partial read must stay an error, and leave the stream able
// to read the next whole code.
func TestStreamReturnsTheSymbolsOfAPartlyReadCode(t *testing.T) {
	version, positions, versions := dockedGrid([]int{10, 27, 10}, []int{4, 13, 4})
	plan, err := jabcode.NewOpaquePlan(version, jabcode.WithModuleSize(7),
		jabcode.WithSymbols(positions, versions, make([]int, len(positions))))
	if err != nil {
		t.Fatal(err)
	}
	payload := make([]byte, plan.Capacity())
	rng := rand.New(rand.NewPCG(5, 6))
	for i := range payload {
		payload[i] = byte(rng.Uint32())
	}
	code, err := plan.Encode(payload)
	if err != nil {
		t.Fatal(err)
	}
	// Docking order of a full grid, and where its symbols lie in modules.
	order := []int{0, 1, 2, 3, 4, 6, 7, 9, 10}
	want := map[int][]byte{}
	for i, rest := 0, payload; i < len(order); i++ {
		n := plan.SymbolCapacities()[i]
		want[order[i]], rest = rest[:n], rest[n:]
	}
	for _, test := range []struct {
		name    string
		covered image.Rectangle
		lost    []int
	}{
		{"a corner", image.Rect(0, 0, 57, 33), []int{6}},
		{"the symbol beside the primary", image.Rect(182, 33, 239, 102), []int{4}},
		{"the symbol above, which carries two corners", image.Rect(57, 0, 182, 33), []int{1, 6, 7}},
	} {
		for _, host := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, device off %t", test.name, host), func(t *testing.T) {
				defer detect.SetGPURoutesDisabled(detect.GPURoutesDisabled())
				detect.SetGPURoutesDisabled(host)
				stream := jabcode.NewStream()
				for look := range 2 {
					frame := frameOf(code)
					at := frame.Bounds().Size().Sub(code.Bounds().Size()).Div(2)
					cover := image.Rectangle{Min: test.covered.Min.Mul(7), Max: test.covered.Max.Mul(7)}.Add(at)
					draw.Draw(frame, cover, image.White, image.Point{}, draw.Src)
					message, err := stream.DecodeMessage(frame)
					var partial *jabcode.PartialError
					if !errors.As(err, &partial) {
						t.Fatalf("look %d: error %v with %d bytes, want a partial read", look, err, len(message.Data))
					}
					if len(partial.Parts) != len(order)-len(test.lost) {
						t.Errorf("look %d: %d parts, want %d", look, len(partial.Parts), len(order)-len(test.lost))
					}
					for _, part := range partial.Parts {
						data, ok := part.Bytes()
						if !ok || slices.Contains(test.lost, part.Position) || !bytes.Equal(data, want[part.Position]) {
							t.Errorf("look %d: position %d came back with %d wrong bytes", look, part.Position, len(data))
						}
					}
				}
				message, err := stream.DecodeMessage(frameOf(code))
				if err != nil || !bytes.Equal(message.Data, payload) {
					t.Errorf("the whole code after it: %d bytes, %v", len(message.Data), err)
				}
			})
		}
	}
}

// TestStreamGivesTheBitsOfAPartlyReadText covers the left and then the right
// symbol of a text code, whose encoder cuts the message between symbols wherever
// the first is full. The bits that the two looks give must join to the whole
// message. The right symbol starts inside the O, and its bits alone read as a
// byte 01 that the message does not hold, so a frame may not offer bytes itself.
func TestStreamGivesTheBitsOfAPartlyReadText(t *testing.T) {
	text := append([]byte{0xff}, "AAAAOPHA"...)
	code, err := jabcode.NewEncoder(jabcode.WithModuleSize(8), jabcode.WithSymbols(
		[]int{0, 3, 4}, []image.Point{{X: 6, Y: 4}, {X: 7, Y: 4}, {X: 5, Y: 4}}, []int{3, 3, 3},
	)).Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	width := code.Bounds().Dx()
	bits := map[int][]byte{}
	for _, covered := range []image.Rectangle{
		image.Rect(0, 0, 45*8, 33*8), image.Rect(width-37*8, 0, width, 33*8),
	} {
		frame := frameOf(code)
		at := frame.Bounds().Size().Sub(code.Bounds().Size()).Div(2)
		draw.Draw(frame, covered.Add(at), image.White, image.Point{}, draw.Src)
		message, err := jabcode.NewStream().DecodeMessage(frame)
		var partial *jabcode.PartialError
		if !errors.As(err, &partial) || len(partial.Parts) != 2 || len(message.Data) != 0 {
			t.Fatalf("error %v with %d bytes, want two parts and no bytes", err, len(message.Data))
		}
		for _, part := range partial.Parts {
			if before, again := bits[part.Position]; again && !bytes.Equal(before, part.Bits) {
				t.Errorf("position %d reads as other bits the second time", part.Position)
			}
			bits[part.Position] = part.Bits
		}
	}
	if data, ok := (jabcode.SymbolPart{Bits: bits[4]}).Bytes(); !ok || !bytes.Equal(data, []byte{1}) {
		t.Fatalf("the right symbol alone reads as %x, %t, so this text no longer shows the trap", data, ok)
	}
	message, ok := decode.DecodeMessageVariant(slices.Concat(bits[0], bits[3], bits[4]), wire.ISO23634)
	if !ok || !bytes.Equal(message.Data, text) {
		t.Errorf("the three symbols' bits join to %q, want %q", message.Data, text)
	}
}

// frameOf centers a code in a white camera frame.
func frameOf(code image.Image) *image.NRGBA {
	frame := image.NewNRGBA(image.Rect(0, 0, 1920, 1080))
	draw.Draw(frame, frame.Bounds(), image.White, image.Point{}, draw.Src)
	at := frame.Bounds().Size().Sub(code.Bounds().Size()).Div(2)
	draw.Draw(frame, code.Bounds().Add(at), code, image.Point{}, draw.Src)
	return frame
}

// TestStreamReadsDockedCodesFromACamera gives a stream a docked code as a phone
// takes it from a screen: under five pixels a module, with colour at half the
// resolution of brightness, and through a lens that draws the code's corners in.
// The half-resolution colour hides the corner patterns of the docked symbols from
// a search in the channel masks, and the lens puts the middle of a long symbol
// off the grid its corners span.
func TestStreamReadsDockedCodesFromACamera(t *testing.T) {
	version, positions, versions := dockedGrid([]int{13, 29, 13}, []int{6, 15, 6})
	eccLevels := slices.Repeat([]int{3}, len(positions))
	plan, err := jabcode.NewOpaquePlan(version, jabcode.WithModuleSize(1), jabcode.WithECCLevel(3),
		jabcode.WithSymbols(positions, versions, eccLevels))
	if err != nil {
		t.Fatal(err)
	}
	payload := make([]byte, plan.Capacity())
	rng := rand.New(rand.NewPCG(7, 8))
	for i := range payload {
		payload[i] = byte(rng.Uint32())
	}
	code, err := plan.Encode(payload)
	if err != nil {
		t.Fatal(err)
	}
	for _, barrel := range []float64{0, 0.05} {
		t.Run(fmt.Sprintf("barrel %v", barrel), func(t *testing.T) {
			message, err := jabcode.NewStream().DecodeMessage(cameraFrame(t, code, 4.9, barrel))
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(message.Data, payload) {
				t.Fatalf("read back as %d other bytes", len(message.Data))
			}
		})
	}
}

// cameraFrame draws a code of one pixel a module at pitch pixels a module in the
// middle of a frame, slightly turned. barrel is the share of its distance from the
// middle by which a lens draws a corner of the code in. JPEG stores colour at half
// resolution, like a camera's video frames.
func cameraFrame(t *testing.T, code image.Image, pitch, barrel float64) image.Image {
	t.Helper()
	const width, height, samples = 1920, 1080, 3
	b := code.Bounds()
	corner := pitch * math.Hypot(float64(b.Dx()), float64(b.Dy())) / 2
	sin, cos := math.Sincos(0.01)
	frame := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			var sum [3]uint32
			for i := range samples * samples {
				px := float64(x) + (float64(i%samples)+0.5)/samples - width/2
				py := float64(y) + (float64(i/samples)+0.5)/samples - height/2
				out := math.Hypot(px, py) / corner
				px, py = px*(1+barrel*out*out), py*(1+barrel*out*out)
				u, v := (px*cos+py*sin)/pitch+float64(b.Dx())/2, (py*cos-px*sin)/pitch+float64(b.Dy())/2
				r, g, bl := uint32(0xffff), uint32(0xffff), uint32(0xffff)
				if at := image.Pt(int(math.Floor(u)), int(math.Floor(v))).Add(b.Min); at.In(b) {
					r, g, bl, _ = code.At(at.X, at.Y).RGBA()
				}
				sum[0], sum[1], sum[2] = sum[0]+r>>8, sum[1]+g>>8, sum[2]+bl>>8
			}
			const n = samples * samples
			frame.SetRGBA(x, y, color.RGBA{uint8(sum[0] / n), uint8(sum[1] / n), uint8(sum[2] / n), 0xff})
		}
	}
	var file bytes.Buffer
	if err := jpeg.Encode(&file, frame, &jpeg.Options{Quality: 95}); err != nil {
		t.Fatal(err)
	}
	img, err := jpeg.Decode(&file)
	if err != nil {
		t.Fatal(err)
	}
	return img
}
