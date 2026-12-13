//go:build jabharness

package read

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/encode"
)

// TestHarness encodes known payloads, applies seeded degradations, runs each
// through the detector, and reports the stage reached (no-finders / no-sidesize /
// no-sample / sampled / decoded) plus, whenever sampling produced a module grid,
// the module / pre-LDPC error rate: each sampled module classified by nearest
// palette colour against the matrix the encoder rendered. That rate is invisible to
// a byte-level decode, where LDPC either hides the errors or fails outright.
// Build-tagged so the normal suite never runs it:
//
//	go test -tags jabharness -run '^TestHarness/<row>$' -v .
//
// JABHARNESS_IMAGES=DIR also writes each row's degraded input to DIR/<row>.png,
// so the CLI can be run on exactly what the harness decodes.
func TestHarness(t *testing.T) {
	imageDir := os.Getenv("JABHARNESS_IMAGES")
	payloads := [][]byte{
		[]byte("HARNESS round-trip 0123456789"),
		[]byte("The quick brown fox jumps over the lazy dog."),
	}
	degradations := []struct {
		name   string
		levels []float64
		apply  func(image.Image, float64, *rand.Rand) image.Image
	}{
		{"identity", []float64{0}, func(s image.Image, _ float64, _ *rand.Rand) image.Image { return s }},
		{"jpeg-q", []float64{90, 60, 30, 10}, jpegRecompress},
		{"blur-r", []float64{1, 2, 4, 8}, boxBlurDeg},
		{"colorcast", []float64{0.2, 0.5, 0.8}, colorCast},
		{"noise-sd", []float64{10, 25, 50}, gaussianNoise},
		{"lattice-p", []float64{3, 5, 8}, screenLattice},
		{"rotate", []float64{10, 20, 30, 40, 45}, rotateDeg},
	}
	selected := selectedHarnessRows(t)
	for payloadIndex, data := range payloads {
		gt := encodeGroundTruth(t, data)
		for _, d := range degradations {
			for _, lvl := range d.levels {
				row := fmt.Sprintf("p%d__%s__%g", payloadIndex, d.name, lvl)
				if len(selected) > 0 && !selected[row] {
					continue
				}
				d, lvl, row := d, lvl, row
				t.Run(row, func(t *testing.T) {
					rng := rand.New(rand.NewSource(1))
					img := d.apply(gt.img, lvl, rng)
					if imageDir != "" {
						writeHarnessImage(t, filepath.Join(imageDir, row+".png"), img)
					}
					res := runPipeline(img, gt)
					ber := "-"
					if res.berValid {
						ber = fmt.Sprintf("%.3f", res.ber)
					}
					t.Logf("row=%s stage=%s moduleBER=%s berHD=%.3f berD=%.3f", row, res.stage, ber, res.berHD, res.berD)
				})
			}
		}
	}
}

func writeHarnessImage(t *testing.T, path string, img image.Image) {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode %s: %v", path, err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func selectedHarnessRows(t *testing.T) map[string]bool {
	raw := os.Getenv("JABHARNESS_ROWS")
	if raw == "" {
		return nil
	}
	selected := make(map[string]bool)
	for _, row := range strings.Split(raw, ",") {
		row = strings.TrimSpace(row)
		if row != "" {
			selected[row] = true
		}
	}
	if len(selected) == 0 || len(selected) > 3 {
		t.Fatalf("JABHARNESS_ROWS must select one to three rows, got %d", len(selected))
	}
	return selected
}

// groundTruth is an encoded code together with the per-module colour indices and
// palette the encoder actually rendered - the reference the harness scores against.
type groundTruth struct {
	img     image.Image
	Data    []byte // ISO reader-transmission bytes expected from Decode
	matrix  []byte // rendered module colour indices, row-major, side.X wide
	side    image.Point
	Palette []byte // packed RGB triples
}

func encodeGroundTruth(t *testing.T, data []byte) groundTruth {
	r, err := encode.Render(encode.Config{Colors: 8, ModuleSize: 12, SymbolNumber: 1}, data)
	if err != nil {
		t.Fatalf("encode %q: %v", data, err)
	}
	return groundTruth{img: r.Image, Data: isoPayload(data), matrix: r.Matrix, side: r.SideSize, Palette: r.Palette}
}

// pipelineStage is the furthest stage a pipeline run reached.
type pipelineStage int

const (
	stageNoFinders pipelineStage = iota
	stageNoSideSize
	stageNoSample
	stageSampled
	stageDecoded
)

func (s pipelineStage) String() string {
	return [...]string{"no-finders", "no-sidesize", "no-sample", "sampled", "decoded"}[s]
}

// pipelineResult is the outcome of running one image through the detector: the
// furthest stage reached, and (when sampling succeeded and the grid matched the
// ground-truth side) the module / pre-LDPC error rate. ber classifies by
// absolute nearest colour - decoder-independent ground truth; berHD classifies
// with the decoder's own DecodeModuleHD against the same palette, so the two
// disagreeing separates real damage from metric pessimism (the decoder's
// normalized matching absorbs uniform darkening that absolute distance counts
// as errors).
type pipelineResult struct {
	stage    pipelineStage
	berValid bool
	ber      float64
	berHD    float64
	berD     float64
}

// samplePipeline mirrors detectPrimary's finder-pattern path stage by stage on
// the upright image, so a failure can be attributed to the stage that lost it.
// It returns the furthest stage reached (at most stageSampled - deciding
// between sampled and decoded is the caller's job, because what counts as a
// decode differs per harness) and the sampled module grid when sampling
// succeeded. Shared by the degradation and capture harnesses so their stage
// buckets stay comparable.
func samplePipeline(img image.Image) (pipelineStage, *core.Bitmap) {
	return samplePipelineBitmap(core.BitmapFromImage(img))
}

// samplePipelineBitmap is samplePipeline on an already-converted bitmap (e.g. a
// rotated canvas). It mutates bm the way the real pipeline would.
func samplePipelineBitmap(bm *core.Bitmap) (pipelineStage, *core.Bitmap) {
	detect.BalanceRGB(bm)
	ch := detect.BinarizerRGB(bm, nil)
	d := &detect.PrimaryDetector{BM: bm, Ch: ch, Mode: detect.IntensiveDetect}
	if !d.LocateFinders() {
		return stageNoFinders, nil
	}
	side := detect.CalculateSideSize(bm, d.FPs)
	if side.X == -1 || side.Y == -1 {
		// Mirror detectPrimary's geometric-consensus retry, or the stage
		// attribution stops one stage before where the real decode fails.
		if quad, ok := d.SelectFinderQuadByGeometry(); ok {
			copy(d.FPs, quad[:])
			side = detect.CalculateSideSize(bm, d.FPs)
		}
		if side.X == -1 || side.Y == -1 {
			return stageNoSideSize, nil
		}
	}
	pt := core.PerspectiveTransform(d.FPs[0].Center, d.FPs[1].Center, d.FPs[2].Center, d.FPs[3].Center, side)
	// Mirror detectPrimary's per-channel offset sampling for print detections.
	var sampled *core.Bitmap
	if d.PrintDetected() {
		sampled = detect.SampleSymbolOffset(bm, pt, side, detect.SearchChannelOffsets(bm, pt, side))
	} else {
		sampled = detect.SampleSymbol(bm, pt, side)
	}
	if sampled == nil {
		return stageNoSample, nil
	}
	return stageSampled, sampled
}

// runPipeline attributes the pipeline stage via samplePipeline, scores the
// sampled grid against the ground truth, then runs the full Decode to tell a
// clean decode from a sample that LDPC could not recover.
func runPipeline(img image.Image, gt groundTruth) pipelineResult {
	stage, sampled := samplePipeline(img)
	res := pipelineResult{stage: stage}
	if stage != stageSampled {
		return res
	}
	res.ber, res.berValid = moduleBER(sampled, gt)
	if res.berValid {
		res.berHD = moduleBERHD(sampled, gt)
		res.berD = moduleBERDensity(sampled, gt)
	}
	if out, err := Decode(img); err == nil && bytes.Equal(out, gt.Data) {
		res.stage = stageDecoded
	}
	return res
}

// moduleBER classifies every sampled module by nearest palette colour and returns
// the fraction that differ from the rendered ground truth. It is valid only when
// the sampled grid matches the ground-truth side size (otherwise geometry, not
// classification, failed, and a per-module comparison is meaningless).
func moduleBER(sampled *core.Bitmap, gt groundTruth) (float64, bool) {
	if sampled.Width != gt.side.X || sampled.Height != gt.side.Y {
		return 0, false
	}
	bpp := sampled.Channels
	n := gt.side.X * gt.side.Y
	wrong := 0
	for i := range n {
		o := i * bpp
		if byte(nearestColor(gt.Palette, sampled.Pix[o], sampled.Pix[o+1], sampled.Pix[o+2])) != gt.matrix[i] {
			wrong++
		}
	}
	return float64(wrong) / float64(n), true
}

// moduleBERHD classifies every sampled module with the decoder's own
// DecodeModuleHD against the ground-truth palette (duplicated into the four
// corner copies the classifier expects) and returns the fraction that differ
// from the rendered ground truth. Callers guard on moduleBER's validity.
func moduleBERHD(sampled *core.Bitmap, gt groundTruth) float64 {
	n := len(gt.Palette) / 3
	pal4 := make([]byte, 0, len(gt.Palette)*4)
	for range 4 {
		pal4 = append(pal4, gt.Palette...)
	}
	sym := &core.DecodedSymbol{Palette: pal4}
	normPalette := make([]float64, n*4*4)
	decode.NormalizeColorPalette(sym, normPalette, n)
	ths := decode.PaletteThreshold(gt.Palette, n)
	palThs := make([]float64, 4*3)
	for i := range 4 {
		copy(palThs[i*3:], ths[:])
	}
	wrong := 0
	for i := range gt.side.Y {
		for j := range gt.side.X {
			if decode.DecodeModuleHD(sampled, pal4, n, normPalette, palThs, j, i) != gt.matrix[i*gt.side.X+j] {
				wrong++
			}
		}
	}
	return float64(wrong) / float64(gt.side.X*gt.side.Y)
}

// moduleBERDensity classifies every sampled module by nearest palette colour
// in optical-density space: d_k = -log10(v_k / paper_k) per channel, with the
// palette's white entry as the paper reference. Print mixing is linear in
// density (Beer-Bouguer), so misregistration and smear blends stay nearer
// their true entry there than in RGB. A probe metric for the planned
// palette-anchored calibration, not a decoder path.
func moduleBERDensity(sampled *core.Bitmap, gt groundTruth) float64 {
	n := len(gt.Palette) / 3
	// Paper reference per channel: the brightest palette value. The 8-colour
	// palette's white entry is unprinted paper; the 4-colour palette has no
	// white, but every channel is ink-free in at least one entry.
	var paper [3]byte
	for c := range n {
		for k := range 3 {
			paper[k] = max(paper[k], gt.Palette[c*3+k])
		}
	}
	density := func(v, p byte) float64 {
		return -math.Log10(max(float64(v), 1) / max(float64(p), 1))
	}
	palD := make([][3]float64, n)
	for c := range n {
		for k := range 3 {
			palD[c][k] = density(gt.Palette[c*3+k], paper[k])
		}
	}
	bpp := sampled.Channels
	wrong := 0
	for i := range gt.side.X * gt.side.Y {
		o := i * bpp
		var d [3]float64
		for k := range 3 {
			d[k] = density(sampled.Pix[o+k], paper[k])
		}
		best, bi := math.Inf(1), 0
		for c := range n {
			dd := 0.0
			for k := range 3 {
				dd += (d[k] - palD[c][k]) * (d[k] - palD[c][k])
			}
			if dd < best {
				best, bi = dd, c
			}
		}
		if byte(bi) != gt.matrix[i] {
			wrong++
		}
	}
	return float64(wrong) / float64(gt.side.X*gt.side.Y)
}

// nearestColor returns the index of the palette colour closest to (r,g,b) by
// squared Euclidean distance in RGB.
func nearestColor(pal []byte, r, g, b byte) int {
	best, bestD := 0, math.MaxFloat64
	for i := range len(pal) / 3 {
		dr := float64(r) - float64(pal[i*3])
		dg := float64(g) - float64(pal[i*3+1])
		db := float64(b) - float64(pal[i*3+2])
		if d := dr*dr + dg*dg + db*db; d < bestD {
			bestD, best = d, i
		}
	}
	return best
}

// --- degradations (image.Image -> image.Image, seeded) ---

func toNRGBA(src image.Image) *image.NRGBA {
	b := src.Bounds()
	dst := image.NewNRGBA(b)
	draw.Draw(dst, b, src, b.Min, draw.Src)
	return dst
}

func clampByte(v float64) byte { return byte(min(max(v, 0), 255) + 0.5) }

// jpegRecompress round-trips the image through JPEG at the given quality, injecting
// the 4:2:0 chroma subsampling and block artefacts of a real photo.
func jpegRecompress(src image.Image, quality float64, _ *rand.Rand) image.Image {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, src, &jpeg.Options{Quality: int(quality)}); err != nil {
		return src
	}
	out, err := jpeg.Decode(&buf)
	if err != nil {
		return src
	}
	return out
}

// boxBlurDeg applies a separable box blur of the given radius (defocus / optical
// low-pass).
func boxBlurDeg(src image.Image, radius float64, _ *rand.Rand) image.Image {
	r := int(radius)
	if r < 1 {
		return src
	}
	in := toNRGBA(src)
	b := in.Bounds()
	w, h := b.Dx(), b.Dy()
	tmp := image.NewNRGBA(b)
	win := float64(2*r + 1)
	for y := range h { // horizontal
		for c := range 3 {
			var sum float64
			for k := -r; k <= r; k++ {
				sum += float64(in.Pix[y*in.Stride+clampIdx(k, w)*4+c])
			}
			tmp.Pix[y*tmp.Stride+0*4+c] = clampByte(sum / win)
			for x := 1; x < w; x++ {
				sum += float64(in.Pix[y*in.Stride+clampIdx(x+r, w)*4+c]) - float64(in.Pix[y*in.Stride+clampIdx(x-1-r, w)*4+c])
				tmp.Pix[y*tmp.Stride+x*4+c] = clampByte(sum / win)
			}
		}
		for x := range w {
			tmp.Pix[y*tmp.Stride+x*4+3] = 255
		}
	}
	out := image.NewNRGBA(b)
	for x := range w { // vertical
		for c := range 3 {
			var sum float64
			for k := -r; k <= r; k++ {
				sum += float64(tmp.Pix[clampIdx(k, h)*tmp.Stride+x*4+c])
			}
			out.Pix[0*out.Stride+x*4+c] = clampByte(sum / win)
			for y := 1; y < h; y++ {
				sum += float64(tmp.Pix[clampIdx(y+r, h)*tmp.Stride+x*4+c]) - float64(tmp.Pix[clampIdx(y-1-r, h)*tmp.Stride+x*4+c])
				out.Pix[y*out.Stride+x*4+c] = clampByte(sum / win)
			}
		}
		for y := range h {
			out.Pix[y*out.Stride+x*4+3] = 255
		}
	}
	return out
}

func clampIdx(i, n int) int { return min(max(i, 0), n-1) }

// colorCast applies a per-channel gain (a warm white-balance cast): strength in
// [0,1] scales red up and blue down, the cast that defeats raw-RGB-order finder
// classification.
func colorCast(src image.Image, strength float64, _ *rand.Rand) image.Image {
	in := toNRGBA(src)
	gain := [3]float64{1 + 0.4*strength, 1, 1 - 0.3*strength}
	for i := 0; i < len(in.Pix); i += 4 {
		for c := range 3 {
			in.Pix[i+c] = clampByte(float64(in.Pix[i+c]) * gain[c])
		}
	}
	return in
}

// gaussianNoise adds zero-mean Gaussian noise of the given standard deviation
// (sensor noise) to each colour channel.
func gaussianNoise(src image.Image, sd float64, rng *rand.Rand) image.Image {
	in := toNRGBA(src)
	for i := 0; i < len(in.Pix); i += 4 {
		for c := range 3 {
			in.Pix[i+c] = clampByte(float64(in.Pix[i+c]) + rng.NormFloat64()*sd)
		}
	}
	return in
}

// screenLattice multiplies the image by a separable periodic grid of the given
// pixel pitch, darkening inter-cell gaps to mimic a TFT's lit-diode / dark-gap
// lattice - the moiré source the descreen retry targets. Unlike the real capture
// (modules ≈ lattice), here the modules stay larger than the pitch, so this also
// checks that descreen *recovers* detection, not merely that it runs.
func screenLattice(src image.Image, pitch float64, _ *rand.Rand) image.Image {
	p := int(pitch)
	if p < 2 {
		return src
	}
	in := toNRGBA(src)
	b := in.Bounds()
	w, h := b.Dx(), b.Dy()
	lit := func(k int) float64 { // lit half of each cell, dark gap otherwise
		if k%p < (p+1)/2 {
			return 1.0
		}
		return 0.35
	}
	for y := range h {
		fy := lit(y)
		for x := range w {
			m := fy * lit(x)
			o := y*in.Stride + x*4
			for c := range 3 {
				in.Pix[o+c] = clampByte(float64(in.Pix[o+c]) * m)
			}
		}
	}
	return in
}

// rotateDeg rotates the image by angleDeg about its centre onto an expanded
// white-quiet-zone canvas, bilinearly resampled. The module colours are otherwise
// untouched, so a detection failure here is orientation alone, not a colour or
// screen artefact: it measures the detector's clean-code angular tolerance on a
// rotated code.
func rotateDeg(src image.Image, angleDeg float64, _ *rand.Rand) image.Image {
	if angleDeg == 0 {
		return src
	}
	in := toNRGBA(src)
	w, h := in.Bounds().Dx(), in.Bounds().Dy()
	rad := angleDeg * math.Pi / 180
	cs, sn := math.Cos(rad), math.Sin(rad)
	nw := int(math.Ceil(math.Abs(float64(w)*cs) + math.Abs(float64(h)*sn)))
	nh := int(math.Ceil(math.Abs(float64(w)*sn) + math.Abs(float64(h)*cs)))
	out := image.NewNRGBA(image.Rect(0, 0, nw, nh))
	cx, cy := float64(w)/2, float64(h)/2
	ncx, ncy := float64(nw)/2, float64(nh)/2
	for y := range nh {
		for x := range nw {
			dx, dy := float64(x)-ncx, float64(y)-ncy
			sx := cs*dx + sn*dy + cx // inverse-map dest -> source (rotate by -angle)
			sy := -sn*dx + cs*dy + cy
			o := y*out.Stride + x*4
			r, g, b, ok := bilinearSample(in, w, h, sx, sy)
			if !ok {
				r, g, b = 255, 255, 255 // white quiet zone outside the source
			}
			out.Pix[o+0], out.Pix[o+1], out.Pix[o+2], out.Pix[o+3] = r, g, b, 255
		}
	}
	return out
}

// bilinearSample reads (sx,sy) from an NRGBA by bilinear interpolation, reporting
// ok=false when the point lies outside the source rectangle.
func bilinearSample(in *image.NRGBA, w, h int, sx, sy float64) (r, g, b byte, ok bool) {
	if sx < 0 || sy < 0 || sx > float64(w-1) || sy > float64(h-1) {
		return 0, 0, 0, false
	}
	x0, y0 := int(sx), int(sy)
	x1, y1 := min(x0+1, w-1), min(y0+1, h-1)
	fx, fy := sx-float64(x0), sy-float64(y0)
	at := func(x, y, c int) float64 { return float64(in.Pix[y*in.Stride+x*4+c]) }
	ch := func(c int) byte {
		return clampByte(at(x0, y0, c)*(1-fx)*(1-fy) + at(x1, y0, c)*fx*(1-fy) +
			at(x0, y1, c)*(1-fx)*fy + at(x1, y1, c)*fx*fy)
	}
	return ch(0), ch(1), ch(2), true
}
