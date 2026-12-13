package main

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/read"
	"github.com/srlehn/jabcode/internal/wire"
)

type closeErrorWriter struct {
	bytes.Buffer
	err error
}

func (w *closeErrorWriter) Close() error { return w.err }

func TestEncodeUsageDescribesLiteralInput(t *testing.T) {
	var out bytes.Buffer
	encodeUsage(&out)
	want := "-i, --input string        literal input text; omit it to read stdin"
	if !strings.Contains(out.String(), want) {
		t.Fatalf("encode usage missing %q:\n%s", want, out.String())
	}
}

func TestParseProfileName(t *testing.T) {
	for _, tc := range []struct {
		value   string
		variant wire.Variant
	}{
		{"ISO-23634", wire.ISO23634},
		{"hc", wire.ISOHighColor},
		{"high-color", wire.ISOHighColor},
		{"current-c", wire.CurrentC},
		{"bsi", wire.BSI},
		{"pre-v2-c", wire.PreV2C},
	} {
		variant, ok := parseProfileName(tc.value)
		if !ok {
			t.Errorf("parseProfileName(%q) rejected a profile", tc.value)
			continue
		}
		if variant != tc.variant {
			t.Errorf("parseProfileName(%q) = %d, want %d", tc.value, variant, tc.variant)
		}
	}
	// Help and errors list profiles by String, so every name they print must
	// parse back to its variant.
	for _, variant := range profiles {
		if got, ok := parseProfileName(variant.String()); !ok || got != variant {
			t.Errorf("parseProfileName(%q) = %v, %v; want %v", variant, got, ok, variant)
		}
	}
	for _, obsolete := range []string{"legacy", "c", "compat", "c-reference"} {
		if _, ok := parseProfileName(obsolete); ok {
			t.Errorf("parseProfileName accepted obsolete alias %q", obsolete)
		}
	}
	if _, ok := parseProfileName("future"); ok {
		t.Error("parseProfileName accepted an unknown profile")
	}
}

// --profile restricts decoding rather than forcing it, so a subset has to be
// reachable and has to be exactly the subset asked for. The names come from
// what this build compiled, since the decoder families are additive build
// tags.
//
// Every expectation here is an exact mask. A parser that ignored its argument
// and returned the whole compiled set would satisfy any weaker relation - a
// containment or a bit count - which is the shape the first version of this
// test had.
func TestParseDecodeProfilesBuildsASubsetMask(t *testing.T) {
	names := profileNames(compiledDecodeProfiles())
	mask := func(name string) wire.Capabilities {
		t.Helper()
		variant, ok := parseProfileName(name)
		if !ok {
			t.Fatalf("parseProfileName(%q) rejected a compiled profile", name)
		}
		return variant.Mask()
	}

	var want wire.Capabilities
	for _, name := range names {
		want |= mask(name)
	}
	got, err := parseDecodeProfiles(names)
	if err != nil {
		t.Fatalf("parseDecodeProfiles(%v): %v", names, err)
	}
	if got != want {
		t.Fatalf("parseDecodeProfiles(%v) = %d, want %d", names, got, want)
	}

	for _, n := range []int{1, 2} {
		if len(names) < n {
			continue
		}
		var wantPrefix wire.Capabilities
		for _, name := range names[:n] {
			wantPrefix |= mask(name)
		}
		prefix, err := parseDecodeProfiles(names[:n])
		if err != nil {
			t.Fatalf("parseDecodeProfiles(%v): %v", names[:n], err)
		}
		if prefix != wantPrefix {
			t.Fatalf("parseDecodeProfiles(%v) = %d, want %d", names[:n], prefix, wantPrefix)
		}
	}

	if _, err := parseDecodeProfiles(nil); err == nil {
		t.Error("parseDecodeProfiles accepted an empty list")
	}
}

// A request naming one compiled and one uncompiled profile has to fail, not
// quietly read through the compiled half. That is the failure a restriction
// exists to prevent: the read would succeed through a decoder the caller was
// trying to exclude, and nothing would say so.
func TestParseDecodeProfilesRejectsAMixedRequest(t *testing.T) {
	compiled := read.CompiledCapabilities()
	missing := ""
	for _, variant := range profiles {
		if !compiled.Has(variant) {
			missing = variant.String()
			break
		}
	}
	if missing == "" {
		t.Skip("every profile's decoder is compiled into this build")
	}
	names := profileNames(compiledDecodeProfiles())
	if len(names) == 0 {
		t.Fatal("no decoder profile is compiled at all")
	}
	if _, err := parseDecodeProfiles([]string{names[0], missing}); err == nil {
		t.Fatalf("parseDecodeProfiles accepted uncompiled %q alongside %q", missing, names[0])
	}
}

// Encode shares decode's vocabulary but writes one format, so it must accept
// exactly the profiles this build's encoder writes and refuse the rest by
// name, including pre-v2-c, which only ever has a decoder.
func TestParseEncodeProfile(t *testing.T) {
	for _, profile := range profiles {
		variant, err := parseEncodeProfile(profile.String())
		if slices.Contains(encodeProfiles, profile) {
			if err != nil || variant != profile {
				t.Errorf("parseEncodeProfile(%q) = %v, %v; want %v", profile, variant, err, profile)
			}
			continue
		}
		if err == nil {
			t.Errorf("parseEncodeProfile(%q) accepted a profile no compiled encoder writes", profile)
		}
	}
	if _, err := parseEncodeProfile("iso,hc"); err == nil {
		t.Error("parseEncodeProfile accepted a list")
	}
}

// A symbol entry's level is optional and an omitted one is level 0, on the
// primary and on a secondary alike, in a spec that mixes both forms.
func TestEncodeSymbolsOptionalECC(t *testing.T) {
	dir := t.TempDir()
	encodeTo := func(spec string) []byte {
		t.Helper()
		path := filepath.Join(dir, "code.png")
		if err := runEncode([]string{"-i", "optional level", "-s", spec, "-o", path}); err != nil {
			t.Fatalf("encode -s %s: %v", spec, err)
		}
		code, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		return code
	}
	for _, pair := range [][2]string{
		{"0:4x4,2:4x4:5", "0:4x4:0,2:4x4:5"},
		{"0:4x4:5,2:4x4", "0:4x4:5,2:4x4:0"},
	} {
		if !bytes.Equal(encodeTo(pair[0]), encodeTo(pair[1])) {
			t.Errorf("-s %s encodes differently from -s %s", pair[0], pair[1])
		}
	}
	for _, spec := range []string{"", "0", "0:4x4:0:1", "0:4x4:", "0:4x4:x", "0:4x4,"} {
		err := runEncode([]string{"-i", "x", "-s", spec, "-o", filepath.Join(dir, "bad.png")})
		var usage usageError
		if !errors.As(err, &usage) {
			t.Errorf("-s %q: got %v, want a usage error", spec, err)
		}
	}
}

func TestEncodeInputExplicitEmptyLiteral(t *testing.T) {
	data, err := encodeInput("", true)
	if err != nil {
		t.Fatalf("encodeInput: %v", err)
	}
	if len(data) != 0 {
		t.Fatalf("encodeInput returned %q, want empty literal", data)
	}
}

func TestEncodeInputLiteral(t *testing.T) {
	data, err := encodeInput("hello", true)
	if err != nil {
		t.Fatalf("encodeInput: %v", err)
	}
	if string(data) != "hello" {
		t.Fatalf("encodeInput returned %q, want hello", data)
	}
}

func TestEncodeInputDashLiteral(t *testing.T) {
	data, err := encodeInput("-", true)
	if err != nil {
		t.Fatalf("encodeInput: %v", err)
	}
	if string(data) != "-" {
		t.Fatalf("encodeInput returned %q, want dash literal", data)
	}
}

func TestEncodeInputDefaultReadsStdin(t *testing.T) {
	oldStdin := os.Stdin
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	t.Cleanup(func() {
		os.Stdin = oldStdin
		r.Close()
	})
	os.Stdin = r
	if _, err := w.WriteString("from stdin"); err != nil {
		t.Fatalf("write pipe: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("close pipe writer: %v", err)
	}

	data, err := encodeInput("", false)
	if err != nil {
		t.Fatalf("encodeInput: %v", err)
	}
	if string(data) != "from stdin" {
		t.Fatalf("encodeInput returned %q, want stdin payload", data)
	}
}

func TestWritePayloadDashWritesStdout(t *testing.T) {
	out := captureStdout(t, func() error {
		return writePayload("-", []byte("payload"))
	})
	if string(out) != "payload" {
		t.Fatalf("writePayload wrote %q, want payload", out)
	}
}

func TestWritePNGDashWritesStdout(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 1, 1))
	img.SetNRGBA(0, 0, color.NRGBA{R: 12, G: 34, B: 56, A: 255})

	out := captureStdout(t, func() error {
		return writePNG("-", img)
	})
	decoded, err := png.Decode(bytes.NewReader(out))
	if err != nil {
		t.Fatalf("decode stdout png: %v", err)
	}
	if got := decoded.Bounds().Size(); got != image.Pt(1, 1) {
		t.Fatalf("decoded PNG size = %v, want 1x1", got)
	}
}

func TestWritePNGFileReturnsCloseError(t *testing.T) {
	want := errors.New("close failed")
	w := &closeErrorWriter{err: want}
	img := image.NewNRGBA(image.Rect(0, 0, 1, 1))
	if err := writePNGFile(w, img, "out.png"); !errors.Is(err, want) {
		t.Fatalf("writePNGFile error = %v, want close error", err)
	}
}

func captureStdout(t *testing.T, fn func() error) []byte {
	t.Helper()
	oldStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	os.Stdout = w
	callErr := fn()
	closeErr := w.Close()
	os.Stdout = oldStdout
	defer r.Close()
	if callErr != nil {
		t.Fatalf("write stdout: %v", callErr)
	}
	if closeErr != nil {
		t.Fatalf("close stdout writer: %v", closeErr)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read stdout: %v", err)
	}
	return out
}

// The CPU-route switch is a debugging control, so it has to work and it has to
// stay out of the help text. Both properties are asserted here because the
// usage text is hand-written: nothing else would notice it being listed.
func TestDecodeNoGPUIsAcceptedAndHidden(t *testing.T) {
	defer detect.SetGPURoutesDisabled(false)
	if err := runDecode([]string{"--no-gpu", "testdata/does-not-exist.png"}); err == nil {
		t.Fatal("runDecode accepted a missing image")
	} else if strings.Contains(err.Error(), "unknown flag") {
		t.Fatalf("--no-gpu was rejected: %v", err)
	}
	if !detect.GPURoutesDisabled() {
		t.Fatal("--no-gpu did not disable the GPU routes")
	}

	var out bytes.Buffer
	decodeUsage(&out)
	if strings.Contains(out.String(), "no-gpu") {
		t.Fatalf("decode usage lists the hidden flag:\n%s", out.String())
	}
}

func TestDecodeFormatReport(t *testing.T) {
	report := read.RouteReport{
		Decoded: true, Variant: wire.BSI,
		Symbols: []decode.SymbolInfo{
			{Host: -1, Side: -1, Modules: image.Pt(33, 33), Meta: core.Metadata{
				NC: 3, MaskType: 2, SideVersion: image.Pt(4, 4), ECL: image.Pt(4, 7),
			}},
			{Host: 0, Side: 3, Position: 4, Modules: image.Pt(29, 33), Meta: core.Metadata{
				SideVersion: image.Pt(3, 4), ECL: image.Pt(3, 4),
			}},
			{Host: 1, Side: 3, Position: 12, Modules: image.Pt(29, 33), Meta: core.Metadata{
				SideVersion: image.Pt(3, 4), ECL: image.Pt(3, 4),
			}},
		},
	}
	var out bytes.Buffer
	writeFormat(&out, report)
	want := "format: profile=bsi colors=16 mask=2 symbols=3\n" +
		"symbol: ordinal=0 position=0 dock=primary modules=33x33 version=4x4 ecc=wc4,wr7 coderate=0.43\n" +
		"symbol: ordinal=1 position=4 dock=right host-ordinal=0 modules=29x33 version=3x4 ecc=wc3,wr4 coderate=0.25\n" +
		"symbol: ordinal=2 position=12 dock=right host-ordinal=1 modules=29x33 version=3x4 ecc=wc3,wr4 coderate=0.25\n"
	if out.String() != want {
		t.Fatalf("format report:\n%s\nwant:\n%s", out.String(), want)
	}

	// Only a chain longer than a code this small can leave the numbered
	// positions, so the printing of one is checked on the line alone.
	out.Reset()
	report.Symbols[2].Position = -1
	writeFormat(&out, report)
	if !strings.Contains(out.String(), "symbol: ordinal=2 position=none dock=right host-ordinal=1 ") {
		t.Fatalf("a symbol off the numbered positions:\n%s\nwant position=none", out.String())
	}

	out.Reset()
	writeFormat(&out, read.RouteReport{})
	if out.Len() != 0 {
		t.Fatalf("a failed read reported a format:\n%s", out.String())
	}
}

func TestDecodeTimeReport(t *testing.T) {
	cold := decodeTimes{
		image: 1500 * time.Microsecond, decode: 125 * time.Millisecond, total: 61234567 * time.Microsecond,
		data: 2000,
	}
	unmatched := cold
	unmatched.warm = 40 * time.Millisecond
	warm := unmatched
	warm.warmRead = true
	for _, tc := range []struct {
		name  string
		times decodeTimes
		want  string
	}{
		// Only a warm read that returned the first read's payload has a rate.
		{"cold", cold, "image\t0m0,002s\ndecode\t0m0,125s\ntotal\t1m1,235s\n"},
		{"warm", warm, "image\t0m0,002s\ndecode\t0m0,125s\nwarm\t0m0,040s\ntotal\t1m1,235s\nfps\t25,0\ngoodput\t48,8KiB/s\n"},
		{"warm failed or differs", unmatched, "image\t0m0,002s\ndecode\t0m0,125s\nwarm\t0m0,040s\ntotal\t1m1,235s\n"},
	} {
		var out bytes.Buffer
		tc.times.write(&out)
		if out.String() != tc.want {
			t.Errorf("%s:\n%q\nwant:\n%q", tc.name, out.String(), tc.want)
		}
	}
}

func TestByteRate(t *testing.T) {
	for _, tc := range []struct {
		rate float64
		want string
	}{
		{300, "300,0B/s"},
		{1023, "1023,0B/s"},
		{1024, "1,0KiB/s"},
		{1536 * 1024, "1,5MiB/s"},
		{4096 * 1024 * 1024, "4096,0MiB/s"},
	} {
		if got := byteRate(tc.rate); got != tc.want {
			t.Errorf("byteRate(%v) = %q, want %q", tc.rate, got, tc.want)
		}
	}
}

// runDecodeOn runs the decode command on img fed through stdin. With shared
// set, stdout and stderr are one pipe, as on a terminal, so stdout carries how
// the two interleave; otherwise they come back apart.
func runDecodeOn(t *testing.T, img image.Image, shared bool, args ...string) (stdout, stderr string, err error) {
	t.Helper()
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	pipe := func() (*os.File, *os.File) {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatalf("pipe: %v", err)
		}
		return r, w
	}
	inR, inW := pipe()
	outR, outW := pipe()
	errR, errW := outR, outW
	if !shared {
		errR, errW = pipe()
	}
	drain := func(r *os.File) <-chan string {
		done := make(chan string, 1)
		go func() {
			b, _ := io.ReadAll(r)
			done <- string(b)
		}()
		return done
	}
	outDone, errDone := drain(outR), (<-chan string)(nil)
	if !shared {
		errDone = drain(errR)
	}
	go func() {
		inW.Write(encoded.Bytes())
		inW.Close()
	}()

	oldIn, oldOut, oldErr := os.Stdin, os.Stdout, os.Stderr
	os.Stdin, os.Stdout, os.Stderr = inR, outW, errW
	err = runDecode(append(args, "-"))
	os.Stdin, os.Stdout, os.Stderr = oldIn, oldOut, oldErr

	inR.Close()
	outW.Close()
	stdout = <-outDone
	if !shared {
		errW.Close()
		stderr = <-errDone
	}
	return stdout, stderr, err
}

func encodedPayload(t *testing.T, text string) (image.Image, string) {
	t.Helper()
	img, err := jabcode.NewEncoder().Encode([]byte(text))
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	payload, err := jabcode.Decode(img)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if bytes.HasSuffix(payload, []byte("\n")) {
		t.Fatalf("payload %q ends in a newline; these tests need one that does not", payload)
	}
	return img, string(payload)
}

// The payload goes out first and untouched, the route and format block next,
// the times last, so their total covers the payload write; empty lines on
// stderr set the blocks apart.
func TestDecodeReportsFollowThePayload(t *testing.T) {
	img, payload := encodedPayload(t, "report order")

	stdout, stderr, err := runDecodeOn(t, img, false, "-rf", "--time-warm")
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if stdout != payload {
		t.Fatalf("stdout = %q, want exactly the payload %q", stdout, payload)
	}
	// Apart from the payload, stderr needs no separator before its first block.
	if !strings.HasPrefix(stderr, "route: decoded=true") {
		t.Fatalf("stderr does not open with the route line:\n%s", stderr)
	}
	format := strings.Index(stderr, "\nformat: ")
	times := strings.Index(stderr, "\n\nimage\t")
	if format < 0 || times < format || !strings.Contains(stderr[times:], "\nfps\t") ||
		!strings.Contains(stderr[times:], "\ngoodput\t") {
		t.Fatalf("stderr blocks out of order or unseparated:\n%s", stderr)
	}

	// On one stream the payload line is ended and set off before the reports.
	shared, _, err := runDecodeOn(t, img, true, "-rf", "--time-warm")
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !strings.HasPrefix(shared, payload+"\n\nroute: decoded=true") {
		t.Fatalf("shared stream does not open with the payload and an empty line:\n%q", shared)
	}

	// Without a report flag nothing follows the payload, not even a newline.
	shared, _, err = runDecodeOn(t, img, true)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if shared != payload {
		t.Fatalf("plain decode wrote %q, want exactly the payload %q", shared, payload)
	}
}

// Goodput counts the application data, not the reader transmission the
// command writes. Each backslash doubles in the transmission, behind the
// symbology identifier, so counting the wrong one is off by far more than the
// printed values' rounding. Every read route builds its own result, so each is
// checked.
func TestDecodeGoodputCountsApplicationData(t *testing.T) {
	data := bytes.Repeat([]byte(`\`), 64)
	img, err := jabcode.NewEncoder().Encode(data)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	transmission := "]j1" + strings.Repeat(`\\`, len(data))
	for _, flags := range [][]string{nil, {"-r"}, {"--profile", wire.ISO23634.String()}} {
		stdout, stderr, err := runDecodeOn(t, img, false, append(flags, "--time-warm")...)
		if err != nil {
			t.Fatalf("decode %v: %v", flags, err)
		}
		if stdout != transmission {
			t.Fatalf("decode %v wrote %q, want the reader transmission %q", flags, stdout, transmission)
		}
		perFrame := timeValue(t, stderr, "goodput") / timeValue(t, stderr, "fps")
		if math.Abs(perFrame/float64(len(data))-1) > 0.25 {
			t.Errorf("decode %v: goodput / fps = %.1f bytes per frame, want the %d application bytes:\n%s",
				flags, perFrame, len(data), stderr)
		}
	}
}

// timeValue reads the value of a time block line, a byte rate in bytes per
// second.
func timeValue(t *testing.T, block, label string) float64 {
	t.Helper()
	_, value, ok := strings.Cut(block, "\n"+label+"\t")
	if !ok {
		t.Fatalf("no %s line:\n%s", label, block)
	}
	value, _, _ = strings.Cut(value, "\n")
	scale := 1.0
	for _, unit := range []struct {
		suffix string
		scale  float64
	}{{"MiB/s", 1 << 20}, {"KiB/s", 1 << 10}, {"B/s", 1}} {
		if number, ok := strings.CutSuffix(value, unit.suffix); ok {
			value, scale = number, unit.scale
			break
		}
	}
	v, err := strconv.ParseFloat(strings.Replace(value, ",", ".", 1), 64)
	if err != nil {
		t.Fatalf("%s line %q: %v", label, value, err)
	}
	return v * scale
}

// The GPU stages are a block of their own ahead of the other reports, with the
// warm read's batches in it, and nothing of them follows the times.
func TestDecodeGPUStagesPrecedeTheReports(t *testing.T) {
	img, err := jabcode.NewEncoder(jabcode.WithModuleSize(64)).Encode([]byte("stage order"))
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	b := img.Bounds()
	if err := detect.AutomaticGPURouteAvailable(b.Dx(), b.Dy()); err != nil {
		t.Skipf("automatic device route unavailable: %v", err)
	}
	read.WarmGPUForFrame(b.Dx(), b.Dy())
	detect.WaitAutomaticGPUDecodeWarm()
	t.Cleanup(phaseprobe.DisableStages)
	_, stderr, err := runDecodeOn(t, img, false, "-rf", "--time-warm", "--gpu-stages")
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	stages, reports, found := strings.Cut(stderr, "\n\n")
	if !found || !strings.HasPrefix(reports, "route: decoded=true") || strings.Contains(reports, "STAGE") {
		t.Fatalf("stages and reports out of order or unseparated:\n%s", stderr)
	}
	for _, line := range strings.Split(stages, "\n") {
		if !strings.HasPrefix(line, "STAGE") {
			t.Fatalf("the stage block holds %q", line)
		}
	}
}

// A failed payload write ends the command before any report, so no timing
// summary claims a run that did not complete.
func TestDecodeWriteFailureWritesNoReports(t *testing.T) {
	img, _ := encodedPayload(t, "unwritable")
	_, stderr, err := runDecodeOn(t, img, false, "-rft", "-o", "no-such-directory/payload.bin")
	if err == nil {
		t.Fatal("decode succeeded writing into a missing directory")
	}
	if stderr != "" {
		t.Fatalf("reports written after a failed write:\n%s", stderr)
	}
}

// A failed read still reports its route and times, but has no format and no
// rate.
func TestDecodeFailedReadReports(t *testing.T) {
	blank := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for i := range blank.Pix {
		blank.Pix[i] = 0xff
	}
	stdout, stderr, err := runDecodeOn(t, blank, false, "-rf", "--time-warm")
	if err == nil {
		t.Fatal("a blank image decoded")
	}
	if stdout != "" {
		t.Fatalf("a failed read wrote a payload: %q", stdout)
	}
	if !strings.HasPrefix(stderr, "route: decoded=false") || strings.Contains(stderr, "format:") ||
		!strings.Contains(stderr, "\n\nimage\t") || !strings.Contains(stderr, "\nwarm\t") ||
		strings.Contains(stderr, "fps") || strings.Contains(stderr, "goodput") {
		t.Fatalf("failed-read reports:\n%s", stderr)
	}
}

func TestDecodeDiagExcludesTheReports(t *testing.T) {
	for _, flag := range []string{"-r", "-f", "-t", "--time-warm"} {
		err := runDecode([]string{"-d", flag, "testdata/does-not-exist.png"})
		var usage usageError
		if !errors.As(err, &usage) {
			t.Errorf("-d %s: got %v, want a usage error", flag, err)
		}
	}
}

func TestDecodeReportsAreAdvertised(t *testing.T) {
	var out bytes.Buffer
	decodeUsage(&out)
	for _, flag := range []string{"--route", "--format", "--time", "--time-warm", "--timing", "--gpu-stages"} {
		if !strings.Contains(out.String(), flag) {
			t.Errorf("decode usage omits %s:\n%s", flag, out.String())
		}
	}
}
