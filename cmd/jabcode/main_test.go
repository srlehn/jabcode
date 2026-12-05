package main

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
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
			{Host: 0, Side: 3, Modules: image.Pt(29, 33), Meta: core.Metadata{
				SideVersion: image.Pt(3, 4), ECL: image.Pt(3, 4),
			}},
		},
	}
	var out bytes.Buffer
	writeFormat(&out, report)
	want := "format: profile=bsi colors=16 mask=2 symbols=2\n" +
		"symbol: index=0 dock=primary modules=33x33 version=4x4 ecc=wc4,wr7 coderate=0.43\n" +
		"symbol: index=1 dock=0:right modules=29x33 version=3x4 ecc=wc3,wr4 coderate=0.25\n"
	if out.String() != want {
		t.Fatalf("format report:\n%s\nwant:\n%s", out.String(), want)
	}

	out.Reset()
	writeFormat(&out, read.RouteReport{})
	if out.Len() != 0 {
		t.Fatalf("a failed read reported a format:\n%s", out.String())
	}
}

func TestDecodeTimeReport(t *testing.T) {
	times := decodeTimes{
		image: 1500 * time.Microsecond, decode: 125 * time.Millisecond, total: 61234567 * time.Microsecond,
	}
	var out bytes.Buffer
	times.write(&out)
	want := "\nimage\t0m0,002s\ndecode\t0m0,125s\ntotal\t1m1,235s\nfps\t8,0\n"
	if out.String() != want {
		t.Fatalf("time report:\n%q\nwant:\n%q", out.String(), want)
	}

	// With a warm read, fps is that read's.
	times.warm = 40 * time.Millisecond
	out.Reset()
	times.write(&out)
	want = "\nimage\t0m0,002s\ndecode\t0m0,125s\nwarm\t0m0,040s\ntotal\t1m1,235s\nfps\t25,0\n"
	if out.String() != want {
		t.Fatalf("warm time report:\n%q\nwant:\n%q", out.String(), want)
	}
}

func TestDecodeReportsAreAdvertised(t *testing.T) {
	var out bytes.Buffer
	decodeUsage(&out)
	for _, flag := range []string{"--route", "--format", "--time", "--time-warm", "--timing"} {
		if !strings.Contains(out.String(), flag) {
			t.Errorf("decode usage omits %s:\n%s", flag, out.String())
		}
	}
}
