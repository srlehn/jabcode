// Command jabcode encodes and decodes JAB Code symbols.
package main

import (
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	"image/png"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/vp8"
	_ "golang.org/x/image/vp8l"
	_ "golang.org/x/image/webp"

	_ "github.com/gen2brain/avif"
	_ "github.com/gen2brain/heic"
	"github.com/spf13/pflag"

	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/diag"
	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/read"
	"github.com/srlehn/jabcode/internal/wire"
)

type usageError string

func (e usageError) Error() string { return string(e) }

const encodeInputFlagName = "input"

func main() {
	err := run(os.Args[1:])
	phaseprobe.Markf("main.run.done", "error=%t", err != nil)
	if err != nil {
		if _, ok := err.(usageError); ok {
			fmt.Fprintln(os.Stderr, err)
			phaseprobe.Dump(os.Stderr)
			os.Exit(2)
		}
		fmt.Fprintln(os.Stderr, "jabcode:", err)
		phaseprobe.Dump(os.Stderr)
		os.Exit(1)
	}
	phaseprobe.Mark("main.return")
	phaseprobe.Dump(os.Stderr)
}

func run(args []string) error {
	if len(args) == 0 {
		rootUsage(os.Stderr)
		return usageError("missing command")
	}
	switch args[0] {
	case "-h", "--help", "help":
		rootUsage(os.Stdout)
		return nil
	case "encode":
		return runEncode(args[1:])
	case "decode":
		return runDecode(args[1:])
	default:
		rootUsage(os.Stderr)
		return usageError(fmt.Sprintf("unknown command %q", args[0]))
	}
}

func rootUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: jabcode <command> [flags]")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "commands:")
	fmt.Fprintln(w, "  encode   encode stdin or literal text to a PNG JAB Code")
	fmt.Fprintln(w, "  decode   decode an image to bytes")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "run \"jabcode <command> --help\" for command flags")
}

func runEncode(args []string) error {
	var literal string
	var output string
	var colors int
	var moduleSize int
	var eccLevel int
	var symbols string
	var profileName string

	fs := pflag.NewFlagSet("encode", pflag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVarP(&literal, encodeInputFlagName, "i", "", "literal input text instead of stdin")
	fs.StringVarP(&output, "output", "o", "", "output PNG file, or stdout when empty or -")
	fs.IntVarP(&colors, "colors", "c", 8, "number of module colors")
	fs.IntVarP(&moduleSize, "module-size", "m", 12, "module size in pixels")
	fs.IntVarP(&eccLevel, "ecc-level", "e", 0, "error correction level, 0 selects the default")
	fs.StringVarP(&symbols, "symbols", "s", "", "multi-symbol spec: pos:WxH:ecc[,pos:WxH:ecc...]")
	fs.StringVar(&profileName, profileFlagName, "iso", "output profile")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, pflag.ErrHelp) {
			encodeUsage(os.Stdout)
			return nil
		}
		encodeUsage(os.Stderr)
		return usageError(fmt.Sprintf("encode: %v", err))
	}
	if fs.NArg() != 0 {
		encodeUsage(os.Stderr)
		return usageError("encode takes no positional arguments")
	}

	data, err := encodeInput(literal, fs.Changed(encodeInputFlagName))
	if err != nil {
		return err
	}
	profile, err := parseEncodeProfile(profileName)
	if err != nil {
		return usageError(fmt.Sprintf("encode: %v", err))
	}
	opts := []jabcode.Option{
		jabcode.WithColors(colors),
		jabcode.WithModuleSize(moduleSize),
		jabcode.WithECCLevel(eccLevel),
	}
	if profileOption := encodeProfileOption(profile); profileOption != nil {
		opts = append(opts, profileOption)
	}
	if symbols != "" {
		pos, vers, ecc, err := parseSymbols(symbols)
		if err != nil {
			return usageError(fmt.Sprintf("encode: %v", err))
		}
		opts = append(opts, jabcode.WithSymbols(pos, vers, ecc))
	}
	if colors > 8 {
		switch profile {
		case wire.ISOHighColor:
			fmt.Fprintf(os.Stderr, "warning: %d-color symbols use the non-standard high-color extension; use 4 or 8 for ISO/IEC 23634 interoperability.\n", colors)
		case wire.BSI:
			fmt.Fprintf(os.Stderr, "warning: %d-color BSI symbols are intended for lossless or scanner-grade use; prefer 4 or 8 for camera scanning.\n", colors)
		}
	}
	img, err := jabcode.NewEncoder(opts...).Encode(data)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}
	return writePNG(output, img)
}

func encodeUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: jabcode encode [flags]")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "reads stdin or -i text; writes PNG to stdout or -o file")
	fmt.Fprintln(w, "default encoder: ISO/IEC 23634")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "examples:")
	fmt.Fprintln(w, "  printf hello | jabcode encode -o hello.png")
	fmt.Fprintln(w, "  jabcode encode -i hello -o hello.png")
	fmt.Fprintln(w, "  jabcode encode -s 0:4x4:0,2:4x4:0 -o cascade.png < payload.bin")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "flags:")
	fmt.Fprintln(w, "  -i, --input string        literal input text; omit it to read stdin")
	fmt.Fprintln(w, "  -o, --output file         output PNG file, or - for stdout")
	fmt.Fprintf(w, "      --profile name        write this profile: %s\n", profileChoices(encodeProfiles))
	fmt.Fprintln(w, "                            default: iso")
	encodeColorsUsage(w)
	fmt.Fprintln(w, "  -m, --module-size px      module size in pixels, default 12")
	fmt.Fprintln(w, "  -e, --ecc-level n         error correction level, 0 selects the default")
	fmt.Fprintln(w, "  -s, --symbols spec        pos:WxH:ecc[,pos:WxH:ecc...]")
	fmt.Fprintln(w, "  -h, --help                show help")
}

// parseEncodeProfile takes exactly one profile, because an encoder writes one
// format; the names are the ones decode takes.
func parseEncodeProfile(value string) (wire.Variant, error) {
	variant, ok := parseProfileName(value)
	if !ok {
		return 0, fmt.Errorf("invalid profile %q (compiled encoders: %s)", value, profileChoices(encodeProfiles))
	}
	if !slices.Contains(encodeProfiles, variant) {
		return 0, fmt.Errorf("no compiled encoder writes profile %q (compiled encoders: %s)", value, profileChoices(encodeProfiles))
	}
	return variant, nil
}

func encodeInput(literal string, hasLiteral bool) ([]byte, error) {
	if hasLiteral {
		return []byte(literal), nil
	}
	data, err := io.ReadAll(os.Stdin)
	if err != nil {
		return nil, fmt.Errorf("read stdin: %w", err)
	}
	return data, nil
}

func writePNG(path string, img image.Image) error {
	if path == "" || path == "-" {
		if err := png.Encode(os.Stdout, img); err != nil {
			return fmt.Errorf("write png: %w", err)
		}
		return nil
	}
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	return writePNGFile(f, img, path)
}

func writePNGFile(w io.WriteCloser, img image.Image, path string) error {
	if err := png.Encode(w, img); err != nil {
		_ = w.Close()
		return fmt.Errorf("write png %s: %w", path, err)
	}
	if err := w.Close(); err != nil {
		return fmt.Errorf("close png %s: %w", path, err)
	}
	return nil
}

func parseSymbols(spec string) ([]int, []image.Point, []int, error) {
	entries := strings.Split(spec, ",")
	pos := make([]int, len(entries))
	vers := make([]image.Point, len(entries))
	ecc := make([]int, len(entries))
	for i, entry := range entries {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			return nil, nil, nil, fmt.Errorf("empty symbol entry")
		}
		fields := strings.Split(entry, ":")
		if len(fields) != 3 {
			return nil, nil, nil, fmt.Errorf("invalid symbol %q, want pos:WxH:ecc", entry)
		}
		var err error
		pos[i], err = parseIntField(fields[0], "position")
		if err != nil {
			return nil, nil, nil, err
		}
		wh := strings.SplitN(strings.ToLower(strings.TrimSpace(fields[1])), "x", 2)
		if len(wh) != 2 {
			return nil, nil, nil, fmt.Errorf("invalid version %q, want WxH", fields[1])
		}
		w, err := parseIntField(wh[0], "version width")
		if err != nil {
			return nil, nil, nil, err
		}
		h, err := parseIntField(wh[1], "version height")
		if err != nil {
			return nil, nil, nil, err
		}
		vers[i] = image.Pt(w, h)
		ecc[i], err = parseIntField(fields[2], "ecc")
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return pos, vers, ecc, nil
}

func parseIntField(s, name string) (int, error) {
	v, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q", name, s)
	}
	return v, nil
}

func runDecode(args []string) error {
	var output string
	var wantDiag bool
	var wantRoute bool
	var diagOut string
	var diagTypes []string
	var profileValues []string
	var noGPU bool
	var wantTiming bool
	var wantFormat bool
	var wantTime bool
	var wantWarm bool

	fs := pflag.NewFlagSet("decode", pflag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVarP(&output, "output", "o", "", "output payload file, or stdout when empty or -")
	fs.BoolVarP(&wantRoute, "route", "r", false, "write the winning search route to stderr")
	fs.BoolVarP(&wantFormat, "format", "f", false, "write the decoded code's format to stderr")
	fs.BoolVarP(&wantTime, "time", "t", false, "write decode times to stderr")
	fs.BoolVar(&wantWarm, "time-warm", false, "also time a second decode of the same image, implies --time")
	fs.BoolVarP(&wantDiag, "diag", "d", false, "write diagnostics to stderr")
	fs.StringVarP(&diagOut, "diag-out", "D", "", "diagnostic image output directory, implies --diag")
	fs.StringSliceVar(&diagTypes, "diag-types", nil,
		"comma-separated diagnostic image types to write, default all: "+strings.Join(diag.DiagImageTypes, ","))
	fs.StringSliceVar(&profileValues, profileFlagName, nil, "restrict decoding to these compiled profiles")
	// Hidden: pinning the read to the CPU route is for comparing the two routes
	// by hand, not something a caller should reach for. It is a flag rather than
	// an environment variable so a run's own command line records which route it
	// took, and hidden so the help text does not present the slow route as a
	// supported choice.
	fs.BoolVar(&noGPU, "no-gpu", false, "force the CPU route")
	fs.BoolVar(&wantTiming, "timing", false, "write coarse decode phase timings to stderr")
	if err := fs.MarkHidden("no-gpu"); err != nil {
		return err
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, pflag.ErrHelp) {
			decodeUsage(os.Stdout)
			return nil
		}
		decodeUsage(os.Stderr)
		return usageError(fmt.Sprintf("decode: %v", err))
	}
	if fs.NArg() != 1 {
		decodeUsage(os.Stderr)
		return usageError("decode needs exactly one image path")
	}
	if wantTiming {
		phaseprobe.Enable()
		phaseprobe.Mark("timing.enable")
	}
	if diagOut != "" {
		wantDiag = true
	}
	if wantWarm {
		wantTime = true
	}
	// A list of only unknown names would otherwise select nothing and write no
	// images at all, which reads as a broken run rather than a typo.
	for _, t := range diagTypes {
		if !slices.Contains(diag.DiagImageTypes, t) {
			return usageError(fmt.Sprintf("decode: unknown --diag-types %q, known types: %s",
				t, strings.Join(diag.DiagImageTypes, ",")))
		}
	}
	detect.SetGPURoutesDisabled(noGPU)
	capabilities := read.CompiledCapabilities()
	explicitOnly := fs.Changed(profileFlagName)
	var err error
	if explicitOnly {
		capabilities, err = parseDecodeProfiles(profileValues)
		if err != nil {
			return usageError(fmt.Sprintf("decode: %v", err))
		}
	}

	imageStart := time.Now()
	img, err := readImage(fs.Arg(0))
	if err != nil {
		return err
	}
	imageTime := time.Since(imageStart)
	decodeOnce := func() ([]byte, read.RouteReport, error) {
		if wantRoute || wantFormat {
			return read.DecodeWithRouteCapabilities(img, capabilities)
		}
		if explicitOnly {
			data, err := read.DecodeCapabilities(img, capabilities)
			return data, read.RouteReport{}, err
		}
		// The unrestricted read goes through the public entry point, so the CLI
		// exercises the same panic guard a library caller gets.
		data, err := jabcode.Decode(img)
		return data, read.RouteReport{}, err
	}
	var data []byte
	var report read.RouteReport
	phaseprobe.Mark("decode.call.start")
	decodeStart := time.Now()
	if wantDiag {
		data, err = diag.DiagnoseCapabilities(img, os.Stderr, diagOut, fs.Arg(0), capabilities, diagTypes)
	} else {
		data, report, err = decodeOnce()
	}
	decodeTime := time.Since(decodeStart)
	phaseprobe.Markf("decode.call.end", "error=%t", err != nil)
	// The reports cover a failed read too - the route line names the furthest
	// rung then - so they are written before the error is returned. A
	// diagnostic read has its own report and is not timed, its tracing being
	// what a time would measure.
	if !wantDiag {
		if wantRoute {
			fmt.Fprintf(os.Stderr, "route: %s\n", report)
		}
		if wantFormat {
			writeFormat(os.Stderr, report)
		}
		if wantTime {
			times := decodeTimes{image: imageTime, decode: decodeTime}
			if wantWarm {
				// A second read of the same frame pays none of the one-time
				// device setup and first-use costs the first may have waited
				// on, so it is the per-frame cost a stream would see. It doubles
				// the decode work, so only its own flag asks for it.
				warmStart := time.Now()
				_, _, _ = decodeOnce()
				times.warm = time.Since(warmStart)
			}
			times.total = time.Since(started)
			times.write(os.Stderr)
		}
	}
	if err != nil {
		return fmt.Errorf("decode: %w", err)
	}
	phaseprobe.Mark("payload.write.start")
	err = writePayload(output, data)
	phaseprobe.Markf("payload.write.end", "error=%t", err != nil)
	return err
}

// started is as close to process start as this package sees: the runtime and
// every imported package have already initialised, and the process exit a
// shell's time also counts is still ahead.
var started = time.Now()

var dockSides = [4]string{"top", "bottom", "left", "right"}

// writeFormat reports what format a decoded code was, one line for the code and
// one per symbol. A failed read has no format and writes nothing.
func writeFormat(w io.Writer, report read.RouteReport) {
	symbols := report.Symbols
	if !report.Decoded || len(symbols) == 0 {
		return
	}
	// Colour mode and mask are declared by the primary alone and hold for every
	// symbol of the code.
	primary := symbols[0].Meta
	fmt.Fprintf(w, "format: profile=%s colors=%d mask=%d symbols=%d\n",
		report.Variant, 1<<(primary.NC+1), primary.MaskType, len(symbols))
	for i, s := range symbols {
		dock := "primary"
		if s.Host >= 0 {
			dock = fmt.Sprintf("%d:%s", s.Host, dockSides[s.Side])
		}
		// The wire carries LDPC weights, not the encoder's ECC level: an encoder
		// may trade a requested level for any stronger pair that fills the
		// symbol, so a level is not recoverable from a read.
		fmt.Fprintf(w, "symbol: index=%d dock=%s modules=%dx%d version=%dx%d ecc=wc%d,wr%d coderate=%.2f\n",
			i, dock, s.Modules.X, s.Modules.Y, s.Meta.SideVersion.X, s.Meta.SideVersion.Y,
			s.Meta.ECL.X, s.Meta.ECL.Y, 1-float64(s.Meta.ECL.X)/float64(s.Meta.ECL.Y))
	}
}

// decodeTimes is what --time reports about one read. warm is zero unless
// --time-warm ran the second read.
type decodeTimes struct {
	image, decode, warm, total time.Duration
}

// write lays the times out like bash's time builtin, so the block reads the
// same as the shell's own beside it. fps comes from the warm read when there
// is one, and otherwise from the first, which may include one-time setup.
func (t decodeTimes) write(w io.Writer) {
	fmt.Fprintf(w, "\nimage\t%s\ndecode\t%s\n", shellTime(t.image), shellTime(t.decode))
	frame := t.decode
	if t.warm > 0 {
		fmt.Fprintf(w, "warm\t%s\n", shellTime(t.warm))
		frame = t.warm
	}
	fps := strings.Replace(fmt.Sprintf("%.1f", float64(time.Second)/float64(frame)), ".", ",", 1)
	fmt.Fprintf(w, "total\t%s\nfps\t%s\n", shellTime(t.total), fps)
}

// shellTime formats d as bash's time builtin does: minutes, then seconds to the
// millisecond behind a decimal comma.
func shellTime(d time.Duration) string {
	ms := d.Round(time.Millisecond).Milliseconds()
	return fmt.Sprintf("%dm%d,%03ds", ms/60000, ms/1000%60, ms%1000)
}

func decodeUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: jabcode decode [flags] IMAGE")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "writes payload to stdout or -o file")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "examples:")
	fmt.Fprintln(w, "  jabcode decode code.png")
	fmt.Fprintln(w, "  jabcode decode -o payload.bin code.png")
	fmt.Fprintln(w, "  jabcode decode -d -D ./diag-images code.png")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "flags:")
	fmt.Fprintln(w, "  -o, --output file       output payload file, or - for stdout")
	fmt.Fprintf(w, "      --profile list      restrict decoding to these profiles: %s\n", profileChoices(compiledDecodeProfiles()))
	commaSeparated := "comma-separated"
	if example := decodeProfileExample(); example != "" {
		commaSeparated += ", e.g. " + example
	}
	fmt.Fprintf(w, "                          %s\n", commaSeparated)
	fmt.Fprintln(w, "                          default: try every compiled decoder")
	fmt.Fprintln(w, "                          ISO/IEC 23634 support in this port is experimental")
	fmt.Fprintln(w, "  -r, --route             write the winning search route to stderr")
	fmt.Fprintln(w, "  -f, --format            write the decoded code's format to stderr")
	fmt.Fprintln(w, "  -t, --time              write decode times to stderr")
	fmt.Fprintln(w, "      --time-warm         also time a second decode of the same image, the")
	fmt.Fprintln(w, "                          warm per-frame cost; doubles the decode work,")
	fmt.Fprintln(w, "                          implies --time")
	fmt.Fprintln(w, "  -d, --diag              write diagnostics to stderr")
	fmt.Fprintln(w, "  -D, --diag-out dir      write diagnostic images, implies --diag")
	fmt.Fprintln(w, "      --timing            write coarse decode phase timings to stderr")
	fmt.Fprintln(w, "      --diag-types list   comma-separated image types to write, default all:")
	fmt.Fprintf(w, "                          %s\n", strings.Join(diag.DiagImageTypes, ","))
	fmt.Fprintln(w, "  -h, --help              show help")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "image formats: PNG, JPEG, HEIC, AVIF, TIFF, WebP VP8 and WebP VP8L")
}

// parseDecodeProfiles turns the --profile names into one additive capability
// mask. The decoder has always taken a mask, so a subset like current-c,hc has
// to be reachable.
//
// Each name is checked against the build separately. A mask that silently
// dropped an uncompiled profile would leave the read succeeding through a
// different decoder than the one asked for, which is exactly what a restriction
// exists to prevent.
func parseDecodeProfiles(values []string) (wire.Capabilities, error) {
	compiled := read.CompiledCapabilities()
	choices := profileChoices(compiledDecodeProfiles())
	var capabilities wire.Capabilities
	for _, value := range values {
		variant, ok := parseProfileName(value)
		if !ok {
			return 0, fmt.Errorf("invalid profile %q (compiled decoders: %s)", value, choices)
		}
		if !compiled.Has(variant) {
			return 0, fmt.Errorf("profile %q was not compiled into this build", value)
		}
		capabilities |= variant.Mask()
	}
	if capabilities == 0 {
		return 0, fmt.Errorf("no profile named (compiled decoders: %s)", choices)
	}
	return capabilities, nil
}

// profileFlagName is shared by encode and decode so that one name set selects
// a wire format in either direction.
const profileFlagName = "profile"

// profiles is the --profile vocabulary in the order help lists it, each named
// by its String.
var profiles = []wire.Variant{
	wire.ISO23634, wire.ISOHighColor, wire.CurrentC, wire.BSI, wire.PreV2C,
}

func parseProfileName(value string) (wire.Variant, bool) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "iso", "iso-23634", "iso23634":
		return wire.ISO23634, true
	case "hc", "high-color", "high_color":
		return wire.ISOHighColor, true
	case "current-c", "current_c":
		return wire.CurrentC, true
	case "bsi":
		return wire.BSI, true
	case "pre-v2-c", "pre_v2_c":
		return wire.PreV2C, true
	default:
		return 0, false
	}
}

func compiledDecodeProfiles() []wire.Variant {
	capabilities := read.CompiledCapabilities()
	var variants []wire.Variant
	for _, variant := range profiles {
		if capabilities.Has(variant) {
			variants = append(variants, variant)
		}
	}
	return variants
}

func profileNames(variants []wire.Variant) []string {
	var names []string
	for _, variant := range profiles {
		if slices.Contains(variants, variant) {
			names = append(names, variant.String())
		}
	}
	return names
}

func profileChoices(variants []wire.Variant) string {
	return strings.Join(profileNames(variants), ", ")
}

// decodeProfileExample builds the help line's worked example out of what this
// build actually compiled. The decoder families are additive build tags, so an
// untagged build has one profile and no subset to demonstrate, and a fixed
// example would name profiles that build would reject if anyone ran it.
func decodeProfileExample() string {
	names := profileNames(compiledDecodeProfiles())
	if len(names) < 2 {
		return ""
	}
	return "--" + profileFlagName + " " + names[0] + "," + names[1]
}

func readImage(path string) (image.Image, error) {
	if path == "-" {
		img, _, err := image.Decode(os.Stdin)
		if err != nil {
			return nil, fmt.Errorf("decode image stdin: %w", err)
		}
		return img, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()
	// Decoding a capture is the longest stretch of host work a run has before it
	// needs a device, and the header alone says whether a device will be wanted
	// at all, so the two overlap. A format whose config cannot be read just
	// decodes without the head start; either way the reader has to be rewound,
	// because a failed DecodeConfig has still consumed part of it.
	phaseprobe.Mark("image.config.start")
	config, _, configErr := image.DecodeConfig(f)
	phaseprobe.Markf("image.config.end", "error=%t", configErr != nil)
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, fmt.Errorf("rewind image %s: %w", path, err)
	}
	if configErr == nil {
		phaseprobe.Markf("warm.request", "width=%d height=%d", config.Width, config.Height)
		read.WarmGPUForFrame(config.Width, config.Height)
	}
	phaseprobe.Mark("image.decode.start")
	img, _, err := image.Decode(f)
	phaseprobe.Markf("image.decode.end", "error=%t", err != nil)
	if err != nil {
		return nil, fmt.Errorf("decode image %s: %w", path, err)
	}
	return img, nil
}

func writePayload(path string, data []byte) error {
	if path == "" || path == "-" {
		_, err := os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
