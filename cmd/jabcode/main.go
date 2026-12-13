// Command jabcode encodes and decodes JAB Code symbols.
package main

import (
	"bytes"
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

	_ "github.com/gen2brain/avif"
	_ "github.com/gen2brain/heic"
	_ "github.com/kolesa-team/go-webp/v2/webp"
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
	fmt.Fprint(w, `usage: jabcode <command> [flags]

commands:
  encode   encode stdin or literal text to a PNG JAB Code
  decode   decode an image to bytes

run "jabcode <command> --help" for command flags
`)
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
	fs.StringVarP(&symbols, "symbols", "s", "", "multi-symbol spec: pos:WxH[:ecc][,pos:WxH[:ecc]...]")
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
	// An explicitly empty spec is malformed, not absent, so it must reach the
	// parser.
	if fs.Changed("symbols") {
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
	fmt.Fprintf(w, `usage: jabcode encode [flags]

reads stdin or -i text; writes PNG to stdout or -o file
default encoder: ISO/IEC 23634

examples:
  printf hello | jabcode encode -o hello.png
  jabcode encode -i hello -o hello.png
  jabcode encode -s 0:4x4,2:4x4 -o cascade.png < payload.bin

flags:
  -i, --input string        literal input text; omit it to read stdin
  -o, --output file         output PNG file, or - for stdout
      --profile name        write this profile: %s
                            default: iso
%s  -m, --module-size px      module size in pixels, default 12
  -e, --ecc-level n         error correction level, 0 selects the default
  -s, --symbols spec        pos:WxH[:ecc][,pos:WxH[:ecc]...]; an omitted
                            ecc is 0
  -h, --help                show help
`, profileChoices(encodeProfiles), encodeColorsUsage)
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
		if len(fields) != 2 && len(fields) != 3 {
			return nil, nil, nil, fmt.Errorf("invalid symbol %q, want pos:WxH[:ecc]", entry)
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
		// An omitted level stays 0, the same request as an explicit :0.
		if len(fields) == 3 {
			ecc[i], err = parseIntField(fields[2], "ecc")
			if err != nil {
				return nil, nil, nil, err
			}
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
	var wantGPUStages bool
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
	fs.BoolVar(&wantGPUStages, "gpu-stages", false, "write the GPU time of every batch stage to stderr")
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
	if wantGPUStages {
		phaseprobe.EnableStages()
	}
	if diagOut != "" {
		wantDiag = true
	}
	if wantWarm {
		wantTime = true
	}
	// A diagnostic read writes its own report, and its tracing is what a time
	// would measure.
	if wantDiag && (wantRoute || wantFormat || wantTime) {
		return usageError("decode: --diag cannot be combined with --route, --format or --time")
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
	// The command writes the reader transmission; the application data is what
	// goodput counts.
	decodeOnce := func() (jabcode.Message, read.RouteReport, error) {
		if wantRoute || wantFormat {
			message, report, err := read.DecodeMessageWithRouteCapabilities(img, capabilities)
			return cliMessage(message), report, err
		}
		if explicitOnly {
			message, err := read.DecodeMessageCapabilities(img, capabilities)
			return cliMessage(message), read.RouteReport{}, err
		}
		// The unrestricted read goes through the public entry point, so the CLI
		// exercises the same panic guard a library caller gets.
		message, err := jabcode.DecodeMessage(img)
		return message, read.RouteReport{}, err
	}
	var data []byte
	var message jabcode.Message
	var report read.RouteReport
	phaseprobe.Mark("decode.call.start")
	decodeStart := time.Now()
	if wantDiag {
		data, err = diag.DiagnoseCapabilities(img, os.Stderr, diagOut, fs.Arg(0), capabilities, diagTypes)
	} else {
		message, report, err = decodeOnce()
		data = message.ReaderTransmission
	}
	decodeTime := time.Since(decodeStart)
	phaseprobe.Markf("decode.call.end", "error=%t", err != nil)
	decodeErr := err
	if decodeErr == nil {
		phaseprobe.Mark("payload.write.start")
		err = writePayload(output, data)
		phaseprobe.Markf("payload.write.end", "error=%t", err != nil)
		if err != nil {
			return err
		}
	}

	// The reports follow the payload: the GPU stages first, since they are long
	// and would push the short ones out of sight, and the times last so their
	// total covers the payload write. A failed read is reported too - the route
	// line names the furthest rung then - before its error is returned.
	var described bytes.Buffer
	if wantRoute {
		fmt.Fprintf(&described, "route: %s\n", report)
	}
	if wantFormat {
		writeFormat(&described, report)
	}
	var timed bytes.Buffer
	if wantTime {
		times := decodeTimes{image: imageTime, decode: decodeTime, data: len(message.Data)}
		if wantWarm {
			// A second read of the same frame pays none of the one-time device
			// setup and first-use costs the first may have waited on, so it is
			// the per-frame cost a stream would see. It doubles the decode
			// work, so only its own flag asks for it.
			warmStart := time.Now()
			warm, _, warmErr := decodeOnce()
			times.warm = time.Since(warmStart)
			times.warmRead = decodeErr == nil && warmErr == nil && bytes.Equal(warm.ReaderTransmission, data)
		}
		times.total = time.Since(started)
		times.write(&timed)
	}
	var staged bytes.Buffer
	phaseprobe.WriteStages(&staged, phaseprobe.TakeBatches())
	var shown []byte
	if (output == "" || output == "-") && stdoutIsStderr() {
		shown = data
	}
	writeBlocks(os.Stderr, shown, staged.String(), described.String(), timed.String())
	if decodeErr != nil {
		return fmt.Errorf("decode: %w", decodeErr)
	}
	return nil
}

// cliMessage gives an internal read the public message's form, of which the
// command uses the two byte forms.
func cliMessage(message *read.Message) jabcode.Message {
	if message == nil {
		return jabcode.Message{}
	}
	return jabcode.Message{Data: message.Data, ReaderTransmission: message.ReaderTransmission}
}

// stdoutIsStderr reports whether both streams reach the same file, usually one
// terminal, where the stderr reports land right after a printed payload.
func stdoutIsStderr() bool {
	stdout, err1 := os.Stdout.Stat()
	stderr, err2 := os.Stderr.Stat()
	return err1 == nil && err2 == nil && os.SameFile(stdout, stderr)
}

// writeBlocks writes the non-empty report blocks with one empty line between
// them. payload is what already reached the same stream, if anything: the
// first block is set off from it too, and a payload line without a newline of
// its own is ended first, the payload's bytes staying exactly what was decoded.
func writeBlocks(w io.Writer, payload []byte, blocks ...string) {
	lead := ""
	if len(payload) > 0 {
		lead = "\n"
		if !bytes.HasSuffix(payload, []byte("\n")) {
			lead = "\n\n"
		}
	}
	for _, block := range blocks {
		if block == "" {
			continue
		}
		io.WriteString(w, lead+block)
		lead = "\n"
	}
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
		// The ordinal counts symbols in stream order and the position is the
		// standard's cascade number. They differ, so the host reference names
		// which of the two it is.
		position := "none"
		if s.Position >= 0 {
			position = strconv.Itoa(s.Position)
		}
		dock := "primary"
		if s.Host >= 0 {
			dock = fmt.Sprintf("%s host-ordinal=%d", dockSides[s.Side], s.Host)
		}
		// The wire carries LDPC weights, not the encoder's ECC level: an encoder
		// may trade a requested level for any stronger pair that fills the
		// symbol, so a level is not recoverable from a read.
		fmt.Fprintf(w, "symbol: ordinal=%d position=%s dock=%s modules=%dx%d version=%dx%d ecc=wc%d,wr%d coderate=%.2f\n",
			i, position, dock, s.Modules.X, s.Modules.Y, s.Meta.SideVersion.X, s.Meta.SideVersion.Y,
			s.Meta.ECL.X, s.Meta.ECL.Y, 1-float64(s.Meta.ECL.X)/float64(s.Meta.ECL.Y))
	}
}

// decodeTimes is what --time reports about one read. warm is zero unless
// --time-warm ran the second read.
type decodeTimes struct {
	image, decode, warm, total time.Duration
	// data is the application data's length, what one frame of a stream
	// carries. The reader transmission the command writes is longer by its
	// symbology identifier and escapes, which carry no application byte.
	data int
	// warmRead says the warm read returned the first read's payload, which is
	// what makes its time a rate.
	warmRead bool
}

// write lays the times out like bash's time builtin, so the block reads the
// same as the shell's own beside it. fps is the warm read's rate: the
// single-image decode repeated on pixels already loaded, in a process whose
// caches the first read filled. It is not a stream's rate, since a stream reads
// new frames through a decoder that carries state from one frame to the next.
// goodput is the application data bytes per second at that rate: a ceiling set
// by decode time alone, as if every read carried new data, with no camera,
// display or failed read in the way. Both are left out where there is no rate.
func (t decodeTimes) write(w io.Writer) {
	fmt.Fprintf(w, "image\t%s\ndecode\t%s\n", shellTime(t.image), shellTime(t.decode))
	if t.warm > 0 {
		fmt.Fprintf(w, "warm\t%s\n", shellTime(t.warm))
	}
	fmt.Fprintf(w, "total\t%s\n", shellTime(t.total))
	if t.warmRead {
		fps := float64(time.Second) / float64(t.warm)
		fmt.Fprintf(w, "fps\t%s\ngoodput\t%s\n", decimalComma(fps), byteRate(float64(t.data)*fps))
	}
}

// byteRate writes bytes per second in the largest binary unit that keeps the
// number at least one. The unit is glued on, as in bash's 0m0,040s, so the
// value stays one whitespace-separated field.
func byteRate(r float64) string {
	unit := "B/s"
	for _, next := range []string{"KiB/s", "MiB/s"} {
		if r < 1024 {
			break
		}
		r /= 1024
		unit = next
	}
	return decimalComma(r) + unit
}

func decimalComma(v float64) string {
	return strings.Replace(fmt.Sprintf("%.1f", v), ".", ",", 1)
}

// shellTime formats d as bash's time builtin does: minutes, then seconds to the
// millisecond behind a decimal comma.
func shellTime(d time.Duration) string {
	ms := d.Round(time.Millisecond).Milliseconds()
	return fmt.Sprintf("%dm%d,%03ds", ms/60000, ms/1000%60, ms%1000)
}

func decodeUsage(w io.Writer) {
	commaSeparated := "comma-separated"
	if example := decodeProfileExample(); example != "" {
		commaSeparated += ", e.g. " + example
	}
	fmt.Fprintf(w, `usage: jabcode decode [flags] IMAGE

writes payload to stdout or -o file

examples:
  jabcode decode code.png
  jabcode decode -o payload.bin code.png
  jabcode decode -d -D ./diag-images code.png

flags:
  -o, --output file       output payload file, or - for stdout
      --profile list      restrict decoding to these profiles: %s
                          %s
                          default: try every compiled decoder
                          ISO/IEC 23634 support in this port is experimental
  -r, --route             write the winning search route to stderr
  -f, --format            write the decoded code's format to stderr; a symbol
                          line gives its ordinal, the zero-based decode order
                          within this message, its cascade position as
                          --symbols takes it on encode, and the ordinal of
                          the host it docks to
  -t, --time              write decode times to stderr, last
      --time-warm         also time a second decode of the loaded image in
                          the same process, without image loading and with
                          warm caches, not a stream's frame cost; reports
                          its rate as fps and the goodput of the decoded
                          application data at that rate, without the
                          symbology identifier and escapes the payload
                          output adds, an upper bound that assumes every
                          read decodes new data; doubles the decode work,
                          implies --time
  -d, --diag              write diagnostics to stderr; excludes -r, -f and -t
  -D, --diag-out dir      write diagnostic images, implies --diag
      --timing            write coarse decode phase timings to stderr
      --gpu-stages        write the GPU time of every batch stage to stderr;
                          taking the times slows the read
      --diag-types list   comma-separated image types to write, default all:
                          %s
  -h, --help              show help

image formats: PNG, JPEG, HEIC, AVIF, TIFF, WebP VP8 and WebP VP8L
`, profileChoices(compiledDecodeProfiles()), commaSeparated, strings.Join(diag.DiagImageTypes, ","))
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
