package read

import (
	"image"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// DiagnosticTrace is the observation-only record of one authoritative Decode
// session. Attempts are ordered by the same deterministic route priority used
// to commit a decode result. ROI proposals are the actual search inputs used by
// those routes, not diagnostic recomputations.
type DiagnosticTrace struct {
	Input         image.Image
	Pyramid       []image.Point
	PyramidImages []image.Image
	ROIs          []DiagnosticROIs
	Attempts      []DiagnosticAttempt
}

// DiagnosticRoute identifies one concrete decode attempt.
type DiagnosticRoute struct {
	Kind  string
	Level int
	ROI   int
	// Deg is the scan direction this attempt's quad came from, -1 when it
	// located nothing. Kind names the rung and nothing about scan geometry, so
	// without this an attempt line cannot say whether the search turned. An
	// attempt reaches this trace only through finishAttempt, which always
	// stamps it, so there is no unset state to default.
	Deg float64
}

// DiagnosticROIs records the actual ROI analysis used by one search route.
type DiagnosticROIs struct {
	Level      int
	Image      image.Image
	TileMap    detect.ROITileMap
	Candidates []detect.ROICandidate
}

// DiagnosticAttempt owns the intermediate state of one actual decode route.
// It is populated only for DecodeWithTrace; the normal Decode path passes nil
// and allocates none of this diagnostic state.
type DiagnosticAttempt struct {
	Route DiagnosticRoute
	Stage string

	Balanced        *core.Bitmap
	InitialChannels [3]*core.Bitmap
	FinalChannels   [3]*core.Bitmap
	Detector        detect.DetectorStats
	DetectorTrace   detect.DetectorTrace
	Finders         []detect.FinderPattern
	// FindersFamily is the signature Finders came from. The two families have
	// different finder geometry, so a quad drawn or read against the wrong one
	// describes a symbol that was never there.
	FindersFamily detect.FinderFamily
	// FinderCorner identifies the retained quad's weakest-corner evidence.
	// FinderHypotheses counts the image-backed and constructed quads sampled for
	// this route. AmbiguousFinders reports that more than one decoded and their
	// interpreted messages disagreed, so no payload was returned.
	FinderCorner     detect.CornerSource
	FinderHypotheses int
	AmbiguousFinders bool
	PrintDetected    bool

	Side           image.Point
	Transform      core.Perspective
	HasTransform   bool
	ChannelOffsets [3]core.PointF
	Sampled        *core.Bitmap
	Primary        []decode.PrimaryTrace
	Alignments     []*detect.AlignmentTrace
	Secondaries    []DiagnosticSecondary
	Payload        []byte

	// Batched marks an attempt the batched device route ran. Its pass list
	// includes the passes the batch weighed, with their scan counters and images.
	Batched bool
	// PassInputs and PassThresholds are a batched attempt's per-pass input
	// pictures and threshold masks as the device prepared them for writing, in
	// pass order, nil where the stage is not written. The first input is the
	// attempt's balanced frame.
	PassInputs     []image.Image
	PassThresholds []image.Image
	// Overlays are finished images the device drew over its own frame, keyed by
	// the stage name they are written under.
	Overlays map[string]image.Image

	wantImage func(stage string) bool
	pictures  *detect.DiagPictures
}

// wants reports whether the diagnostic writes stage, so the device route
// brings back only pictures that are written.
func (a *DiagnosticAttempt) wants(stage string) bool {
	return a.wantImage == nil || a.wantImage(stage)
}

// FinderOverlayPass returns the pass a batched attempt draws family's finder
// overlay from, and names it after: the last pass the device prepared that
// searched family, or -1 if none did. A pass the retry schedule skipped
// searched the masks an earlier pass left, so it holds no evidence of its own.
func (a *DiagnosticAttempt) FinderOverlayPass(family detect.FinderFamily) int {
	for i := min(len(a.Detector.Passes), len(a.DetectorTrace.FinderPasses)) - 1; i >= 0; i-- {
		trace := a.DetectorTrace.FinderPasses[i]
		ran := trace.Families.Has(family)
		if family == detect.FinderFamilyBSI {
			_, ran = a.Detector.Passes[i].BSIFamilyStats()
		}
		if ran && !trace.Skipped {
			return i
		}
	}
	return -1
}

// DiagnosticSecondary records one docked-secondary sample and decode result.
type DiagnosticSecondary struct {
	HostIndex      int
	DockedPosition int
	Side           image.Point
	Transform      core.Perspective
	HasTransform   bool
	Patterns       []detect.FinderPattern
	Matrix         *core.Bitmap
	MetadataMatrix *core.Bitmap
	Symbol         core.DecodedSymbol
	Classification decode.ModuleClassificationTrace
	Result         int
}

// DecodeWithTrace runs the same decoder as Decode exactly once and returns its
// detailed observation trace. The trace cannot influence route selection or
// payload decisions.
func DecodeWithTrace(img image.Image) ([]byte, *DiagnosticTrace, error) {
	return DecodeWithTraceCapabilities(img, compiledCapabilities())
}

// DecodeWithTraceOnly is DecodeWithTrace under one selected internal variant.
func DecodeWithTraceOnly(img image.Image, variant wire.Variant) ([]byte, *DiagnosticTrace, error) {
	return DecodeWithTraceCapabilities(img, variant.Mask())
}

// DecodeWithTraceCapabilities is DecodeWithTrace with an additive decoder mask.
func DecodeWithTraceCapabilities(img image.Image, capabilities wire.Capabilities) ([]byte, *DiagnosticTrace, error) {
	return DecodeWithTraceImages(img, capabilities, nil)
}

// DecodeWithTraceImages is DecodeWithTraceCapabilities for a caller that
// writes only some image stages: wantImage reports whether a stage, an image
// name without its prefix or index, is written, and nil writes every stage. A
// picture that would have to come from the device for a stage nobody writes is
// left there; the text of the trace is the same either way.
func DecodeWithTraceImages(
	img image.Image,
	capabilities wire.Capabilities,
	wantImage func(stage string) bool,
) ([]byte, *DiagnosticTrace, error) {
	tr := &routeTrace{level: -1, detailed: true, wantImage: wantImage, pictures: new(detect.DiagPictures)}
	if err := validateCapabilities(capabilities); err != nil {
		return nil, &DiagnosticTrace{Input: img}, err
	}
	message, err := decodeRoutesCapabilities(img, tr, capabilities)
	return messageTransmission(message), &DiagnosticTrace{
		Input:         img,
		Pyramid:       append([]image.Point(nil), tr.pyramid...),
		PyramidImages: append([]image.Image(nil), tr.pyramidImages...),
		ROIs:          append([]DiagnosticROIs(nil), tr.rois...),
		Attempts:      append([]DiagnosticAttempt(nil), tr.details...),
	}, err
}

func cloneDecodedSymbol(s *core.DecodedSymbol) core.DecodedSymbol {
	if s == nil {
		return core.DecodedSymbol{}
	}
	out := *s
	out.Palette = append([]byte(nil), s.Palette...)
	out.Data = append([]byte(nil), s.Data...)
	return out
}
