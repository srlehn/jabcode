package diag

import (
	"fmt"
	"io"
	"strings"

	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/overlay"
	"github.com/srlehn/jabcode/internal/read"
	"github.com/srlehn/jabcode/internal/wire"
)

const (
	diagImageSuffixAlignment         = "alignment"
	diagImageSuffixSampledAP         = "sampled_ap"
	diagImageSuffixSecondaryMetadata = "metadata_sampled"
)

func renderTrace(w io.Writer, sink *diagImageSink, trace *read.DiagnosticTrace) {
	if trace == nil {
		diagLogf(w, "diagnostic trace unavailable")
		return
	}
	sink.save("input", trace.Input)
	if len(trace.Pyramid) > 0 {
		diagLogf(w, "pyramid levels: %v", trace.Pyramid)
	}
	for i, level := range trace.PyramidImages {
		sink.withPrefix(fmt.Sprintf("pyramid_level%02d_", i)).save("input", level)
	}
	for i := range trace.ROIs {
		renderROITrace(w, sink.withPrefix(fmt.Sprintf("roi_set%02d_", i+1)), trace.ROIs[i])
	}
	for i := range trace.Attempts {
		a := &trace.Attempts[i]
		prefix := fmt.Sprintf("attempt%02d_%s_", i+1, routeToken(a.Route))
		renderAttemptTrace(w, sink.withPrefix(prefix), i+1, a)
	}
}

func routeToken(route read.DiagnosticRoute) string {
	level := "full"
	if route.Level >= 0 {
		level = fmt.Sprintf("level%02d", route.Level)
	}
	if route.ROI >= 0 {
		return fmt.Sprintf("%s_roi%02d", level, route.ROI)
	}
	return fmt.Sprintf("%s_%s", level, route.Kind)
}

func diagnosticPassToken(label string) string {
	switch {
	case label == "raw":
		return "raw"
	case label == "avg-RGB retry":
		return "avg_rgb"
	case strings.HasPrefix(label, "descreen "):
		return "descreen_" + strings.TrimPrefix(label, "descreen ")
	case label == "print sharp":
		return "print_sharp"
	case strings.HasPrefix(label, "print blurred r="):
		return "print_blurred_r" + strings.TrimPrefix(label, "print blurred r=")
	}
	token := strings.ToLower(diagFilePrefix(label))
	if token == "image" {
		return "unnamed"
	}
	return token
}

// familyScans selects one wire family's per-direction quads. A pass records
// both families into one list, and their scan indices are per family.
func familyScans(scans []detect.FinderScanTrace, family detect.FinderFamily) []detect.FinderScanTrace {
	var out []detect.FinderScanTrace
	for _, s := range scans {
		if s.Family == family {
			out = append(out, s)
		}
	}
	return out
}

func renderROITrace(w io.Writer, sink *diagImageSink, rois read.DiagnosticROIs) {
	diagLogf(w, "ROI proposals level=%d: %d", rois.Level, len(rois.Candidates))
	for i, r := range rois.Candidates {
		diagLogf(w, "  ROI %d score=%.3f chromaVar=%.3f grad=%.3f tiles=%d box=(%d,%d)-(%d,%d)",
			i, r.Score, r.ChromaVar, r.GradEnergy, r.Tiles,
			r.Bounds.Min.X, r.Bounds.Min.Y, r.Bounds.Max.X, r.Bounds.Max.Y)
	}
	sink.saveROITileMaps(rois.TileMap)
	sink.saveROIs(rois.Image, rois.Candidates)
}

func renderAttemptTrace(w io.Writer, sink *diagImageSink, index int, attempt *read.DiagnosticAttempt) {
	diagLogf(w, "attempt %d: kind=%s deg=%g level=%d roi=%d stage=%s side=(%d,%d)",
		index, attempt.Route.Kind, attempt.Route.Deg, attempt.Route.Level,
		attempt.Route.ROI, attempt.Stage, attempt.Side.X, attempt.Side.Y)
	if attempt.FinderHypotheses > 1 {
		diagLogf(w, "  finder hypotheses=%d retained=%s ambiguous=%t",
			attempt.FinderHypotheses, attempt.FinderCorner, attempt.AmbiguousFinders)
	}
	// A batched attempt that weighed a pass has a balanced frame on the device,
	// its first pass input, even where this run did not bring it back.
	switch {
	case attempt.Batched && len(attempt.Detector.Passes) > 0:
		if !sink.skipStage("balanced") && len(attempt.PassInputs) > 0 {
			sink.save("balanced", attempt.PassInputs[0])
		}
	case attempt.Balanced != nil:
		if !sink.skipStage("balanced") {
			sink.save("balanced", diagBitmapImage(attempt.Balanced))
		}
	}
	passTokens := make(map[string]int)
	for i, pass := range attempt.Detector.Passes {
		passTrace := detect.FinderPassTrace{Families: detect.FinderFamilyCurrent.Mask()}
		if i < len(attempt.DetectorTrace.FinderPasses) {
			passTrace = attempt.DetectorTrace.FinderPasses[i]
		}
		token := diagnosticPassToken(pass.Label)
		passTokens[token]++
		if passTokens[token] > 1 {
			token += fmt.Sprintf("%02d", passTokens[token])
		}
		s := sink.withPrefix(token + "_")
		if passTrace.Skipped {
			diagLogf(w, "pass attempt %d %s: not prepared; the device's retry schedule skipped it", index, pass.Label)
		} else {
			logFinderPass(w, fmt.Sprintf("attempt %d %s", index, pass.Label), pass, passTrace.Families)
			if i < len(attempt.DetectorTrace.PassInputs) {
				if !s.skipStage("input") {
					s.save("input", diagBitmapImage(attempt.DetectorTrace.PassInputs[i]))
				}
			}
			// The device prepared a batched pass's input as it is written.
			if i < len(attempt.PassInputs) && !s.skipStage("input") {
				s.save("input", attempt.PassInputs[i])
			}
			if i < len(attempt.DetectorTrace.PassChannels) {
				s.saveThresholdMasks("threshold_masks", attempt.DetectorTrace.PassChannels[i])
			}
			// The device composed a batched pass's masks as saveThresholdMasks does.
			if i < len(attempt.PassThresholds) && !s.skipStage("threshold_masks") {
				s.save("threshold_masks", attempt.PassThresholds[i])
			}
		}
		// One finder overlay per route and family, from the pass the attempt
		// ended on. The retry passes differ only in preprocessing, and emitting
		// the overlay for each turns a single read into hundreds of full-frame
		// images. Suppressed passes are named in the report rather than dropped
		// silently, because their candidate sets do differ and an investigation
		// may want them.
		if attempt.Batched {
			// The device drew a batched attempt's overlays over its own frame,
			// each from the last pass it prepared for that family.
			current := i == attempt.FinderOverlayPass(detect.FinderFamilyCurrent)
			bsi := i == attempt.FinderOverlayPass(detect.FinderFamilyBSI)
			if current {
				s.saveOverlay("finders", attempt.Overlays, "finders")
			}
			if bsi {
				s.withPrefix("bsi_").saveOverlay("finders", attempt.Overlays, "bsi_finders")
			}
			if !current && !bsi {
				diagLogf(w, "  %s finder overlay not written; only each family's last prepared pass is drawn", pass.Label)
			}
			continue
		}
		if i != len(attempt.Detector.Passes)-1 {
			diagLogf(w, "  %s finder overlay not written; only the stage an attempt ends on is drawn", pass.Label)
			continue
		}
		// The sampled quad belongs to exactly one signature, so it is drawn on
		// that signature's overlay only. Attaching it to the current-family
		// image unconditionally would leave a BSI-only read with no sampled quad
		// at all, and would draw a BSI quad over current-family candidates when
		// the read fell back.
		finalOf := func(family detect.FinderFamily) []detect.FinderPattern {
			if attempt.FindersFamily != family {
				return nil
			}
			return attempt.Finders
		}
		if passTrace.Families.Has(detect.FinderFamilyCurrent) {
			s.saveFinders(attempt.Balanced, overlay.Finders{
				Cands: pass.Candidates,
				Quad:  passTrace.Finders[detect.FinderFamilyCurrent],
				Scans: familyScans(passTrace.Scans, detect.FinderFamilyCurrent),
				Stats: pass.Scans,
				Final: finalOf(detect.FinderFamilyCurrent),
			})
		}
		if passTrace.Families.Has(detect.FinderFamilyBSI) {
			bsi, _ := pass.BSIFamilyStats()
			s.withPrefix("bsi_").saveFinders(attempt.Balanced, overlay.Finders{
				Cands: bsi.Candidates,
				Quad:  passTrace.Finders[detect.FinderFamilyBSI],
				Scans: familyScans(passTrace.Scans, detect.FinderFamilyBSI),
				Stats: bsi.Scans,
				Final: finalOf(detect.FinderFamilyBSI),
			})
		}
	}
	logFinderRejections(w, index, &attempt.DetectorTrace)
	c := attempt.Detector.Consensus
	if c.GeometryTuples != 0 || c.InterpolatedTriples != 0 {
		diagLogf(w, "  consensus work: geometry tuples=%d scores=%d interpolated triples=%d seeks=%d",
			c.GeometryTuples, c.GeometryScores, c.InterpolatedTriples, c.InterpolatedSeeks)
	}
	// Whether the fourth corner was measured or constructed decides how much the
	// quad can be trusted, and the two are indistinguishable in the geometry
	// alone, so the published scan says which it was.
	for _, p := range attempt.Detector.Passes {
		for _, sc := range p.Scans {
			if sc.Published && sc.Corner != detect.CornerFound {
				diagLogf(w, "  missing corner at direction %.0f: %s", sc.Degrees, sc.Corner)
			}
		}
	}
	if len(attempt.Detector.Passes) == 0 {
		sink.saveThresholdMasks("threshold_masks", attempt.InitialChannels)
	}
	switch {
	case attempt.Batched:
		sink.saveOverlay("grid", attempt.Overlays, "grid")
	case attempt.HasTransform:
		sink.saveGrid(attempt.Balanced, attempt.Transform, attempt.Side)
	}
	// A batched attempt has channel offsets where the device measured them, and
	// then the device drew them.
	_, measured := attempt.Overlays["channel_offsets"]
	if attempt.PrintDetected && attempt.HasTransform && (measured || !attempt.Batched) {
		d := attempt.ChannelOffsets
		diagLogf(w, "  channel offsets: R=(%.2f,%.2f) G=(%.2f,%.2f) B=(%.2f,%.2f)",
			d[0].X, d[0].Y, d[1].X, d[1].Y, d[2].X, d[2].Y)
		if attempt.Batched {
			sink.saveOverlay("channel_offsets", attempt.Overlays, "channel_offsets")
		} else {
			sink.saveChannelOffsets(attempt.Balanced, attempt.Transform, attempt.Side, d)
		}
	}
	if attempt.Sampled != nil {
		sink.saveMatrix("sampled", attempt.Sampled)
	}
	for i, alignment := range attempt.Alignments {
		label := diagImageSuffixAlignment
		imageName := read.AlignmentImageName(i)
		alignmentSink := sink
		if i > 0 {
			label = fmt.Sprintf("%s %d", diagImageSuffixAlignment, i+1)
			alignmentSink = sink.withPrefix(imageName + "_")
		}
		diagLogf(w, "  %s: attempted=%v grid=(%d,%d) patterns=%d rectangles=%d reason=%q",
			label, alignment.Attempted, alignment.Grid.X, alignment.Grid.Y,
			len(alignment.Patterns), len(alignment.Rectangles), alignment.Reason)
		if alignment.ReuseCount > 0 {
			diagLogf(w, "  %s sample reused by %d equivalent wire interpretations", label, alignment.ReuseCount)
		}
		if attempt.Batched {
			sink.saveOverlay(imageName, attempt.Overlays, imageName)
		} else {
			sink.saveAlignment(imageName, attempt.Balanced, alignment)
		}
		if alignment.Matrix != nil {
			alignmentSink.saveMatrix(diagImageSuffixSampledAP, alignment.Matrix)
		}
	}
	for i := range attempt.Primary {
		renderPrimaryTrace(w, sink.withPrefix(fmt.Sprintf("primary%02d_", i+1)), i+1, &attempt.Primary[i])
	}
	for i := range attempt.Secondaries {
		secondary := &attempt.Secondaries[i]
		diagLogf(w, "  secondary %d: variant=%s host=%d dock=%d result=%s", i+1,
			diagWireVariantName(secondary.Symbol.WireVariant), secondary.HostIndex,
			secondary.DockedPosition, statusName(secondary.Result))
		s := sink.withPrefix(fmt.Sprintf("secondary%02d_", i+1))
		if secondary.MetadataMatrix != nil {
			s.saveMatrix(diagImageSuffixSecondaryMetadata, secondary.MetadataMatrix)
		}
		if secondary.HasTransform {
			if attempt.Batched {
				s.saveOverlay("finders", attempt.Overlays, read.SecondaryOverlayName(i, "finders"))
				s.saveOverlay("grid", attempt.Overlays, read.SecondaryOverlayName(i, "grid"))
			} else {
				s.saveFinders(attempt.Balanced, overlay.Finders{
					Cands: secondary.Patterns, Quad: secondary.Patterns,
				})
				s.saveGrid(attempt.Balanced, secondary.Transform, secondary.Side)
			}
		}
		s.saveMatrix("sampled", secondary.Matrix)
		s.savePalette("palette", &secondary.Symbol)
		s.saveMatrixClassified("classified", secondary.Matrix, &secondary.Symbol, &secondary.Classification)
		s.saveMatrixComparison("sampled_vs_classified", secondary.Matrix, &secondary.Symbol, &secondary.Classification)
	}
	if len(attempt.Payload) > 0 {
		diagLogf(w, "  payload: %d bytes %q", len(attempt.Payload), string(attempt.Payload))
	}
}

func diagWireVariantName(variant wire.Variant) string {
	switch variant {
	case wire.ISO23634:
		return "iso"
	case wire.ISOHighColor:
		return "iso-high-color"
	case wire.CurrentC:
		return "current-c"
	case wire.BSI:
		return "bsi"
	case wire.PreV2C:
		return "pre-v2.0-c"
	default:
		return "unknown"
	}
}

func renderPrimaryTrace(w io.Writer, sink *diagImageSink, index int, trace *decode.PrimaryTrace) {
	diagLogf(w, "  primary observation %d:", index)
	if trace.PartIAttempted {
		diagLogf(w, "    metadata part I: %s syndrome=%v default=%v",
			metaRetName(trace.PartIResult), trace.PartISyndromeOK, trace.UsedDefault)
	}
	sink.saveModuleWalk("metadata_part_i_modules", trace.Matrix, nil, trace.PartIDataMap)
	if trace.PaletteAttempted {
		colorNumber := 0
		if trace.Symbol.Meta.NC >= 0 && trace.Symbol.Meta.NC <= 7 {
			colorNumber = 1 << (trace.Symbol.Meta.NC + 1)
		}
		diagLogf(w, "    palette: result=%d colours=%d bytes=%d", trace.PaletteResult,
			colorNumber, len(trace.Symbol.Palette))
	}
	paletteBase := trace.PartIDataMap
	if trace.UsedDefault {
		paletteBase = nil
	}
	sink.saveModuleWalk("palette_modules", trace.Matrix, paletteBase, trace.PaletteDataMap)
	if trace.PartIIAttempted {
		diagLogf(w, "    metadata part II: %s syndrome=%v",
			statusName(trace.PartIIResult), trace.PartIISyndromeOK)
	}
	sink.saveModuleWalk("metadata_part_ii_modules", trace.Matrix, trace.PaletteDataMap, trace.PartIIDataMap)
	if trace.CorrectionAttempted {
		diagLogf(w, "    payload correction: admissionChecked=%v admitted=%v result=%s",
			trace.AdmissionChecked, trace.Admitted, statusName(trace.CorrectionResult))
	} else {
		diagLogf(w, "    payload correction: admissionChecked=%v admitted=%v not attempted",
			trace.AdmissionChecked, trace.Admitted)
	}
	if trace.Classification.ReusedEvidence {
		diagLogf(w, "    payload classification: reused neutral module evidence")
	}
	sink.savePalette("palette", &trace.Symbol)
	sink.saveModuleLayout("payload_layout", trace.Matrix, trace.Classification.DataMap)
	sink.saveMatrixClassified("classified", trace.Matrix, &trace.Symbol, &trace.Classification)
	sink.saveMatrixComparison("sampled_vs_classified", trace.Matrix, &trace.Symbol, &trace.Classification)
	if colorNumber, _, ok := diagSymbolPaletteLayout(&trace.Symbol); ok {
		diagPalette(w, trace.Symbol.Palette, colorNumber, trace.Symbol.WireVariant)
	}
}
