package read

import (
	"image"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// traceHistoricalSecondaries reports the docked secondaries the device's
// historical queue started in a diagnosed batch. A read the family decoded
// reports the published attempt's tree in place of any earlier family's
// traversals; otherwise every tree the queue started is added, as a failed
// host walk reports every traversal it tried.
func traceHistoricalSecondaries(
	detail *DiagnosticAttempt,
	attempts []detect.PrimaryBatchAttempt,
	diagnostics detect.BatchDiagnostics,
	published *detect.BatchGridKey,
	capabilities wire.Capabilities,
) {
	if detail == nil {
		return
	}
	if published != nil {
		detail.Secondaries = nil
	}
	for _, attempt := range attempts {
		key := attempt.GridKey()
		if published != nil && key != *published {
			continue
		}
		detail.Secondaries = append(detail.Secondaries,
			batchSecondaryTraces(attempt, diagnostics.Secondaries[key], capabilities)...)
	}
}

// batchSecondaryTraces turns the secondaries the queue started for attempt's
// tree into the report's secondaries. The result is the queue's: a secondary
// it committed succeeded. The symbol and its classification come from reading
// the grids the queue sampled on the host, as the host's own walk reads the
// grids it samples, from the host symbol the queue docked each one to.
func batchSecondaryTraces(
	attempt detect.PrimaryBatchAttempt,
	started []detect.BatchSecondary,
	capabilities wire.Capabilities,
) []DiagnosticSecondary {
	if len(started) == 0 {
		return nil
	}
	primary, ok := batchAttemptSymbol(attempt, capabilities)
	if !ok {
		return nil
	}
	committed := attempt.Result.Secondaries
	hosts := map[int]*core.DecodedSymbol{0: &primary}
	traces := make([]DiagnosticSecondary, 0, len(started))
	for _, s := range started {
		secondary := core.DecodedSymbol{
			WireVariant:  attempt.Variant,
			Index:        s.Index,
			HostIndex:    s.Host,
			HostPosition: s.HostPosition,
		}
		// The queue's own reading of a committed secondary seeds the metadata a
		// pre-v2.0 C secondary takes from its host's stream, which the device
		// parsed and the host never saw.
		if s.Committed && s.Index >= 1 && s.Index <= len(committed) {
			secondary.Meta = committed[s.Index-1].Meta
		}
		trace := DiagnosticSecondary{
			HostIndex:      s.Host,
			DockedPosition: s.DockedPosition,
			Matrix:         s.Grid,
			MetadataMatrix: s.Metadata,
			Result:         core.Failure,
		}
		if s.Committed {
			trace.Result = core.Success
		}
		if s.Grid != nil {
			patterns := make([]detect.FinderPattern, 4)
			moduleSize := 0.0
			for i, pattern := range s.Patterns {
				moduleSize += pattern.ModuleSize / 4
				secondary.PatternPositions[i] = pattern.Center
			}
			for i := range patterns {
				patterns[i] = detect.FinderPattern{
					Typ: i, Center: s.Patterns[i].Center, ModuleSize: moduleSize, FoundCount: 1,
				}
			}
			secondary.ModuleSize = moduleSize
			trace.Side = image.Pt(s.Grid.Width, s.Grid.Height)
			trace.Transform = core.PerspectiveTransform(
				patterns[0].Center, patterns[1].Center,
				patterns[2].Center, patterns[3].Center, trace.Side,
			)
			trace.HasTransform = true
			trace.Patterns = patterns
		}
		if host := hosts[s.Host]; host != nil {
			var classification decode.ModuleClassificationTrace
			replayVariantDockedSecondary(host, &secondary, s.Metadata, s.Grid, &classification)
			trace.Classification = classification
		}
		trace.Symbol = cloneDecodedSymbol(&secondary)
		traces = append(traces, trace)
		if s.Committed && s.Index >= 1 && s.Index <= len(committed) {
			hosts[s.Index] = &committed[s.Index-1]
		}
	}
	return traces
}
