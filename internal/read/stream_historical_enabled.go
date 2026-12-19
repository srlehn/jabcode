//go:build jabcode_bsi || jabcode_legacy

package read

import "github.com/srlehn/jabcode/internal/core"

type optionalStreamObservation struct {
	correction   primaryCorrection
	seedAdmitted bool
}

func setHistoricalStreamObservation(observed *streamObservation, symbols []core.DecodedSymbol,
	correction primaryCorrection, route streamRoute, seedAdmitted bool) bool {
	*observed = streamObservation{
		optionalStreamObservation: optionalStreamObservation{
			correction: correction, seedAdmitted: seedAdmitted,
		},
		symbols: symbols, route: route,
	}
	return true
}

func historicalSeedAdmitted(observed *streamObservation) bool {
	return observed.seedAdmitted
}

func (f *streamFrame) finishHistoricalObservation(bm *core.Bitmap, chFn func() [3]*core.Bitmap,
	observed *streamObservation) (*Message, bool) {
	if f.work.correctionChains >= 1 || observed.correction == nil {
		return nil, false
	}
	f.work.correctionChains++
	if observed.correction.CorrectPayload() != core.Success {
		return nil, false
	}
	if observed.symbols[0].Meta.DockedPosition != 0 {
		return f.finishDockedOn(bm, chFn, observed.symbols[0])
	}
	data, ok := decodeSymbols(nil, [3]*core.Bitmap{}, observed.symbols, 1)
	if !ok {
		return nil, false
	}
	f.write(func(s *Stream) { s.group = evidenceGroup{} })
	return data, true
}
