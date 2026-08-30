//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"github.com/srlehn/jabcode/internal/core"
)

// AdoptSecondFamilyBatch installs the quad the resident batch selected for the
// BSI-era family as this detector's located result, so the wire read that
// follows runs on device geometry without the host ever sweeping the family.
//
// The device interprets no BSI wire, so only the selection crosses; everything
// downstream of it - side size, sampling, metadata, payload - is the same host
// route a swept locate would have reached. It reports whether the batch weighed
// the family to a usable quad; a decline is a fixed answer, not a request to
// sweep, because sweeping is exactly the per-direction readback this replaces.
func (d *PrimaryDetector) AdoptSecondFamilyBatch(second PrimaryBatchSecondFamily) bool {
	if !second.Have || second.Declined != 0 || second.Missing > 1 {
		return false
	}
	// The masks are deliberately left where they lie. The locate that would
	// have read them happened on the device, and everything downstream of it
	// reads the balanced pixels, so materializing here would download a pass's
	// masks for nobody - and the prepared retries have moved the device masks
	// on by then anyway, which is a refusal rather than a wrong answer.
	fps := make([]FinderPattern, maxFinderPatterns)
	copy(fps, second.Patterns[:])
	// The batch route records no pass of its own, so the family's counters have
	// nowhere to land until one is opened here.
	if len(d.Stats.Passes) == 0 {
		d.Stats.Passes = append(d.Stats.Passes, FinderPassStats{})
		d.passFamilies = FinderFamilyBSI.Mask()
	}
	d.pass().startBSIFamily()
	stats := d.pass().bsiFamily()
	scan := FinderFamilyScanStats{
		Missing:    second.Missing,
		Corner:     second.Corner,
		Status:     core.Success,
		Consistent: second.Consistent,
	}
	for typ := range second.Patterns {
		scan.Selected[typ] = second.Patterns[typ].FoundCount
	}
	stats.Scans = append(stats.Scans, scan)
	candidates := append([]FinderPattern(nil), second.Patterns[:]...)
	stats.Candidates = candidates
	d.accumulateFamilyCandidates(FinderFamilyBSI, candidates)
	d.familyResults[FinderFamilyBSI] = finderFamilyResult{
		fps:           fps,
		candidates:    candidates,
		channels:      d.Ch,
		status:        core.Success,
		corner:        second.Corner,
		printDetected: d.printPass,
		scan:          len(stats.Scans) - 1,
	}
	d.recordScanQuad(FinderFamilyBSI, len(stats.Scans)-1, fps, second.Patterns)
	return d.SelectFinderFamily(FinderFamilyBSI)
}
