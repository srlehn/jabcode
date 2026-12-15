package core

import "math"

// Admission thresholds for a symbol whose metadata did not establish its
// layout on parity alone: a default-mode symbol, or metadata whose checks
// failed. Palette coherence is the discriminator: the embedded palette copies
// of a true symbol degrade together and stay close relative to the palette's
// colour separation, while a false observation's copies disagree. The
// separation floor, the one threshold in raw RGB units, rejects an all-alike
// palette that a smooth surface could produce with agreeing copies.
// Fixed-pattern agreement is only a sanity floor, because blur mixes a true
// symbol's contrasting finder layers. The host rule, the device evidence check
// and the shaders all read these values.
const (
	AdmitMaxPaletteRatio      = 1.7 // palette disagreement per unit of separation
	AdmitMinPaletteSeparation = 8.0 // raw RGB units
	AdmitMinCheckedPatterns   = 20  // classifiable fixed modules
	// The fixed-pattern floor is the fraction numerator/denominator of the
	// checked modules, kept as integers so every copy computes it exactly.
	AdmitFixedAgreementNumerator   = 2
	AdmitFixedAgreementDenominator = 5
)

// PartIIRandomShare is how many times cheaper than a random message the closest
// Part II message has to be where the part's own code gave up. Above that the
// modules hold no Part II of the wire: they belong to another one or to no
// symbol. The limit also ends the search for them early. The host and the device
// both read it.
const PartIIRandomShare = 4

// FixedPatternsAdmitted reports whether enough format-fixed modules were
// classified, and enough of them agree, to clear the fixed-pattern floor.
func FixedPatternsAdmitted(agree, checked uint64) bool {
	return checked >= AdmitMinCheckedPatterns &&
		agree*AdmitFixedAgreementDenominator >= checked*AdmitFixedAgreementNumerator
}

// PaletteAdmitted reports whether the embedded palette copies are separable
// and agree closely enough relative to their separation.
func PaletteAdmitted(disagreement, separation float64) bool {
	return separation >= AdmitMinPaletteSeparation &&
		disagreement <= AdmitMaxPaletteRatio*separation
}

// PrimaryEvidence is the compact quantitative record behind one corrected
// primary interpretation. A successful parser is deliberately absent: syntax
// is an admission gate applied after this physical and correction evidence,
// never evidence that can break a tie between disagreeing payloads.
type PrimaryEvidence struct {
	Available        bool
	MetadataExplicit bool
	// MetadataDefaultAllowed records a wire format whose specified fallback
	// admits default metadata without the current format's fixed-pattern gate.
	MetadataDefaultAllowed bool
	FixedPatternUsed       bool
	SoftFallbackUsed       bool

	MetadataPartIInitial      uint32
	MetadataPartIResidual     uint32
	MetadataPartICorrections  uint32
	MetadataPartIIInitial     uint32
	MetadataPartIIResidual    uint32
	MetadataPartIICorrections uint32

	PaletteSeparation   float32
	PaletteDisagreement float32
	FixedAgreements     uint32
	FixedChecks         uint32

	PayloadInitial        uint32
	PayloadHardResidual   uint32
	PayloadCorrections    uint32
	PayloadSoftResidual   uint32
	PayloadSoftIterations uint32
}

// Admitted reports whether the evidence itself permits final message parsing.
// Explicit metadata with clean parity is admitted on that alone. Explicit
// metadata whose parity failed, and a default route, must instead carry the
// fixed-pattern evidence that admitted it, which is the host's rule in
// decode's AdmitPayloadCorrection. Payload correction always ends at zero
// residual, including a soft retry when one was used.
func (e PrimaryEvidence) Admitted() bool {
	if !e.Available || !finiteNonnegative(e.PaletteSeparation) ||
		!finiteNonnegative(e.PaletteDisagreement) {
		return false
	}
	if e.MetadataExplicit {
		if (e.MetadataPartIResidual != 0 || e.MetadataPartIIResidual != 0) && !e.FixedPatternUsed {
			return false
		}
	} else if !e.FixedPatternUsed && !e.MetadataDefaultAllowed {
		return false
	}
	if e.FixedPatternUsed {
		if e.FixedAgreements > e.FixedChecks ||
			!FixedPatternsAdmitted(uint64(e.FixedAgreements), uint64(e.FixedChecks)) {
			return false
		}
	}
	if e.SoftFallbackUsed {
		return e.PayloadSoftResidual == 0 && e.PayloadSoftIterations != 0
	}
	return e.PayloadHardResidual == 0
}

func finiteNonnegative(value float32) bool {
	return value >= 0 && !math.IsInf(float64(value), 0) && !math.IsNaN(float64(value))
}

// Dominates reports whether a is no worse on every comparable signal and
// strictly better on at least one. Incomparable admission mechanisms and any
// conflict return false, so neither compile order nor completion order can
// become an implicit winner rule.
func (a PrimaryEvidence) Dominates(b PrimaryEvidence) bool {
	if !a.Admitted() || !b.Admitted() ||
		a.MetadataExplicit != b.MetadataExplicit ||
		a.FixedPatternUsed != b.FixedPatternUsed {
		return false
	}
	better := false
	lower := func(left, right uint32) bool {
		if left > right {
			return false
		}
		better = better || left < right
		return true
	}
	higherFloat := func(left, right float32) bool {
		if left < right {
			return false
		}
		better = better || left > right
		return true
	}
	lowerFloat := func(left, right float32) bool {
		if left > right {
			return false
		}
		better = better || left < right
		return true
	}
	if !lower(a.MetadataPartIInitial, b.MetadataPartIInitial) ||
		!lower(a.MetadataPartIResidual, b.MetadataPartIResidual) ||
		!lower(a.MetadataPartICorrections, b.MetadataPartICorrections) ||
		!lower(a.MetadataPartIIInitial, b.MetadataPartIIInitial) ||
		!lower(a.MetadataPartIIResidual, b.MetadataPartIIResidual) ||
		!lower(a.MetadataPartIICorrections, b.MetadataPartIICorrections) ||
		!higherFloat(a.PaletteSeparation, b.PaletteSeparation) ||
		!lowerFloat(a.PaletteDisagreement, b.PaletteDisagreement) ||
		!lower(a.PayloadInitial, b.PayloadInitial) ||
		!lower(a.PayloadHardResidual, b.PayloadHardResidual) ||
		!lower(a.PayloadCorrections, b.PayloadCorrections) {
		return false
	}
	if a.FixedPatternUsed {
		left := uint64(a.FixedAgreements) * uint64(b.FixedChecks)
		right := uint64(b.FixedAgreements) * uint64(a.FixedChecks)
		if left < right || a.FixedChecks < b.FixedChecks {
			return false
		}
		better = better || left > right || a.FixedChecks > b.FixedChecks
	}
	if a.SoftFallbackUsed && !b.SoftFallbackUsed {
		return false
	}
	if !a.SoftFallbackUsed && b.SoftFallbackUsed {
		better = true
	} else if a.SoftFallbackUsed {
		if !lower(a.PayloadSoftResidual, b.PayloadSoftResidual) ||
			!lower(a.PayloadSoftIterations, b.PayloadSoftIterations) {
			return false
		}
	}
	return better
}
