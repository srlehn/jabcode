//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	"fmt"
	"image"
	"math"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// gpuPrimaryResultBSIWords reserves the BSI-era family's traversal decision at
// the end of the fixed result batch. That batch is the locate's only
// host-facing transfer, so publishing the second family's selection into it is
// what lets a BSI read reach its geometry without a readback of its own.
const (
	// The historical primary route has no duplicate alignment-resample producer,
	// so this family reserves only the 18 direct candidates it can populate.
	gpuPrimaryResultSecondSlots = gpuPrimaryResultDirectSlots
	gpuPrimaryResultBSIWords    = gpuFinderDecisionWords
	gpuSecondaryResultSlots     = 60
	gpuSecondaryControlWords    = 112
)

// gpuFinderBSIResidentFamily is the BSI-era signature's resident traversal: it
// seeks in red, and its chain stamps no source-RGB verdict, so the assembly
// must judge its FP1 and FP2 survivors rather than defer them.
var gpuFinderBSIResidentFamily = gpuFinderResidentFamily{
	channel:              bsiFamilySeekChannel,
	noSourceColorVerdict: true,
}

// gpuPrimaryBatchSecondFamily reads the second family's section of the fixed
// result batch, including its own coverage verdict. That verdict is the
// family's alone: the current family's graph says nothing about whether this
// one was weighed, and a decline here is incomplete evidence rather than an
// answer, so a caller that skips the host sweep on the strength of it would
// lose a compiled decoder family outright.
func gpuPrimaryBatchSecondFamily(
	out []byte,
	variants []wire.Variant,
) (PrimaryBatchSecondFamily, error) {
	var family PrimaryBatchSecondFamily
	section := out[gpuPrimaryResultBSIStatus*4:]
	word := func(index int) uint32 {
		value, _ := gpuPrimaryResultWord(section, index)
		return value
	}
	have := word(gpuFinderDecisionHave)
	consistent := word(gpuFinderDecisionConsistent)
	missing := word(gpuFinderDecisionMissing)
	corner := word(gpuFinderDecisionCornerSource)
	diagnostic := word(gpuFinderDecisionDiagnostic)
	declined := word(gpuFinderDecisionDeclined)
	if have > 1 || consistent > have || missing > 4 ||
		declined&^uint32(gpuFinderDeclineMask) != 0 ||
		diagnostic&^uint32(gpuFinderDiagnosticMask) != 0 {
		return family, fmt.Errorf("jabcode: GPU second family selection is invalid")
	}
	admitted := (diagnostic & gpuFinderDiagnosticAdmittedMask) >>
		gpuFinderDiagnosticAdmittedShift
	family.Admitted = admitted
	family.Have = have != 0
	family.Consistent = consistent != 0
	family.Declined = declined
	family.Missing = int(missing)
	family.Corner = CornerSource(corner)
	family.Weighed = declined == 0 &&
		(family.Consistent || admitted == uint32(gpuFinderDiagnosticPassSet))
	if len(variants) != 0 {
		attempts, _, err := gpuPrimaryFamilyResults(
			out,
			variants,
			gpuPrimaryResultFamilySlots,
			gpuPrimaryResultSecondSlots,
			gpuPrimaryResultBSIStatus,
			gpuFinderDecisionDiagnostic,
		)
		if err != nil {
			return PrimaryBatchSecondFamily{}, err
		}
		unfinished := false
		for index := range attempts {
			attempts[index].Family = FinderFamilyBSI
			rootSlot := gpuPrimaryResultFamilySlots + attempts[index].Slot
			root, ok := gpuPrimaryResultSlotBytes(out, rootSlot)
			if !ok {
				return PrimaryBatchSecondFamily{}, fmt.Errorf(
					"jabcode: GPU historical primary result slot %d is truncated", rootSlot)
			}
			state, _ := gpuPrimaryResultWord(root, gpuPrimaryResultSecondaryState)
			switch state {
			case gpuSecondaryStateUnavailable:
				// The shared queue ran out before closing this root. One that
				// docks nothing needs no queue and is complete as it stands; one
				// that docks secondaries is a candidate nobody judged.
				if attempts[index].Result.PayloadOK {
					if attempts[index].Result.Metadata.DockedPosition == 0 {
						attempts[index].Result.SecondariesComplete = true
					} else {
						unfinished = true
					}
				}
			case gpuSecondaryStateExhausted:
				unfinished = unfinished || attempts[index].Result.PayloadOK
			case gpuSecondaryStateComplete:
				secondaries, err := gpuSecondaryResults(out, rootSlot, attempts[index].Variant)
				if err != nil {
					return PrimaryBatchSecondFamily{}, err
				}
				attempts[index].Result.Secondaries = secondaries
				attempts[index].Result.SecondariesComplete = true
			case gpuSecondaryStateFailed:
			default:
				return PrimaryBatchSecondFamily{}, fmt.Errorf(
					"jabcode: GPU historical secondary state %d is invalid", state)
			}
		}
		family.Attempts = attempts
		// A winner chosen while another candidate's tree is unfinished could be
		// one a conflicting complete message would have overruled, so the batch
		// has not judged this family.
		if unfinished {
			family.Weighed = false
		}
	}
	if !family.Have {
		if len(family.Attempts) != 0 {
			return PrimaryBatchSecondFamily{}, fmt.Errorf(
				"jabcode: GPU second family has payloads without a finder")
		}
		return family, nil
	}
	for pattern := range family.Patterns {
		base := gpuFinderDecisionPatterns + pattern*gpuFinderFoldPatternWords
		typ := word(base)
		x := math.Float32frombits(word(base + 2))
		y := math.Float32frombits(word(base + 3))
		module := math.Float32frombits(word(base + 4))
		found := word(base + 5)
		if typ != uint32(pattern) || found == 0 || module <= 0 ||
			math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) ||
			math.IsNaN(float64(y)) || math.IsInf(float64(y), 0) ||
			math.IsNaN(float64(module)) || math.IsInf(float64(module), 0) {
			return PrimaryBatchSecondFamily{}, fmt.Errorf(
				"jabcode: GPU second family finder %d is invalid", pattern)
		}
		family.Patterns[pattern] = FinderPattern{
			Typ:        pattern,
			direction:  int(int32(word(base + 1))),
			Center:     core.PointF{X: float64(x), Y: float64(y)},
			ModuleSize: float64(module),
			FoundCount: int(found),
		}
	}
	return family, nil
}

func gpuSecondaryResultBytes(out []byte, slot int) ([]byte, bool) {
	start := (gpuPrimaryResultSecondaryBase + slot*gpuPrimaryResultWords) * 4
	end := start + gpuPrimaryResultWords*4
	if slot < 0 || slot >= gpuSecondaryResultSlots || start < 0 || end > len(out) {
		return nil, false
	}
	return out[start:end], true
}

// gpuSecondaryResults reconstructs the breadth-first symbol records packed by
// one historical root. Every field is already interpreted or corrected on the
// device; this boundary validates ordering and expands compact palette bytes.
func gpuSecondaryResults(
	out []byte,
	rootSlot int,
	variant wire.Variant,
) ([]core.DecodedSymbol, error) {
	if variant != wire.BSI && variant != wire.PreV2C {
		return nil, fmt.Errorf("jabcode: GPU historical secondary profile is not implemented")
	}
	results := make([]core.DecodedSymbol, gpuSecondaryResultSlots)
	seen := make([]bool, gpuSecondaryResultSlots)
	count := 0
	for poolSlot := 0; poolSlot < gpuSecondaryResultSlots; poolSlot++ {
		one, ok := gpuSecondaryResultBytes(out, poolSlot)
		if !ok {
			return nil, fmt.Errorf("jabcode: GPU secondary result pool is truncated")
		}
		sideX, _ := gpuPrimaryResultWord(one, gpuPrimaryResultSideX)
		sideY, _ := gpuPrimaryResultWord(one, gpuPrimaryResultSideY)
		if sideX == 0 && sideY == 0 {
			continue
		}
		word := func(index int) uint32 {
			value, _ := gpuPrimaryResultWord(one, index)
			return value
		}
		if int(word(gpuPrimaryResultSlot)) != rootSlot {
			continue
		}
		index := int(word(gpuPrimaryResultGeometry))
		host := int(word(gpuPrimaryResultCorner))
		hostPosition := int(word(gpuPrimaryResultDegrees))
		if !gpuPrimaryResultHeaderOK(one) || index < 1 || index > gpuSecondaryResultSlots ||
			seen[index-1] || host < 0 || host >= index || hostPosition < 0 || hostPosition > 3 ||
			word(gpuPrimaryResultProfile) != gpuMetadataProfile(variant) ||
			!spec.ValidSideSize(int(sideX)) || !spec.ValidSideSize(int(sideY)) {
			return nil, fmt.Errorf("jabcode: GPU secondary result slot %d is invalid", poolSlot)
		}
		walk, err := gpuPrimaryMetadataResult(one)
		if err != nil || walk.Unsupported || walk.Rejected {
			if err == nil {
				err = fmt.Errorf("jabcode: GPU secondary metadata was not admitted")
			}
			return nil, fmt.Errorf("jabcode: parse GPU secondary result slot %d: %w", poolSlot, err)
		}
		bits := word(gpuPrimaryResultNetBits)
		if bits == 0 || bits > gpuPayloadMaxBits {
			return nil, fmt.Errorf("jabcode: GPU secondary result slot %d payload is invalid", poolSlot)
		}
		payload, payloadOK, err := gpuPrimaryPayloadResult(one, int(bits))
		if err != nil || !payloadOK {
			if err == nil {
				err = fmt.Errorf("jabcode: GPU secondary payload correction failed")
			}
			return nil, fmt.Errorf("jabcode: parse GPU secondary result slot %d payload: %w", poolSlot, err)
		}
		evidence, err := gpuPrimaryEvidenceResult(one, walk)
		if err != nil || !evidence.Admitted() {
			if err == nil {
				err = fmt.Errorf("jabcode: GPU secondary evidence was not admitted")
			}
			return nil, fmt.Errorf("jabcode: parse GPU secondary result slot %d evidence: %w", poolSlot, err)
		}
		symbol := core.DecodedSymbol{
			WireVariant:     variant,
			Index:           index,
			HostIndex:       host,
			HostPosition:    hostPosition,
			SideSize:        image.Pt(int(sideX), int(sideY)),
			MetadataModules: walk.ModuleCount,
			Meta: core.Metadata{
				NC:             walk.NC,
				MaskType:       walk.MaskType,
				DockedPosition: walk.DockedPosition,
				SideVersion:    walk.SideVersion,
				ECL:            walk.ECL,
			},
			Palette: walk.Palette,
			Data:    payload,
		}
		for pattern := range symbol.PatternPositions {
			base := gpuPrimaryResultPatterns + pattern*gpuFinderFoldPatternWords
			if word(base) != uint32(pattern) || word(base+5) == 0 {
				return nil, fmt.Errorf(
					"jabcode: GPU secondary result slot %d pattern %d is invalid",
					poolSlot,
					pattern,
				)
			}
			symbol.PatternPositions[pattern] = core.Pt(
				float64(math.Float32frombits(word(base+2))),
				float64(math.Float32frombits(word(base+3))),
			)
			symbol.ModuleSize += float64(math.Float32frombits(word(base+4))) / 4
		}
		results[index-1] = symbol
		seen[index-1] = true
		count = max(count, index)
	}
	for index := range count {
		if !seen[index] {
			return nil, fmt.Errorf("jabcode: GPU secondary result order is incomplete")
		}
	}
	return results[:count], nil
}
