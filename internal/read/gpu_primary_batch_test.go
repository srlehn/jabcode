package read

import (
	"image"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

func admittedBatchEvidence(payloadInitial uint32) core.PrimaryEvidence {
	return core.PrimaryEvidence{
		Available:           true,
		MetadataExplicit:    true,
		PaletteSeparation:   12,
		PaletteDisagreement: 1,
		PayloadInitial:      payloadInitial,
	}
}

func batchCandidate(variant wire.Variant, payload string, evidence core.PrimaryEvidence) gpuPrimaryMessageCandidate {
	return gpuPrimaryMessageCandidate{
		message: &Message{
			Variant:            variant,
			Data:               []byte(payload),
			ReaderTransmission: append([]byte("]j1"), payload...),
		},
		evidence: evidence,
	}
}

func TestSelectGPUPrimaryMessageAcceptsAgreementWithoutRanking(t *testing.T) {
	first := batchCandidate(wire.ISO23634, "payload", admittedBatchEvidence(5))
	second := batchCandidate(wire.ISO23634, "payload", admittedBatchEvidence(3))
	winner, ambiguous := selectGPUPrimaryMessage([]gpuPrimaryMessageCandidate{first, second})
	if ambiguous || winner != 0 {
		t.Fatalf("agreement selected (%d, %t), want first safe message", winner, ambiguous)
	}
}

// TestEmptyGPUPrimaryBatchIsDecisiveOnlyWhereWeighed follows a current-only
// level the way the level read does: the batch's verdict, then the level's
// next step. A batch that skipped a pass or an unsupported colour mode returns
// no attempts without having looked, and must hand the current family to the
// CPU route instead of ending the level as "no finders".
func TestEmptyGPUPrimaryBatchIsDecisiveOnlyWhereWeighed(t *testing.T) {
	capabilities := wire.ISO23634.Mask()
	for _, weighed := range []bool{true, false} {
		message, stage, evidence, decisive := decodeGPUPrimaryBatch(
			&detect.PrimaryDetector{}, nil, weighed, nil, capabilities, detect.FinderFamilyCurrent,
		)
		if message != nil || stage != readNoFinders || evidence || decisive != weighed {
			t.Fatalf(
				"empty batch weighed=%t = (%v, %v, %t, %t), want decisive=%t no-finders",
				weighed, message, stage, evidence, decisive, weighed,
			)
		}
		if decisive {
			continue
		}
		_, remaining, host := levelLocateAfterBatch(
			finderFamiliesForCapabilities(capabilities), capabilities,
			detect.PrimaryBatch{Weighed: weighed},
		)
		if !host || !remaining.Has(wire.ISO23634) {
			t.Fatalf("unweighed empty batch: host=%t remaining=%#x, want the CPU route with ISO", host, remaining)
		}
	}
}

func TestStreamReadsCompleteMessageFromUnweighedCurrentBatch(t *testing.T) {
	const payload = "a"
	data := appendMessageBits(nil, 28, 5) // latch lowercase
	data = appendMessageBits(data, 1, 5)
	data = append(data, 0, 0, 0, 0, 1) // no docked symbols, then the metadata flag
	direct := detect.PrimaryBatchAttempt{
		Variant: wire.ISO23634,
		Side:    image.Pt(21, 21),
		Result: core.PrimaryDeviceResult{
			Metadata: core.PrimaryMetadata{
				NC: 2, Colors: 8, SideVersion: image.Pt(1, 1),
				Palette: make([]byte, 8*3*spec.PaletteCopies(8)),
			},
			Payload:   data,
			PayloadOK: true,
			Evidence:  admittedBatchEvidence(0),
		},
	}
	failed := direct
	failed.Slot = 1
	failed.Result.PayloadOK = false
	unparseable := direct
	unparseable.Result.Payload = appendMessageBits(nil, 31, 5)
	unparseable.Result.Payload = appendMessageBits(unparseable.Result.Payload, 3, 2)
	unparseable.Result.Payload = appendMessageBits(unparseable.Result.Payload, 6, 3) // reserved ISO switch
	unparseable.Result.Payload = append(unparseable.Result.Payload, 0, 0, 0, 0, 1)
	wanted := detect.FinderFamilyCurrent.Mask() | detect.FinderFamilyBSI.Mask()
	for _, tc := range []struct {
		name     string
		attempts []detect.PrimaryBatchAttempt
		decoded  bool
	}{
		{"complete message", []detect.PrimaryBatchAttempt{failed, direct}, true},
		{"no complete message", []detect.PrimaryBatchAttempt{failed}, false},
		{"corrected bits do not parse", []detect.PrimaryBatchAttempt{unparseable}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			read := streamDeviceRead{unjudged: wanted}
			batch := detect.PrimaryBatch{Attempts: tc.attempts}
			if !read.readCurrentBatch(&detect.PrimaryDetector{}, batch, wire.ISO23634.Mask(), &streamWork{}) {
				t.Fatal("an unweighed current batch fell through to the historical batch")
			}
			if tc.decoded {
				if read.data == nil || string(read.data.Data) != payload ||
					read.unjudged != 0 || !read.f.located || read.f.attempt != direct.GridKey() {
					t.Fatalf("complete message did not finish the level: %+v", read)
				}
			} else if read.data != nil || read.unjudged != wanted || read.sampled {
				t.Fatalf("incomplete result must leave the level to the host locate: %+v", read)
			}
		})
	}
}

// TestSeededReadStartsFromACorrectedPrimary has a batch sample a symbol it could
// not correct before one it could. The host's seeded read must start from the
// latter, and from the first sample only where none corrected.
func TestSeededReadStartsFromACorrectedPrimary(t *testing.T) {
	attempt := func(slot int, corrected bool) detect.PrimaryBatchAttempt {
		return detect.PrimaryBatchAttempt{Slot: slot, Side: image.Pt(21, 21), Result: core.PrimaryDeviceResult{PayloadOK: corrected}}
	}
	for _, test := range []struct {
		attempts []detect.PrimaryBatchAttempt
		want     int
	}{
		{[]detect.PrimaryBatchAttempt{attempt(0, false), attempt(1, true), attempt(2, true)}, 1},
		{[]detect.PrimaryBatchAttempt{attempt(0, false), attempt(1, false)}, 0},
	} {
		var read streamDeviceRead
		read.keepSampled(test.attempts, detect.FinderFamilyBSI)
		if !read.sampled || read.attempt.Slot != test.want {
			t.Errorf("started from slot %d (%t), want %d", read.attempt.Slot, read.sampled, test.want)
		}
	}
}

// TestLevelLocateAfterBatchNeverKeepsTheCurrentFamily pins the seam that keeps
// the finder fold retired. The device locate must never be handed the current
// family again: its directional sweeps materialize now that the fold which
// read them where they lay is gone, so keeping the family there would trade
// the fold readback for compacted candidates and their tails.
//
// **The second family is taken off that locate on its own verdict, not the
// current family's.** The batch weighs each independently, so a second family
// it declined or did not cover keeps its fallback: a decline there is an
// invalid or deferred assembly or a dropped record, which is incomplete
// evidence, and reading it as "no finder" would suppress a decoder family this
// build compiles in.
func TestLevelLocateAfterBatchNeverKeepsTheCurrentFamily(t *testing.T) {
	both := wire.ISO23634.Mask() | wire.BSI.Mask()
	currentOnly := wire.ISO23634.Mask()
	cases := []struct {
		name         string
		capabilities wire.Capabilities
		weighed      bool
		second       detect.PrimaryBatchSecondFamily
		wantHost     bool
		wantFamilies detect.FinderFamilySet
	}{
		{
			name:         "both families weighed leaves the level nothing to sweep",
			capabilities: both,
			weighed:      true,
			second:       detect.PrimaryBatchSecondFamily{Weighed: true},
			wantFamilies: 0,
		},
		{
			name: "a declined second family keeps its fallback",
			// Not an answer: the assembly deferred or a record was dropped, so
			// the family still has to be located somewhere.
			capabilities: both,
			weighed:      true,
			second:       detect.PrimaryBatchSecondFamily{Declined: 1},
			wantFamilies: detect.FinderFamilyBSI.Mask(),
		},
		{
			name:         "a second family the batch did not cover keeps its fallback",
			capabilities: both,
			weighed:      true,
			second:       detect.PrimaryBatchSecondFamily{},
			wantFamilies: detect.FinderFamilyBSI.Mask(),
		},
		{
			// The sequence a located-is-not-decoded confusion would lose. The
			// current family locates on an early pass, so the prepared-pass
			// ladder stops and the second family never runs the later passes -
			// then the located quad fails metadata or payload, and the read
			// needs the family that was never searched. A quad is not a decode,
			// so the passes that did not happen must not read as weighed.
			name:         "a family the ladder stopped short of keeps its fallback",
			capabilities: both,
			weighed:      true,
			second:       detect.PrimaryBatchSecondFamily{Have: false, Weighed: false},
			wantFamilies: detect.FinderFamilyBSI.Mask(),
		},
		{
			name:         "weighed with nothing beside it leaves no locate",
			capabilities: currentOnly,
			weighed:      true,
			second:       detect.PrimaryBatchSecondFamily{Weighed: true},
			wantFamilies: 0,
		},
		{
			name:         "unweighed falls back to the host",
			capabilities: both,
			weighed:      false,
			second:       detect.PrimaryBatchSecondFamily{Weighed: true},
			wantHost:     true,
		},
		{
			name:         "unweighed falls back to the host with no BSI compiled",
			capabilities: currentOnly,
			weighed:      false,
			wantHost:     true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wanted := finderFamiliesForCapabilities(tc.capabilities)
			if !wanted.Has(detect.FinderFamilyCurrent) {
				t.Fatalf("case needs the current family wanted, got %#x", wanted)
			}
			families, remaining, host := levelLocateAfterBatch(
				wanted, tc.capabilities,
				detect.PrimaryBatch{Weighed: tc.weighed, Second: tc.second},
			)
			if host != tc.wantHost {
				t.Fatalf("host fallback = %v, want %v", host, tc.wantHost)
			}
			if families.Has(detect.FinderFamilyCurrent) {
				t.Fatalf("device locate kept the current family: %#x", families)
			}
			if host {
				// The host route has to be handed everything, because it is
				// covering the family the device locate no longer may.
				if remaining != tc.capabilities {
					t.Fatalf("host fallback left %#x, want %#x", remaining, tc.capabilities)
				}
				return
			}
			want := tc.wantFamilies & wanted
			if families != want {
				t.Fatalf("device locate families %#x, want %#x", families, want)
			}
			if remaining.Has(wire.ISO23634) {
				t.Fatalf("device locate capabilities %#x still carry the current wire", remaining)
			}
		})
	}
}

func TestDefaultGPUPrimaryFailureRetainsAlignmentFallback(t *testing.T) {
	attempt := detect.PrimaryBatchAttempt{
		Variant: wire.ISO23634,
		Side:    image.Pt(spec.VersionToSize(6), spec.VersionToSize(6)),
		Result: core.PrimaryDeviceResult{
			Metadata: core.PrimaryMetadata{
				Defaulted: true,
				NC:        spec.DefaultModuleColorMode,
				Colors:    1 << (spec.DefaultModuleColorMode + 1),
				Palette: make([]byte,
					(1<<(spec.DefaultModuleColorMode+1))*
						spec.PaletteCopies(1<<(spec.DefaultModuleColorMode+1))*3),
			},
			PayloadOK: false,
			Evidence: core.PrimaryEvidence{
				Available: true,
			},
		},
	}
	message, stage, evidence, decisive := decodeGPUPrimaryBatch(
		&detect.PrimaryDetector{}, []detect.PrimaryBatchAttempt{attempt}, true, nil,
		wire.ISO23634.Mask(), detect.FinderFamilyCurrent,
	)
	if message != nil || stage != readSampled || !evidence || decisive {
		t.Fatalf(
			"default failed batch = (%v, %v, %t, %t), want non-decisive sampled evidence",
			message, stage, evidence, decisive,
		)
	}
}

func TestSelectGPUPrimaryMessageRequiresStrictDominance(t *testing.T) {
	weak := admittedBatchEvidence(4)
	weak.PaletteSeparation = 11
	first := batchCandidate(wire.ISO23634, "first", admittedBatchEvidence(5))
	conflict := batchCandidate(wire.ISO23634, "conflict", weak)
	if winner, ambiguous := selectGPUPrimaryMessage(
		[]gpuPrimaryMessageCandidate{first, conflict},
	); !ambiguous || winner != -1 {
		t.Fatalf("incomparable messages selected (%d, %t)", winner, ambiguous)
	}

	dominant := batchCandidate(wire.ISO23634, "dominant", admittedBatchEvidence(3))
	if winner, ambiguous := selectGPUPrimaryMessage(
		[]gpuPrimaryMessageCandidate{first, dominant},
	); ambiguous || winner != 1 {
		t.Fatalf("dominant message selected (%d, %t), want candidate 1", winner, ambiguous)
	}
}

func TestSelectGPUPrimaryMessageTreatsCrossWireParseAsConflict(t *testing.T) {
	evidence := admittedBatchEvidence(5)
	iso := batchCandidate(wire.ISO23634, "same-bits", evidence)
	current := batchCandidate(wire.CurrentC, "same-bits", evidence)
	if winner, ambiguous := selectGPUPrimaryMessage(
		[]gpuPrimaryMessageCandidate{iso, current},
	); !ambiguous || winner != -1 {
		t.Fatalf("cross-wire parse selected (%d, %t), want ambiguity", winner, ambiguous)
	}
}
