//go:build jabcode_bsi && jabcode_non_iso_encode && !js

package read

import (
	"bytes"
	"image"
	"slices"
	"testing"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestDeviceKeepsACorrectedBSIPrimary covers one symbol of a BSI code, so that the
// device corrects the primary and gives its tree up. The frame must go on from that
// primary: one that only the device can correct would be lost to a second
// correction on the host, and the batch may have sampled another symbol first.
func TestDeviceKeepsACorrectedBSIPrimary(t *testing.T) {
	code, _, _, right := bsiRow(t, 4)
	size := image.Pt(1920, 1080)
	warmDockedDevice(t, size)
	frame := framed(code, size, right)
	s := NewStreamOnly(wire.BSI)
	t.Cleanup(func() { _ = s.Close() })
	if _, err := s.DecodeMessage(frame); err == nil {
		t.Fatal("a code with a symbol covered read whole")
	}
	if s.work.deviceDocked != 1 || s.work.correctionChains != 1 {
		t.Fatalf("the frame did not go on from the device's primary: %+v", s.work)
	}

	f := &streamFrame{s: s}
	capabilities, family := f.begin(), detect.FinderFamilyBSI
	p := newPyramid(frame)
	session := f.takeGPU(frame, p)
	if session == nil {
		t.Fatal("the device did not take the frame")
	}
	t.Cleanup(func() { f.releaseGPU(capabilities, family.Mask()) })
	variants, n := historicalObservationVariants(capabilities)
	d, batch, _, err := session.ReplayLevelBatch(
		streamGPULevel(p, size.Y), nil, variants[:n], family.Mask(), detect.IntensiveDetect,
	)
	if err != nil {
		t.Fatal(err)
	}
	at := slices.IndexFunc(batch.Second.Attempts, func(a detect.PrimaryBatchAttempt) bool { return a.Result.PayloadOK })
	if at < 0 || !batch.Second.Weighed {
		t.Fatal("the batch corrected no primary")
	}
	corrected := batch.Second.Attempts[at]
	failed, other := corrected, corrected
	failed.Result.PayloadOK = false
	other.Result.Payload = slices.Clone(corrected.Result.Payload)
	other.Result.Payload[0] ^= 1
	for _, test := range []struct {
		name     string
		attempts []detect.PrimaryBatchAttempt
		goesOn   bool
	}{
		{"after one that failed", []detect.PrimaryBatchAttempt{failed, corrected}, true},
		{"beside another primary", []detect.PrimaryBatchAttempt{corrected, other}, false},
		{"beside another primary, in the other order", []detect.PrimaryBatchAttempt{other, corrected}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			batch := batch
			batch.Second.Attempts = test.attempts
			read := streamDeviceRead{unjudged: family.Mask()}
			var docked dockedBatch
			data, _, _, tried := decodeGPUSecondFamilyBatch(d, batch, family.Mask(), &read.f, capabilities, &docked)
			if !tried || data != nil {
				t.Fatalf("tried %t, message %t", tried, data != nil)
			}
			read.settle(data, &docked, test.attempts, family, true)
			if !test.goesOn {
				if read.docked != nil || read.sampled || read.unjudged != 0 {
					t.Fatalf("a contradiction left something to go on from: %+v", read)
				}
				return
			}
			if read.docked == nil || len(read.docked.nodes) != 2 || read.docked.nodes[0].docked[2] == 0 ||
				!bytes.Equal(read.docked.nodes[0].symbol.Data, corrected.Result.Payload) {
				t.Fatal("the corrected primary and its left symbol were not kept")
			}
			if core.Pt(0, 0) == read.docked.nodes[0].symbol.PatternPositions[0] || read.f.family != family {
				t.Error("the kept primary has no place in the frame")
			}
		})
	}
}
