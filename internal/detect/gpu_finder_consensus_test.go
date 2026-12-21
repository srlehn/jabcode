//go:build !js

package detect

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestDeviceConsensusScoresThePoolItsQuadCameFrom gives the decision an
// inconsistent quad, a stray FP2 in place of the real one, with the real one
// still in the pool. A later direction then sees the real FP2 again, better
// supported and at a module size the other corners disagree with, and replaces
// it in the pool, as the host's accumulation does after its pick has kept the
// candidates it saw. The consensus must put the real FP2 back from the pool as
// it stood when the decision took its quad.
func TestDeviceConsensusScoresThePoolItsQuadCameFrom(t *testing.T) {
	resident := consensusResident(t)
	pattern := func(typ int, x, y, module float32, found uint32) []uint32 {
		return []uint32{uint32(typ), 1, math.Float32bits(x), math.Float32bits(y), math.Float32bits(module), found}
	}
	fp0, fp1, fp2, fp3 := pattern(0, 60, 60, 8, 8), pattern(1, 268, 60, 8, 8), pattern(2, 268, 268, 8, 8), pattern(3, 60, 268, 8, 8)
	stray := pattern(2, 480, 560, 16, 16)
	decision := make([]uint32, gpuFinderDecisionWords)
	decision[gpuFinderDecisionHave] = 1
	copy(decision[gpuFinderDecisionPatterns:], slices.Concat(fp0, fp1, stray, fp3))
	upload := func(buffer *vulki.Buffer, at int, words []uint32) {
		t.Helper()
		raw := make([]byte, 4*len(words))
		for i, word := range words {
			binary.LittleEndian.PutUint32(raw[4*i:], word)
		}
		if err := buffer.UploadAt(uint64(4*at), raw); err != nil {
			t.Fatal(err)
		}
	}
	record := func(step func(*vulki.Recorder) error) {
		t.Helper()
		recorder, err := resident.device.NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer recorder.Close()
		if err := step(recorder); err != nil {
			t.Fatal(err)
		}
		if err := submitAndWait(recorder); err != nil {
			t.Fatal(err)
		}
	}
	upload(resident.finderDecision, 0, decision)
	upload(resident.familyPool, 0, slices.Concat(fp0, fp1, fp2, fp3, stray))
	upload(resident.familyPoolRecord, 0, []uint32{5, 0, 0xf, 0})
	upload(resident.consensus.snapshot, 0, []uint32{0, 0})
	record(resident.recordFinderConsensusSnapshot)
	upload(resident.familyPool, 2*gpuFinderFoldPatternWords, pattern(2, 276, 276, 15, 20))
	record(func(recorder *vulki.Recorder) error { return resident.recordFinderConsensus(recorder, false) })

	raw := make([]byte, 4*gpuFinderDecisionWords)
	if err := resident.finderDecision.Download(raw); err != nil {
		t.Fatal(err)
	}
	word := func(index int) uint32 { return binary.LittleEndian.Uint32(raw[4*index:]) }
	at := gpuFinderDecisionPatterns + 2*gpuFinderFoldPatternWords
	x, y := math.Float32frombits(word(at+2)), math.Float32frombits(word(at+3))
	if word(gpuFinderDecisionConsistent) != 1 || x != 268 || y != 268 {
		t.Fatalf("decision consistent %d with FP2 at (%v, %v), want the real FP2 at (268, 268)",
			word(gpuFinderDecisionConsistent), x, y)
	}
}

// consensusResident is the resident workspace a current-family batch left,
// with its consensus made, held until the test ends.
func consensusResident(t *testing.T) *gpuResidentBinarizer {
	t.Helper()
	code, err := encode.Run(encode.Config{Colors: 8, ModuleSize: 8, SymbolNumber: 1}, []byte("consensus"))
	if err != nil {
		t.Fatal(err)
	}
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	session, err := NewGPUDecodeSessionWithDevice(device, core.BitmapFromImage(code), 1)
	if err != nil {
		_ = device.Close()
		t.Fatalf("new GPU session: %v", err)
	}
	t.Cleanup(func() {
		if err := session.Close(); err != nil {
			t.Errorf("close GPU session: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	if err := session.WaitReplayKernels(); err != nil {
		t.Fatalf("compile GPU kernels: %v", err)
	}
	_, _, release, err := session.DecodeLevelCurrentBatch(
		0, []wire.Variant{wire.ISO23634}, nil, FinderFamilyCurrent.Mask(), IntensiveDetect, nil,
	)
	if err != nil {
		t.Fatalf("GPU batch: %v", err)
	}
	t.Cleanup(release)
	contexts := session.workspace.contexts
	contexts.mu.Lock()
	defer contexts.mu.Unlock()
	if len(contexts.live) != 1 {
		t.Fatalf("%d route contexts, want the batch's one", len(contexts.live))
	}
	return contexts.live[0].resident
}
