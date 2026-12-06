//go:build jabcode_bsi && !js

package detect

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/wire"
)

// historicalCompactRecord fills one slot of a synthetic historical batch. Every
// word of a filled slot is random, so a record copied from the wrong offset
// cannot match by accident.
type historicalCompactRecord struct {
	record        int
	metaFailed    bool
	payloadOK     bool
	paletteBytes  uint32
	netBits       uint32
	wantPalette   int
	wantPayload   int
	emptyButNoisy bool
}

func historicalCompactSlotBase(record int) int {
	if record < gpuPrimaryResultSecondSlots {
		return (gpuPrimaryResultFamilySlots + record) * gpuPrimaryResultWords
	}
	return gpuPrimaryResultSecondaryBase + (record-gpuPrimaryResultSecondSlots)*gpuPrimaryResultWords
}

// runHistoricalCompact uploads batch into the resident result, packs it with
// kernel into section and returns the section's bytes.
func runHistoricalCompact(
	t *testing.T,
	ctx *gpuRouteContext,
	kernel *vulki.Kernel,
	section *vulki.Buffer,
	batch []byte,
) []byte {
	t.Helper()
	resident := ctx.resident
	if err := resident.primaryResult.Upload(batch); err != nil {
		t.Fatal(err)
	}
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, section),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer bindings.Close()
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		_ = recorder.Close()
		t.Fatal(err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatal(err)
	}
	out := make([]byte, section.Size())
	if err := section.Download(out); err != nil {
		t.Fatal(err)
	}
	return out
}

// TestGPUHistoricalCompactCarriesWhatTheHostReads holds the packed historical
// section to the bytes the host reads from the fixed batch: every filled
// slot's header and palette, its corrected payload where correction succeeded
// behind admitted metadata, the family's decision, and nothing of an empty
// slot. A payload the host would discard is the one thing left behind.
func TestGPUHistoricalCompactCarriesWhatTheHostReads(t *testing.T) {
	_, ctx := newSecondaryQueueContext(t)
	resident := ctx.resident
	random := rand.New(rand.NewPCG(1, 2))
	records := []historicalCompactRecord{
		{record: 0, payloadOK: true, paletteBytes: 48, netBits: 1000, wantPalette: 12, wantPayload: 32},
		{record: 1, paletteBytes: 1536, netBits: 5000, wantPalette: 384},
		{record: 2, emptyButNoisy: true},
		{record: 5, metaFailed: true, payloadOK: true, paletteBytes: 7, netBits: 64, wantPalette: 2},
		{record: gpuPrimaryResultSecondSlots, payloadOK: true, paletteBytes: 24, netBits: 2000, wantPalette: 6, wantPayload: 63},
		{record: gpuPrimaryResultSecondSlots + 7, payloadOK: true, paletteBytes: 0, netBits: 33, wantPayload: 2},
	}
	batch := make([]byte, resident.primaryResult.Size())
	put := func(word int, value uint32) { binary.LittleEndian.PutUint32(batch[word*4:], value) }
	for word := range gpuPrimaryResultBSIWords {
		put(gpuPrimaryResultBSIStatus+word, random.Uint32())
	}
	for _, r := range records {
		base := historicalCompactSlotBase(r.record)
		for word := range gpuPrimaryResultWords {
			put(base+word, random.Uint32())
		}
		if r.emptyButNoisy {
			put(base+gpuPrimaryResultSideX, 0)
			put(base+gpuPrimaryResultSideY, 0)
			continue
		}
		put(base+gpuPrimaryResultMetaStatus, 0)
		if r.metaFailed {
			put(base+gpuPrimaryResultMetaStatus, gpuMetadataStatusFailed)
		}
		put(base+gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadFailed)
		if r.payloadOK {
			put(base+gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
		}
		put(base+gpuPrimaryResultPaletteLen, r.paletteBytes)
		put(base+gpuPrimaryResultNetBits, r.netBits)
	}

	out := runHistoricalCompact(t, ctx, resident.historicalCompactKernel, resident.historicalCompact, batch)
	got, use, err := gpuHistoricalCompactExpand(out)
	if err != nil {
		t.Fatal(err)
	}

	want := make([]byte, gpuPrimaryResultBatchBytes)
	span := func(from, words int) {
		copy(want[from*4:(from+words)*4], batch[from*4:(from+words)*4])
	}
	span(gpuPrimaryResultBSIStatus, gpuPrimaryResultBSIWords)
	wantWords := gpuHistoricalCompactFirstRecord
	wantRecords := 0
	for _, r := range records {
		if r.emptyButNoisy {
			continue
		}
		base := historicalCompactSlotBase(r.record)
		span(base, gpuPrimaryResultHeaderWords+r.wantPalette)
		span(base+gpuPrimaryResultPayload, r.wantPayload)
		wantWords += gpuHistoricalCompactRecordPrefix + gpuPrimaryResultHeaderWords +
			r.wantPalette + r.wantPayload
		wantRecords++
	}
	if use != (gpuHistoricalCompactUse{Records: wantRecords, Words: wantWords}) {
		t.Errorf("section use = %+v, want %d records in %d words", use, wantRecords, wantWords)
	}
	if !bytes.Equal(got, want) {
		for word := 0; word < len(want)/4; word++ {
			g := binary.LittleEndian.Uint32(got[word*4:])
			w := binary.LittleEndian.Uint32(want[word*4:])
			if g != w {
				t.Fatalf("expanded batch word %d = %#x, want %#x", word, g, w)
			}
		}
	}
}

// TestGPUHistoricalCompactOverflowLeavesTheFamilyUnjudged holds a section too
// small for the candidates to the one answer that cannot mislead: the decision
// stays, the family reads unweighed, and no attempt is offered, so the level
// falls back to its own locate instead of choosing among part of the set.
func TestGPUHistoricalCompactOverflowLeavesTheFamilyUnjudged(t *testing.T) {
	_, ctx := newSecondaryQueueContext(t)
	resident := ctx.resident
	// Room for one record of a 32-word payload and a 12-word palette, not two.
	capacity := gpuHistoricalCompactFirstRecord +
		gpuHistoricalCompactRecordPrefix + gpuPrimaryResultHeaderWords + 12 + 32 + 10
	kernel, err := resident.kernels.kernel(
		"historical result compaction, test capacity",
		gpuHistoricalCompactShaderSource(capacity),
		gpuKernelLayoutHistoricalCompact,
	)
	if err != nil {
		t.Fatal(err)
	}
	section, err := resident.device.NewBuffer(uint64(capacity * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer section.Close()

	batch := make([]byte, resident.primaryResult.Size())
	put := func(word int, value uint32) { binary.LittleEndian.PutUint32(batch[word*4:], value) }
	// A decision that admitted every pass would read as weighed on its own.
	put(gpuPrimaryResultBSIStatus+gpuFinderDecisionDiagnostic,
		uint32(gpuFinderDiagnosticPassSet)<<gpuFinderDiagnosticAdmittedShift)
	for _, record := range []int{0, 1} {
		base := historicalCompactSlotBase(record)
		put(base, gpuPrimaryResultMagic)
		put(base+1, gpuPrimaryResultVersion)
		put(base+gpuPrimaryResultSideX, 21)
		put(base+gpuPrimaryResultSideY, 21)
		put(base+gpuPrimaryResultPayloadStatus, gpuPrimaryPayloadOK)
		put(base+gpuPrimaryResultPaletteLen, 48)
		put(base+gpuPrimaryResultNetBits, 1000)
	}
	out := runHistoricalCompact(t, ctx, kernel, section, batch)
	family, use, err := gpuHistoricalCompactFamily(out, []wire.Variant{wire.BSI})
	if err != nil {
		t.Fatal(err)
	}
	if !use.Overflow || use.Records != 1 {
		t.Errorf("section use = %+v, want an overflow after one record", use)
	}
	if family.Weighed || len(family.Attempts) != 0 {
		t.Errorf("overflowed family weighed %v with %d attempts, want unweighed and none",
			family.Weighed, len(family.Attempts))
	}
}
