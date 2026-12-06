//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	_ "embed"
	"fmt"
	"strings"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

//go:embed shaders/historical_compact.wgsl
var historicalCompactWGSL string

// The historical-only batch is what a failed current pyramid downloads. Its
// fixed layout sizes every attempt and secondary slot for the largest
// payload, so it crosses packed: the family's decision, then one record per
// filled slot, holding the slot, its palette and payload lengths, its header,
// its palette and, where correction succeeded, its corrected payload. Those
// are the only bytes of the batch the host reads.
//
// The section's size is fixed when the pass is recorded, since learning a
// size first would cost a readback of its own. Records that do not fit raise
// the overflow word instead of being cut. The host then downloads that level's
// whole batch, which stays resident beside the section, so the family is still
// judged on the device from every candidate, at the cost of one more transfer.
const (
	gpuHistoricalCompactHeaderWords  = 3
	gpuHistoricalCompactRecordPrefix = 3
	gpuHistoricalCompactRecords      = gpuPrimaryResultSecondSlots + gpuSecondaryResultSlots
	gpuHistoricalCompactFirstRecord  = gpuHistoricalCompactHeaderWords + gpuPrimaryResultBSIWords
	// gpuHistoricalCompactMaxRecordWords is a record with the largest palette
	// and the largest payload.
	gpuHistoricalCompactMaxRecordWords = gpuHistoricalCompactRecordPrefix + gpuPrimaryResultHeaderWords +
		gpuPrimaryResultPaletteMaxWords + gpuPrimaryResultPayloadMaxWords
	// gpuHistoricalCompactWords holds the decision and two of the largest
	// records.
	gpuHistoricalCompactWords       = gpuHistoricalCompactFirstRecord + 2*gpuHistoricalCompactMaxRecordWords
	gpuHistoricalCompactBytes       = gpuHistoricalCompactWords * 4
	gpuPrimaryResultPaletteMaxWords = gpuPrimaryResultPayload - gpuPrimaryResultHeaderWords
	gpuPrimaryResultPayloadMaxWords = gpuPrimaryResultDescriptor - gpuPrimaryResultPayload
)

// gpuHistoricalCompactUse is how much of a packed section a level filled.
type gpuHistoricalCompactUse struct {
	Records  int
	Words    int
	Overflow bool
}

func gpuHistoricalCompactShaderSource(capacityWords int) string {
	var prefix strings.Builder
	for _, constant := range []struct {
		name  string
		value int
	}{
		{"RESULT_WORDS", gpuPrimaryResultWords},
		{"RESULT_HEADER_WORDS", gpuPrimaryResultHeaderWords},
		{"RESULT_PALETTE_WORDS", gpuPrimaryResultPaletteMaxWords},
		{"RESULT_PAYLOAD", gpuPrimaryResultPayload},
		{"RESULT_PAYLOAD_WORDS", gpuPrimaryResultPayloadMaxWords},
		{"RESULT_FAMILY_SLOTS", gpuPrimaryResultFamilySlots},
		{"RESULT_SECOND_SLOTS", gpuPrimaryResultSecondSlots},
		{"RESULT_SECONDARY_BASE", gpuPrimaryResultSecondaryBase},
		{"RESULT_SECONDARY_SLOTS", gpuSecondaryResultSlots},
		{"RESULT_BSI_STATUS", gpuPrimaryResultBSIStatus},
		{"RESULT_BSI_WORDS", gpuPrimaryResultBSIWords},
		{"RESULT_SIDE_X", gpuPrimaryResultSideX},
		{"RESULT_SIDE_Y", gpuPrimaryResultSideY},
		{"RESULT_META_STATUS", gpuPrimaryResultMetaStatus},
		{"RESULT_PAYLOAD_STATUS", gpuPrimaryResultPayloadStatus},
		{"RESULT_PALETTE_BYTES", gpuPrimaryResultPaletteLen},
		{"RESULT_NET_BITS", gpuPrimaryResultNetBits},
		{"META_STATUS_FAILED", gpuMetadataStatusFailed},
		{"PAYLOAD_OK", gpuPrimaryPayloadOK},
		{"COMPACT_HEADER_WORDS", gpuHistoricalCompactHeaderWords},
		{"COMPACT_RECORD_PREFIX", gpuHistoricalCompactRecordPrefix},
		{"COMPACT_WORDS", capacityWords},
	} {
		fmt.Fprintf(&prefix, "const %s: u32 = %du;\n", constant.name, constant.value)
	}
	return prefix.String() + historicalCompactWGSL
}

var gpuKernelLayoutHistoricalCompact = []vulki.BindingLayout{
	{Binding: 0, Access: vulki.BufferReadOnly},
	{Binding: 1, Access: vulki.BufferReadWrite},
}

func (set *gpuDecodeKernels) historicalCompact() (*vulki.Kernel, error) {
	return set.kernel(
		"historical result compaction",
		gpuHistoricalCompactShaderSource(gpuHistoricalCompactWords),
		gpuKernelLayoutHistoricalCompact,
	)
}

func (resident *gpuResidentBinarizer) initializeHistoricalCompact() error {
	var err error
	resident.historicalCompact, err = resident.device.NewBuffer(gpuHistoricalCompactBytes)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU historical result section: %w", err)
	}
	resident.historicalCompactKernel, err = resident.kernels.historicalCompact()
	if err != nil {
		return err
	}
	resident.historicalCompactBindings, err = resident.historicalCompactKernel.NewBindings(
		vulki.BindBuffer(0, resident.primaryResult),
		vulki.BindBuffer(1, resident.historicalCompact),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU historical result compaction: %w", err)
	}
	return nil
}

// recordHistoricalCompact packs the historical-only batch once the secondary
// queue has closed every tree.
func (resident *gpuResidentBinarizer) recordHistoricalCompact(recorder *vulki.Recorder) error {
	if resident.historicalCompactBindings == nil {
		return fmt.Errorf("jabcode: resident GPU historical result compaction is unavailable")
	}
	if err := recorder.Barrier(resident.primaryResult); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU historical batch before packing: %w", err)
	}
	if err := recorder.Dispatch(
		resident.historicalCompactKernel, resident.historicalCompactBindings,
		vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU historical result compaction: %w", err)
	}
	if err := recorder.Barrier(resident.historicalCompact); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU historical result section: %w", err)
	}
	return nil
}

// gpuHistoricalCompactExpand puts a packed section's records back at their
// fixed batch offsets, so one validator reads both shapes. An overflowed
// section returns the decision alone.
func gpuHistoricalCompactExpand(out []byte) ([]byte, gpuHistoricalCompactUse, error) {
	var use gpuHistoricalCompactUse
	word := func(index int) uint32 {
		value, _ := gpuPrimaryResultWord(out, index)
		return value
	}
	if len(out) < gpuHistoricalCompactFirstRecord*4 {
		return nil, use, fmt.Errorf("jabcode: GPU historical result section is too short")
	}
	count, used, overflow := word(0), word(1), word(2)
	if count > gpuHistoricalCompactRecords || used < gpuHistoricalCompactFirstRecord ||
		int(used) > len(out)/4 || overflow > 1 {
		return nil, use, fmt.Errorf("jabcode: GPU historical result section shape is invalid")
	}
	use = gpuHistoricalCompactUse{Records: int(count), Words: int(used), Overflow: overflow != 0}
	batch := make([]byte, gpuPrimaryResultBatchBytes)
	copy(batch[gpuPrimaryResultBSIStatus*4:], out[gpuHistoricalCompactHeaderWords*4:gpuHistoricalCompactFirstRecord*4])
	if use.Overflow {
		return batch, use, nil
	}
	seen := make([]bool, gpuHistoricalCompactRecords)
	at := gpuHistoricalCompactFirstRecord
	for range count {
		if at+gpuHistoricalCompactRecordPrefix > int(used) {
			return nil, use, fmt.Errorf("jabcode: GPU historical result section is truncated")
		}
		record, palette, payload := int(word(at)), int(word(at+1)), int(word(at+2))
		if record >= gpuHistoricalCompactRecords || seen[record] ||
			palette > gpuPrimaryResultPaletteMaxWords || payload > gpuPrimaryResultPayloadMaxWords {
			return nil, use, fmt.Errorf("jabcode: GPU historical result record %d is invalid", record)
		}
		head := at + gpuHistoricalCompactRecordPrefix
		body := head + gpuPrimaryResultHeaderWords + palette
		end := body + payload
		if end > int(used) {
			return nil, use, fmt.Errorf("jabcode: GPU historical result record %d is truncated", record)
		}
		base := (gpuPrimaryResultFamilySlots + record) * gpuPrimaryResultWords
		if record >= gpuPrimaryResultSecondSlots {
			base = gpuPrimaryResultSecondaryBase +
				(record-gpuPrimaryResultSecondSlots)*gpuPrimaryResultWords
		}
		copy(batch[base*4:], out[head*4:body*4])
		copy(batch[(base+gpuPrimaryResultPayload)*4:], out[body*4:end*4])
		seen[record] = true
		at = end
	}
	if at != int(used) {
		return nil, use, fmt.Errorf("jabcode: GPU historical result section length is inconsistent")
	}
	return batch, use, nil
}

// historicalFamily reads the packed historical section this resident packed.
// An overflowed section is replaced by the historical part of the resident's
// batch, everything after the current family's slots.
func (resident *gpuResidentBinarizer) historicalFamily(
	section []byte,
	variants []wire.Variant,
) (PrimaryBatchSecondFamily, gpuHistoricalCompactUse, error) {
	batch, use, err := gpuHistoricalCompactExpand(section)
	if err != nil {
		return PrimaryBatchSecondFamily{}, use, err
	}
	if use.Overflow {
		if err := resident.downloadHistoricalBatch(batch); err != nil {
			return PrimaryBatchSecondFamily{}, use, err
		}
	}
	family, err := gpuPrimaryBatchSecondFamily(batch, variants)
	return family, use, err
}

func (resident *gpuResidentBinarizer) downloadHistoricalBatch(batch []byte) error {
	resident.mu.Lock()
	defer resident.mu.Unlock()
	if resident.closed || resident.device == nil || resident.device.Closed() {
		return fmt.Errorf("jabcode: resident GPU historical batch is unavailable")
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return fmt.Errorf("jabcode: create GPU historical batch recorder: %w", err)
	}
	defer recorder.Close()
	start := gpuPrimaryResultFamilySlots * gpuPrimaryResultWords * 4
	into := batch[start:gpuPrimaryResultBatchBytes]
	phaseprobe.Count("download.historical_result_overflow", len(into))
	if err := recorder.Download(resident.primaryResult, uint64(start), into); err != nil {
		return fmt.Errorf("jabcode: record GPU historical batch download: %w", err)
	}
	if err := submitAndWait(recorder); err != nil {
		return fmt.Errorf("jabcode: download overflowed GPU historical batch: %w", err)
	}
	return nil
}
