//go:build (jabcode_bsi || jabcode_legacy) && !js

package detect

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"strings"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/phaseprobe"
)

//go:embed shaders/diag_secondary_capture.wgsl
var diagSecondaryCaptureWGSL string

// The secondary capture's layout. A header holds the started count, the phase
// word each dispatch reads and the record open in the current queue
// iteration, one past its number so zero means none. Each record's header
// follows, then each record's two grid regions: the metadata strip, then the
// full grid, each as large as the working grid. A header's metadata is the
// working record's colour mode through mask words, in record order, then its
// docked position. The queue starts at most one secondary per iteration and
// runs one iteration per result slot and one per root, so that many records
// hold every secondary a batch can start.
const (
	gpuDiagSecondaryCount   = 0
	gpuDiagSecondaryPhase   = 1
	gpuDiagSecondaryCurrent = 2
	gpuDiagSecondaryHeaders = 4

	gpuDiagSecondaryRoot           = 0
	gpuDiagSecondaryIndex          = 1
	gpuDiagSecondaryHost           = 2
	gpuDiagSecondaryDockedPosition = 3
	gpuDiagSecondaryHostPosition   = 4
	gpuDiagSecondaryStage          = 5
	gpuDiagSecondaryMetadataSide   = 6
	gpuDiagSecondarySide           = gpuDiagSecondaryMetadataSide + 2
	gpuDiagSecondaryPatterns       = gpuDiagSecondarySide + 2
	gpuDiagSecondaryMeta           = gpuDiagSecondaryPatterns + 4*gpuFinderFoldPatternWords
	gpuDiagSecondaryMetaWords      = gpuMetadataRecordMask - gpuMetadataRecordNC + 1
	gpuDiagSecondaryMetaDocked     = gpuDiagSecondaryMeta + gpuDiagSecondaryMetaWords
	gpuDiagSecondaryHeaderWords    = gpuDiagSecondaryMetaDocked + 1

	gpuDiagSecondaryCapacity = gpuSecondaryResultSlots + gpuPrimaryResultSecondSlots
	gpuDiagSecondaryGrids    = gpuDiagSecondaryHeaders + gpuDiagSecondaryCapacity*gpuDiagSecondaryHeaderWords
	gpuDiagSecondaryWords    = gpuDiagSecondaryGrids + 2*gpuDiagSecondaryCapacity*gpuSampleResultWords

	gpuDiagSecondaryStarted   = 1
	gpuDiagSecondaryMetadata  = 2
	gpuDiagSecondarySampled   = 4
	gpuDiagSecondaryCommitted = 8
	gpuDiagSecondaryDescribed = 16

	gpuDiagSecondaryPhaseStart    = 0
	gpuDiagSecondaryPhaseMetadata = 1
	gpuDiagSecondaryPhaseSample   = 2
	gpuDiagSecondaryPhaseEnd      = 3

	gpuDiagSecondaryWorkgroup = 256
)

func gpuDiagSecondaryShaderSource() string {
	var prefix strings.Builder
	for _, constant := range []struct {
		name  string
		value int
	}{
		{"CONTROL_BASE", gpuSecondaryControlBase},
		{"SAMPLE_SIDE_X", gpuSampleParamSideX},
		{"SAMPLE_SIDE_Y", gpuSampleParamSideY},
		{"GRID_WORDS", gpuSampleResultWords},
		{"PATTERN_WORDS", gpuFinderFoldPatternWords},
		{"CAPTURE_COUNT", gpuDiagSecondaryCount},
		{"CAPTURE_PHASE", gpuDiagSecondaryPhase},
		{"CAPTURE_CURRENT", gpuDiagSecondaryCurrent},
		{"CAPTURE_HEADERS", gpuDiagSecondaryHeaders},
		{"CAPTURE_GRIDS", gpuDiagSecondaryGrids},
		{"CAPACITY", gpuDiagSecondaryCapacity},
		{"HEADER_WORDS", gpuDiagSecondaryHeaderWords},
		{"HEADER_ROOT", gpuDiagSecondaryRoot},
		{"HEADER_INDEX", gpuDiagSecondaryIndex},
		{"HEADER_HOST", gpuDiagSecondaryHost},
		{"HEADER_DOCKED_POSITION", gpuDiagSecondaryDockedPosition},
		{"HEADER_HOST_POSITION", gpuDiagSecondaryHostPosition},
		{"HEADER_STAGE", gpuDiagSecondaryStage},
		{"HEADER_METADATA_SIDE", gpuDiagSecondaryMetadataSide},
		{"HEADER_SIDE", gpuDiagSecondarySide},
		{"HEADER_PATTERNS", gpuDiagSecondaryPatterns},
		{"HEADER_META", gpuDiagSecondaryMeta},
		{"HEADER_META_DOCKED", gpuDiagSecondaryMetaDocked},
		{"META_WORDS", gpuDiagSecondaryMetaWords},
		{"STAGE_STARTED", gpuDiagSecondaryStarted},
		{"STAGE_METADATA", gpuDiagSecondaryMetadata},
		{"STAGE_SAMPLED", gpuDiagSecondarySampled},
		{"STAGE_COMMITTED", gpuDiagSecondaryCommitted},
		{"STAGE_DESCRIBED", gpuDiagSecondaryDescribed},
		{"PHASE_START", gpuDiagSecondaryPhaseStart},
		{"PHASE_METADATA", gpuDiagSecondaryPhaseMetadata},
		{"PHASE_SAMPLE", gpuDiagSecondaryPhaseSample},
		{"PHASE_END", gpuDiagSecondaryPhaseEnd},
		{"COPY_WORKGROUP", gpuDiagSecondaryWorkgroup},
	} {
		fmt.Fprintf(&prefix, "const %s: u32 = %du;\n", constant.name, constant.value)
	}
	return prefix.String() + diagSecondaryCaptureWGSL
}

func (set *gpuDecodeKernels) diagSecondaryCapture() (*vulki.Kernel, error) {
	return set.kernel("diagnostic secondary capture", gpuDiagSecondaryShaderSource(), []vulki.BindingLayout{
		{Binding: 0, Access: vulki.BufferReadOnly},
		{Binding: 1, Access: vulki.BufferReadOnly},
		{Binding: 2, Access: vulki.BufferReadOnly},
		{Binding: 3, Access: vulki.BufferReadOnly},
		{Binding: 4, Access: vulki.BufferReadWrite},
		{Binding: 5, Access: vulki.BufferReadOnly},
	})
}

// startSecondaries prepares the record of the secondary queue about to be
// recorded, which starts empty.
func (capture *gpuPassCapture) startSecondaries(recorder *vulki.Recorder, resident *gpuResidentBinarizer) error {
	if capture.secondaries == nil {
		kernel, err := capture.kernels.diagSecondaryCapture()
		if err != nil {
			return err
		}
		buffer, err := capture.device.NewBuffer(gpuDiagSecondaryWords * 4)
		if err != nil {
			return fmt.Errorf("jabcode: allocate GPU secondary capture: %w", err)
		}
		bindings, err := kernel.NewBindings(
			vulki.BindBuffer(0, resident.primaryResultControl),
			vulki.BindBuffer(1, resident.sampleParams),
			vulki.BindBuffer(2, resident.sampleResult),
			vulki.BindBuffer(3, resident.secondaryIndirect),
			vulki.BindBuffer(4, buffer),
			vulki.BindBuffer(5, resident.metadataRecord),
		)
		if err != nil {
			_ = buffer.Close()
			return fmt.Errorf("jabcode: bind GPU secondary capture: %w", err)
		}
		capture.secondaries, capture.secondaryKernel, capture.secondaryBindings = buffer, kernel, bindings
	}
	if err := recorder.Fill(capture.secondaries, 0, gpuDiagSecondaryGrids*4, 0); err != nil {
		return fmt.Errorf("jabcode: clear GPU secondary capture: %w", err)
	}
	if err := recorder.Barrier(capture.secondaries); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU secondary capture: %w", err)
	}
	return nil
}

// recordSecondaryPhase records the capture's dispatch for one queue stage.
func (capture *gpuPassCapture) recordSecondaryPhase(recorder *vulki.Recorder, phase uint32) error {
	if err := recorder.Fill(capture.secondaries, gpuDiagSecondaryPhase*4, 4, phase); err != nil {
		return fmt.Errorf("jabcode: select GPU secondary capture phase: %w", err)
	}
	if err := recorder.Barrier(capture.secondaries); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU secondary capture phase: %w", err)
	}
	groups := uint32(1)
	if phase == gpuDiagSecondaryPhaseMetadata || phase == gpuDiagSecondaryPhaseSample {
		groups = (gpuSampleResultWords + gpuDiagSecondaryWorkgroup - 1) / gpuDiagSecondaryWorkgroup
	}
	if err := recorder.Dispatch(
		capture.secondaryKernel, capture.secondaryBindings, vulki.Workgroups{X: groups, Y: 1, Z: 1},
	); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU secondary capture: %w", err)
	}
	if err := recorder.Barrier(capture.secondaries); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU secondary capture: %w", err)
	}
	return nil
}

// collectSecondaries downloads the secondaries the queue started for each
// listed historical attempt's tree, in the order the queue started them, and
// of each only the grids the queue sampled for it, and those only where
// BatchImages asks for them.
func (capture *gpuPassCapture) collectSecondaries(diag *BatchDiagnostics, attempts []PrimaryBatchAttempt) error {
	if capture.secondaries == nil {
		return nil
	}
	roots := make(map[int]BatchGridKey, len(attempts))
	for _, attempt := range attempts {
		if attempt.Family == FinderFamilyBSI && !attempt.AlignmentRetry {
			roots[gpuPrimaryResultFamilySlots+attempt.Slot] = attempt.GridKey()
		}
	}
	if len(roots) == 0 {
		return nil
	}
	headers := make([]byte, gpuDiagSecondaryGrids*4)
	phaseprobe.Count("download.diag_secondary_records", len(headers))
	if err := capture.secondaries.DownloadAt(0, headers); err != nil {
		return fmt.Errorf("jabcode: download GPU secondary records: %w", err)
	}
	word := func(at int) int { return int(binary.LittleEndian.Uint32(headers[at*4:])) }
	count := word(gpuDiagSecondaryCount)
	if count > gpuDiagSecondaryCapacity {
		return fmt.Errorf("jabcode: GPU secondary capture holds %d records", count)
	}
	for record := range count {
		at := gpuDiagSecondaryHeaders + record*gpuDiagSecondaryHeaderWords
		key, ok := roots[word(at+gpuDiagSecondaryRoot)]
		if !ok {
			continue
		}
		stage := word(at + gpuDiagSecondaryStage)
		secondary := BatchSecondary{
			Index:          word(at + gpuDiagSecondaryIndex),
			Host:           word(at + gpuDiagSecondaryHost),
			DockedPosition: word(at + gpuDiagSecondaryDockedPosition),
			HostPosition:   word(at + gpuDiagSecondaryHostPosition),
			Committed:      stage&gpuDiagSecondaryCommitted != 0,
		}
		if stage&gpuDiagSecondaryDescribed != 0 {
			field := func(record int) int { return word(at + gpuDiagSecondaryMeta + record - gpuMetadataRecordNC) }
			secondary.Meta = &core.Metadata{
				NC:             field(gpuMetadataRecordNC),
				MaskType:       field(gpuMetadataRecordMask),
				DockedPosition: word(at + gpuDiagSecondaryMetaDocked),
				SideVersion:    image.Pt(field(gpuMetadataRecordVersionX), field(gpuMetadataRecordVersionY)),
				ECL:            image.Pt(field(gpuMetadataRecordECLX), field(gpuMetadataRecordECLY)),
			}
		}
		var err error
		if stage&gpuDiagSecondaryMetadata != 0 && capture.images.Secondaries {
			secondary.Metadata, err = capture.secondaryGrid(2*record,
				word(at+gpuDiagSecondaryMetadataSide), word(at+gpuDiagSecondaryMetadataSide+1))
			if err != nil {
				return err
			}
		}
		if stage&gpuDiagSecondarySampled != 0 {
			secondary.Side = image.Pt(word(at+gpuDiagSecondarySide), word(at+gpuDiagSecondarySide+1))
			if capture.images.Secondaries {
				secondary.Grid, err = capture.secondaryGrid(2*record+1, secondary.Side.X, secondary.Side.Y)
				if err != nil {
					return err
				}
			}
			for pattern := range secondary.Patterns {
				base := at + gpuDiagSecondaryPatterns + pattern*gpuFinderFoldPatternWords
				secondary.Patterns[pattern] = FinderPattern{
					Typ:       pattern,
					direction: int(int32(word(base + 1))),
					Center: core.PointF{
						X: float64(math.Float32frombits(uint32(word(base + 2)))),
						Y: float64(math.Float32frombits(uint32(word(base + 3)))),
					},
					ModuleSize: float64(math.Float32frombits(uint32(word(base + 4)))),
					FoundCount: word(base + 5),
				}
			}
		}
		if diag.Secondaries == nil {
			diag.Secondaries = make(map[BatchGridKey][]BatchSecondary)
		}
		diag.Secondaries[key] = append(diag.Secondaries[key], secondary)
	}
	return nil
}

// secondaryGrid downloads one captured grid region at the side the queue
// sampled it with.
func (capture *gpuPassCapture) secondaryGrid(region, sideX, sideY int) (*core.Bitmap, error) {
	if sideX <= 0 || sideY <= 0 || 1+sideX*sideY > gpuSampleResultWords {
		return nil, fmt.Errorf("jabcode: GPU secondary capture cannot hold %dx%d modules", sideX, sideY)
	}
	words := make([]byte, (1+sideX*sideY)*4)
	phaseprobe.Count("download.diag_secondary_grid", len(words))
	offset := uint64(gpuDiagSecondaryGrids+region*gpuSampleResultWords) * 4
	if err := capture.secondaries.DownloadAt(offset, words); err != nil {
		return nil, fmt.Errorf("jabcode: download GPU secondary grid: %w", err)
	}
	return &core.Bitmap{Width: sideX, Height: sideY, Channels: 4, Pix: words[4:]}, nil
}
