//go:build !js

package detect

import (
	"bytes"
	"image"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
	"github.com/srlehn/jabcode/internal/wire"
)

func TestGPUHistoricalDiagnosticAttemptsShareDirectGrid(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer device.Close()
	side := image.Pt(21, 21)
	pixels := bytes.Repeat([]byte{1, 2, 3, 255}, side.X*side.Y)
	captured := append([]byte{1, 0, 0, 0}, pixels...)
	buffer, err := device.NewBuffer(uint64(len(captured)))
	if err != nil {
		t.Fatalf("allocate captured grid: %v", err)
	}
	defer buffer.Close()
	if err := buffer.Upload(captured); err != nil {
		t.Fatalf("upload captured grid: %v", err)
	}
	capture := &gpuPassCapture{}
	capture.historical[0] = buffer
	attempts := []PrimaryBatchAttempt{
		{Family: FinderFamilyBSI, Side: side, Slot: 0, Variant: wire.BSI},
		{Family: FinderFamilyBSI, Side: side, Slot: 1, Variant: wire.PreV2C},
	}
	phaseprobe.Enable()
	defer phaseprobe.Disable()
	diagnostics := BatchDiagnostics{}
	if err := collectBatchSamples(capture, &diagnostics, attempts); err != nil {
		t.Fatal(err)
	}
	first := diagnostics.Grids[attempts[0].GridKey()]
	second := diagnostics.Grids[attempts[1].GridKey()]
	if first == nil || first != second || !bytes.Equal(first.Pix, pixels) {
		t.Fatal("both historical slots should report the same captured grid")
	}
	got := phaseprobe.SnapshotCounts()["download.diag_sampled_grid"]
	want := phaseprobe.Counter{Ops: 1, Bytes: int64(len(captured))}
	if got != want {
		t.Fatalf("sampled grid downloads = %+v, want %+v", got, want)
	}
}
