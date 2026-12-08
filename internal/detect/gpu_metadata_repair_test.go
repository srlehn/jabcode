//go:build !js

package detect

import (
	"encoding/binary"
	"image"
	"testing"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/wire"
)

// TestGPUMetadataRepairMatchesHost runs metadata_ldpc_control.wgsl for every
// metadata part the device corrects and holds the repair switch it publishes to
// ecc.MetadataRepair, the host's decision for the same part, length and
// metadata colours.
func TestGPUMetadataRepairMatchesHost(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	t.Logf("Vulkan adapter: %s", device.Info().AdapterName)
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		if err := kernels.Close(); err != nil {
			t.Errorf("close GPU kernel set: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})
	kernel, err := kernels.metadataLDPCControl()
	if err != nil {
		t.Fatalf("compile metadata correction control: %v", err)
	}
	newBuffer := func(words int) *vulki.Buffer {
		t.Helper()
		buffer, err := device.NewBuffer(uint64(words * 4))
		if err != nil {
			t.Fatalf("allocate buffer: %v", err)
		}
		t.Cleanup(func() { _ = buffer.Close() })
		return buffer
	}
	sample := newBuffer(gpuSampleParamWords)
	metadata := newBuffer(gpuMetadataParamWords)
	params := newBuffer(gpuLDPCParamWords)
	record := newBuffer(gpuMetadataRecordWords)
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, sample),
		vulki.BindBuffer(1, metadata),
		vulki.BindBuffer(2, params),
		vulki.BindBuffer(3, record),
	)
	if err != nil {
		t.Fatalf("bind metadata correction control: %v", err)
	}
	t.Cleanup(func() { _ = bindings.Close() })

	word := func(value int) []byte { return binary.LittleEndian.AppendUint32(nil, uint32(value)) }
	upload := func(buffer *vulki.Buffer, index, value int) {
		t.Helper()
		if err := buffer.UploadAt(uint64(index*4), word(value)); err != nil {
			t.Fatalf("upload word %d: %v", index, err)
		}
	}
	grosses := append([]int{6}, gpuHistoricalMetadataLengths[:]...)
	checked := 0
	for _, variant := range []wire.Variant{wire.ISO23634, wire.ISOHighColor, wire.CurrentC, wire.BSI, wire.PreV2C} {
		block := gpuMetadataParams(image.Pt(21, 21), variant)
		for _, secondary := range []bool{false, true} {
			control := int(gpuMetadataProfile(variant))
			if secondary {
				control |= 1 << 17 // the sample's docked-secondary flag
			}
			for part := range gpuMetadataRepairParts {
				for _, colors := range []int{2, 4, 8, 16, 256} {
					for _, gross := range grosses {
						if err := metadata.Upload(block[:]); err != nil {
							t.Fatalf("upload metadata parameters: %v", err)
						}
						upload(metadata, gpuMetadataParamCorrection, part)
						upload(sample, gpuSampleParamMetadataProfile, control)
						upload(record, gpuMetadataRecordColors, colors)
						upload(record, gpuMetadataRecordPart3Gross, gross)

						recorder, err := device.NewRecorder()
						if err != nil {
							t.Fatalf("create recorder: %v", err)
						}
						if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
							t.Fatalf("dispatch metadata correction control: %v", err)
						}
						if err := submitAndWait(recorder); err != nil {
							t.Fatalf("run metadata correction control: %v", err)
						}
						got := make([]byte, gpuLDPCParamWords*4)
						if err := params.Download(got); err != nil {
							t.Fatalf("download LDPC parameters: %v", err)
						}
						at := func(index int) int { return int(binary.LittleEndian.Uint32(got[index*4:])) }
						if at(gpuLDPCParamAdmission) != 0 {
							continue
						}
						length := at(gpuLDPCParamLength)
						want := !ecc.MetadataRepair(variant, secondary, part, length, colors)
						if noRepair := at(gpuLDPCParamNoRepair) != 0; noRepair != want {
							t.Errorf("%s secondary=%t part %d, %d bits at %d colours: device withholds the repair %t, host %t",
								variant, secondary, part, length, colors, noRepair, want)
						}
						checked++
					}
				}
			}
		}
	}
	t.Logf("%d corrections agree", checked)
}
