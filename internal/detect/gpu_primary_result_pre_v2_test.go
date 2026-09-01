//go:build jabcode_legacy && !js

package detect

import (
	"encoding/binary"
	"testing"

	"github.com/srlehn/vulki"
)

func TestGPUPrimaryResultStripsPreV2Descriptors(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	kernel, err := kernels.primaryResult()
	if err != nil {
		_ = kernels.Close()
		_ = device.Close()
		t.Fatalf("compile primary result kernel: %v", err)
	}

	newBuffer := func(words int) *vulki.Buffer {
		t.Helper()
		buffer, err := device.NewBuffer(uint64(words * 4))
		if err != nil {
			t.Fatalf("allocate result parser buffer: %v", err)
		}
		return buffer
	}
	metadata := newBuffer(gpuMetadataRecordWords)
	payload := newBuffer(gpuPayloadParamWords)
	ldpc := newBuffer(gpuLDPCParamWords)
	net := newBuffer(gpuLDPCEvidenceBase + gpuLDPCEvidenceWords)
	resultWords := gpuPrimaryResultSecondaryBase + gpuPrimaryResultWords
	result := newBuffer(resultWords)
	sample := newBuffer(gpuSampleParamWords)
	control := newBuffer(gpuPrimaryResultControlWords)
	success := newBuffer(1)
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, metadata),
		vulki.BindBuffer(1, payload),
		vulki.BindBuffer(2, ldpc),
		vulki.BindBuffer(3, net),
		vulki.BindBuffer(4, result),
		vulki.BindBuffer(5, sample),
		vulki.BindBuffer(6, control),
		vulki.BindBuffer(7, success),
	)
	if err != nil {
		t.Fatalf("bind primary result kernel: %v", err)
	}
	t.Cleanup(func() {
		if err := bindings.Close(); err != nil {
			t.Errorf("close result parser bindings: %v", err)
		}
		for _, buffer := range []*vulki.Buffer{
			metadata, payload, ldpc, net, result, sample, control, success,
		} {
			if err := buffer.Close(); err != nil {
				t.Errorf("close result parser buffer: %v", err)
			}
		}
		if err := kernels.Close(); err != nil {
			t.Errorf("close result parser kernels: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close result parser device: %v", err)
		}
	})

	put := func(words []byte, index int, value uint32) {
		binary.LittleEndian.PutUint32(words[index*4:], value)
	}
	baseMetadata := make([]byte, gpuMetadataRecordWords*4)
	put(baseMetadata, gpuMetadataRecordStatus, gpuMetadataStatusOK)
	put(baseMetadata, gpuMetadataRecordNC, 1)
	put(baseMetadata, gpuMetadataRecordColors, 4)
	put(baseMetadata, gpuMetadataRecordVersionX, 2)
	put(baseMetadata, gpuMetadataRecordVersionY, 3)
	put(baseMetadata, gpuMetadataRecordECLX, 3)
	put(baseMetadata, gpuMetadataRecordECLY, 5)
	put(baseMetadata, gpuMetadataRecordMask, 1)
	if err := metadata.Upload(baseMetadata); err != nil {
		t.Fatalf("upload result parser metadata: %v", err)
	}

	cases := []struct {
		name         string
		secondary    bool
		hostPosition uint32
		dockPosition uint32
		version      uint32
		wantVersionX uint32
		wantVersionY uint32
	}{
		{name: "primary", dockPosition: 0, version: 4, wantVersionX: 2, wantVersionY: 4},
		{name: "secondary", secondary: true, hostPosition: 1, dockPosition: 2, version: 6, wantVersionX: 6, wantVersionY: 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			readOrder := make([]byte, 0, 16)
			for position := uint32(0); position < 4; position++ {
				if tc.secondary && position == tc.hostPosition {
					continue
				}
				if position == tc.dockPosition {
					readOrder = append(readOrder, 1)
				} else {
					readOrder = append(readOrder, 0)
				}
			}
			readOrder = append(readOrder, 1, 1)
			for shift := 4; shift >= 0; shift-- {
				readOrder = append(readOrder, byte((tc.version-1)>>shift&1))
			}
			for _, encoded := range []uint32{0, 2} {
				for shift := 2; shift >= 0; shift-- {
					readOrder = append(readOrder, byte(encoded>>shift&1))
				}
			}
			message := []byte{1, 0, 1}
			stream := append([]byte(nil), message...)
			for index := len(readOrder) - 1; index >= 0; index-- {
				stream = append(stream, readOrder[index])
			}
			stream = append(stream, 1, 0, 0)

			payloadWords := make([]byte, gpuPayloadParamWords*4)
			put(payloadWords, gpuPayloadParamNetBits, uint32(len(stream)))
			if err := payload.Upload(payloadWords); err != nil {
				t.Fatalf("upload result parser payload: %v", err)
			}
			if err := ldpc.Upload(make([]byte, gpuLDPCParamWords*4)); err != nil {
				t.Fatalf("upload result parser LDPC control: %v", err)
			}
			netWords := make([]byte, (gpuLDPCEvidenceBase+gpuLDPCEvidenceWords)*4)
			for index, bit := range stream {
				put(netWords, index, uint32(bit))
			}
			if err := net.Upload(netWords); err != nil {
				t.Fatalf("upload corrected result stream: %v", err)
			}
			if err := result.Upload(make([]byte, resultWords*4)); err != nil {
				t.Fatalf("clear result parser output: %v", err)
			}
			sampleWords := make([]byte, gpuSampleParamWords*4)
			put(sampleWords, gpuSampleParamDestWidth, 25)
			put(sampleWords, gpuSampleParamDestHeight, 29)
			metadataControl := gpuMetadataProfilePreV2C | gpuMetadataResultBatchFlag
			if tc.secondary {
				metadataControl |= 1 << 17
			}
			put(sampleWords, gpuSampleParamMetadataProfile, metadataControl)
			if err := sample.Upload(sampleWords); err != nil {
				t.Fatalf("upload result parser sample: %v", err)
			}
			controlWords := make([]byte, gpuPrimaryResultControlWords*4)
			put(controlWords, gpuPrimaryResultControlValid, 1)
			put(controlWords, gpuSecondaryControlBase+7, tc.hostPosition)
			if err := control.Upload(controlWords); err != nil {
				t.Fatalf("upload result parser control: %v", err)
			}

			recorder, err := device.NewRecorder()
			if err != nil {
				t.Fatalf("create result parser recorder: %v", err)
			}
			defer recorder.Abort()
			if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
				t.Fatalf("dispatch result parser: %v", err)
			}
			if err := recorder.Barrier(result); err != nil {
				t.Fatalf("synchronize result parser: %v", err)
			}
			output := make([]byte, gpuPrimaryResultWords*4)
			base := 0
			if tc.secondary {
				base = gpuPrimaryResultSecondaryBase
			}
			if err := recorder.Download(result, uint64(base*4), output); err != nil {
				t.Fatalf("download result parser output: %v", err)
			}
			if err := recorder.SubmitAndWait(); err != nil {
				t.Fatalf("run result parser: %v", err)
			}

			word := func(index int) uint32 {
				return binary.LittleEndian.Uint32(output[index*4:])
			}
			if word(gpuPrimaryResultPayloadStatus) != gpuPrimaryPayloadOK ||
				word(gpuPrimaryResultNetBits) != uint32(len(message)) ||
				word(gpuPrimaryResultDockedPosition) != 8>>tc.dockPosition {
				t.Fatalf("packed stream status/bits/dock = (%d, %d, %#x)",
					word(gpuPrimaryResultPayloadStatus), word(gpuPrimaryResultNetBits),
					word(gpuPrimaryResultDockedPosition))
			}
			descriptor := gpuPrimaryResultDescriptor + int(tc.dockPosition)*5
			if word(descriptor) != 1 || word(descriptor+1) != tc.wantVersionX ||
				word(descriptor+2) != tc.wantVersionY || word(descriptor+3) != 3 ||
				word(descriptor+4) != 6 {
				t.Fatalf("packed descriptor = %v", []uint32{
					word(descriptor), word(descriptor + 1), word(descriptor + 2),
					word(descriptor + 3), word(descriptor + 4),
				})
			}
		})
	}
}
