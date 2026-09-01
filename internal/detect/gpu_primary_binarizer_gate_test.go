//go:build !js

package detect

import (
	"encoding/binary"
	"testing"

	"github.com/srlehn/vulki"
)

func TestGPUPrimaryBinarizerSuccessGatesWork(t *testing.T) {
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	t.Cleanup(func() {
		if err := kernels.Close(); err != nil {
			t.Errorf("close GPU kernel set: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close GPU device: %v", err)
		}
	})

	newBuffer := func(name string, size int) *vulki.Buffer {
		t.Helper()
		buffer, err := device.NewBuffer(uint64(size))
		if err != nil {
			t.Fatalf("allocate %s: %v", name, err)
		}
		t.Cleanup(func() {
			if err := buffer.Close(); err != nil {
				t.Errorf("close %s: %v", name, err)
			}
		})
		return buffer
	}
	binarizer := newBuffer("binarizer parameters", gpuBinarizerParamsSize)
	scan := newBuffer("scan parameters", gpuFinderScanParamsSize)
	chain := newBuffer("chain parameters", gpuFinderChainParamsSize)
	success := newBuffer("level success", 4)
	indirect := newBuffer("indirect dispatches", gpuPrimaryBinarizerIndirectBytes)

	params := make([]byte, gpuBinarizerParamsSize)
	binary.LittleEndian.PutUint32(params[0:], 85)
	binary.LittleEndian.PutUint32(params[4:], 85)
	binary.LittleEndian.PutUint32(params[gpuBinarizerScanCapacityOffset:], gpuFinderScanCapacity)
	binary.LittleEndian.PutUint32(params[gpuBinarizerScanChannelsOffset:], finderBatchScanChannels)
	if err := binarizer.Upload(params); err != nil {
		t.Fatalf("upload binarizer parameters: %v", err)
	}

	kernel, err := kernels.binarizerPrimaryControl()
	if err != nil {
		t.Fatalf("compile primary binarizer control: %v", err)
	}
	bindings, err := kernel.NewBindings(
		vulki.BindBuffer(0, binarizer),
		vulki.BindBuffer(1, scan),
		vulki.BindBuffer(2, chain),
		vulki.BindBuffer(3, success),
		vulki.BindBuffer(4, indirect),
	)
	if err != nil {
		t.Fatalf("bind primary binarizer control: %v", err)
	}
	t.Cleanup(func() {
		if err := bindings.Close(); err != nil {
			t.Errorf("close primary binarizer bindings: %v", err)
		}
	})

	run := func(value uint32) []byte {
		t.Helper()
		word := make([]byte, 4)
		binary.LittleEndian.PutUint32(word, value)
		if err := success.Upload(word); err != nil {
			t.Fatalf("upload success %d: %v", value, err)
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("create recorder: %v", err)
		}
		defer recorder.Abort()
		if err := recorder.Dispatch(
			kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1},
		); err != nil {
			t.Fatalf("dispatch primary binarizer control: %v", err)
		}
		if err := recorder.Barrier(indirect); err != nil {
			t.Fatalf("synchronize indirect dispatches: %v", err)
		}
		out := make([]byte, gpuPrimaryBinarizerIndirectBytes)
		if err := recorder.Download(indirect, 0, out); err != nil {
			t.Fatalf("download indirect dispatches: %v", err)
		}
		if err := recorder.SubmitAndWait(); err != nil {
			t.Fatalf("run primary binarizer control: %v", err)
		}
		return out
	}

	active := run(0)
	for _, offset := range []int{
		gpuPrimaryBinarizerIndirectCanvas,
		gpuPrimaryBinarizerIndirectBlocks,
		gpuPrimaryBinarizerIndirectPack,
		gpuPrimaryBinarizerIndirectScan,
		gpuPrimaryBinarizerIndirectChain,
		gpuPrimaryBinarizerIndirectBounds,
	} {
		if got := binary.LittleEndian.Uint32(active[offset:]); got == 0 {
			t.Errorf("active dispatch at byte %d has zero work", offset)
		}
	}

	stopped := run(1)
	for _, offset := range []int{
		gpuPrimaryBinarizerIndirectCanvas,
		gpuPrimaryBinarizerIndirectBlocks,
		gpuPrimaryBinarizerIndirectPack,
		gpuPrimaryBinarizerIndirectScan,
		gpuPrimaryBinarizerIndirectChain,
		gpuPrimaryBinarizerIndirectBounds,
	} {
		if got := binary.LittleEndian.Uint32(stopped[offset:]); got != 0 {
			t.Errorf("stopped dispatch at byte %d has %d workgroups", offset, got)
		}
	}
}
