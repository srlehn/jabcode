//go:build !js

package detect

import (
	"encoding/binary"
	"testing"

	"github.com/srlehn/vulki"
)

// TestRetryControlAdmitsOnTheActiveFamilysGate runs the retry control on the
// device over synthetic decisions and gates, because the rule it carries is one
// no source reading can confirm: that the gate the kernel consults is the live
// family's own and the demand it prepares on is both families'.
//
// Preparation is shared, so a pass either family still wants has to be prepared
// for both. Admission is not shared: a family whose own decision had already
// stopped its traversal did not weigh the pass, and crediting it would make its
// coverage verdict claim a graph it never ran - which is what lets a caller
// drop that family from the level's own locate.
func TestRetryControlAdmitsOnTheActiveFamilysGate(t *testing.T) {
	const settledPass = 3
	cases := []struct {
		name string
		// The live family's decision, and the parked other family's.
		live, other  gpuPrimaryBatchState
		gate         uint32
		wantPrepared bool
		wantAdmitted bool
	}{
		{
			name:         "both families still looking",
			gate:         1,
			wantPrepared: true,
			wantAdmitted: true,
		},
		{
			// The defect this replaces: the live family had settled, and the
			// shared demand ran it through the pass anyway and credited it.
			name:         "the live family settled while the other looks on",
			live:         gpuPrimaryBatchState{Have: true},
			gate:         0,
			wantPrepared: true,
			wantAdmitted: false,
		},
		{
			name:         "the other family settled and this one looks on",
			other:        gpuPrimaryBatchState{Have: true},
			gate:         1,
			wantPrepared: true,
			wantAdmitted: true,
		},
		{
			name:         "both families settled",
			live:         gpuPrimaryBatchState{Have: true},
			other:        gpuPrimaryBatchState{Have: true},
			gate:         0,
			wantPrepared: false,
			wantAdmitted: false,
		},
		{
			// Neither family asks, so nothing is prepared and neither is
			// credited. A decline is not weighed in any case, but the pass has
			// genuinely not been run for anyone here.
			name:         "a declined family asks for nothing",
			live:         gpuPrimaryBatchState{Decline: gpuFinderDeclineFoldDropped},
			other:        gpuPrimaryBatchState{Have: true},
			gate:         1,
			wantPrepared: false,
			wantAdmitted: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			harness := newRetryControlHarness(t)
			harness.setDecision(t, harness.decision, tc.live, settledPass)
			harness.setDecision(t, harness.other, tc.other, 0)
			harness.setGate(t, tc.gate)
			harness.run(t, gpuFinderRetryStageSelectAverage)
			if got := harness.demanded(t); got != tc.wantPrepared {
				t.Errorf("preparation demanded = %v, want %v", got, tc.wantPrepared)
			}
			harness.run(t, gpuFinderRetryStageCapturePassResult)
			admitted := harness.decisionWord(t, gpuFinderDecisionDiagnostic)&
				(1<<(gpuFinderDiagnosticAdmittedShift+settledPass)) != 0
			if admitted != tc.wantAdmitted {
				t.Errorf("pass %d admitted = %v, want %v",
					settledPass, admitted, tc.wantAdmitted)
			}
		})
	}
}

type retryControlHarness struct {
	device                            *vulki.Device
	kernels                           *gpuDecodeKernels
	bindings                          *vulki.BindingSet
	kernel                            *vulki.Kernel
	selection, fold                   *vulki.Buffer
	decision, other                   *vulki.Buffer
	binarizer, scan, chain            *vulki.Buffer
	control, gate                     *vulki.Buffer
	scanParamsWords, chainParamsWords int
}

func newRetryControlHarness(t *testing.T) *retryControlHarness {
	t.Helper()
	device, err := vulki.Open()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	kernels := newGPUDecodeKernels(device)
	h := &retryControlHarness{device: device, kernels: kernels}
	t.Cleanup(func() {
		if h.bindings != nil {
			if err := h.bindings.Close(); err != nil {
				t.Errorf("close retry control bindings: %v", err)
			}
		}
		for _, buffer := range []*vulki.Buffer{
			h.selection, h.fold, h.decision, h.other,
			h.binarizer, h.scan, h.chain, h.control, h.gate,
		} {
			if buffer != nil {
				if err := buffer.Close(); err != nil {
					t.Errorf("close retry control buffer: %v", err)
				}
			}
		}
		if err := kernels.Close(); err != nil {
			t.Errorf("close kernels: %v", err)
		}
		if err := device.Close(); err != nil {
			t.Errorf("close device: %v", err)
		}
	})
	newBuffer := func(words int) *vulki.Buffer {
		buffer, err := device.NewBuffer(uint64(words * 4))
		if err != nil {
			t.Fatalf("allocate retry control buffer: %v", err)
		}
		return buffer
	}
	h.selection = newBuffer(gpuFinderDecisionWords)
	h.fold = newBuffer(gpuFinderFoldRecordWords)
	h.decision = newBuffer(gpuFinderDecisionWords)
	h.other = newBuffer(gpuFinderDecisionWords)
	h.binarizer = newBuffer(gpuBinarizerParamsSize / 4)
	h.scan = newBuffer(gpuFinderScanParamsSize / 4)
	h.chain = newBuffer(gpuFinderChainParamsSize / 4)
	h.control = newBuffer(gpuFinderRetryControlWords)
	h.gate = newBuffer(gpuFinderDecisionIndirectWords)
	h.kernel, err = kernels.finderRetryControl()
	if err != nil {
		t.Fatalf("compile retry control: %v", err)
	}
	h.bindings, err = h.kernel.NewBindings(
		vulki.BindBuffer(0, h.selection),
		vulki.BindBuffer(1, h.fold),
		vulki.BindBuffer(2, h.decision),
		vulki.BindBuffer(3, h.binarizer),
		vulki.BindBuffer(4, h.scan),
		vulki.BindBuffer(5, h.chain),
		vulki.BindBuffer(6, h.control),
		vulki.BindBuffer(7, h.gate),
		vulki.BindBuffer(8, h.other),
	)
	if err != nil {
		t.Fatalf("bind retry control: %v", err)
	}
	params, _, _ := gpuResidentBinarizerParams(64, 64, nil, false, 1)
	if err := h.binarizer.Upload(params[:]); err != nil {
		t.Fatalf("upload binarizer parameters: %v", err)
	}
	return h
}

func (h *retryControlHarness) setDecision(
	t *testing.T, buffer *vulki.Buffer, state gpuPrimaryBatchState, pass uint32,
) {
	t.Helper()
	words := make([]byte, gpuFinderDecisionWords*4)
	put := func(index int, value uint32) {
		binary.LittleEndian.PutUint32(words[index*4:], value)
	}
	if state.Have {
		put(gpuFinderDecisionHave, 1)
	}
	put(gpuFinderDecisionDeclined, state.Decline)
	put(gpuFinderDecisionPassInput, pass)
	if err := buffer.Upload(words); err != nil {
		t.Fatalf("upload decision: %v", err)
	}
}

func (h *retryControlHarness) setGate(t *testing.T, open uint32) {
	t.Helper()
	words := make([]byte, gpuFinderDecisionIndirectWords*4)
	for word := range gpuFinderDecisionIndirectWords {
		binary.LittleEndian.PutUint32(words[word*4:], open)
	}
	if err := h.gate.Upload(words); err != nil {
		t.Fatalf("upload gate: %v", err)
	}
}

func (h *retryControlHarness) run(t *testing.T, stage uint32) {
	t.Helper()
	recorder, err := h.device.NewRecorder()
	if err != nil {
		t.Fatalf("create recorder: %v", err)
	}
	defer recorder.Abort()
	if err := recorder.Fill(h.control, gpuFinderRetryControlStage, 4, stage); err != nil {
		t.Fatalf("select retry-control stage: %v", err)
	}
	if err := recorder.Barrier(h.control); err != nil {
		t.Fatalf("synchronize retry-control stage: %v", err)
	}
	if err := recorder.Dispatch(
		h.kernel, h.bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		t.Fatalf("dispatch retry control: %v", err)
	}
	if err := recorder.Barrier(h.binarizer, h.decision, h.gate); err != nil {
		t.Fatalf("synchronize retry control: %v", err)
	}
	if err := recorder.SubmitAndWait(); err != nil {
		t.Fatalf("run retry control: %v", err)
	}
}

func (h *retryControlHarness) demanded(t *testing.T) bool {
	t.Helper()
	out := make([]byte, gpuBinarizerParamsSize)
	h.download(t, h.binarizer, out)
	return binary.LittleEndian.Uint32(out[gpuBinarizerRetryDemandedOffset:]) != 0
}

func (h *retryControlHarness) decisionWord(t *testing.T, index int) uint32 {
	t.Helper()
	out := make([]byte, gpuFinderDecisionWords*4)
	h.download(t, h.decision, out)
	return binary.LittleEndian.Uint32(out[index*4:])
}

func (h *retryControlHarness) download(t *testing.T, buffer *vulki.Buffer, out []byte) {
	t.Helper()
	recorder, err := h.device.NewRecorder()
	if err != nil {
		t.Fatalf("create download recorder: %v", err)
	}
	defer recorder.Abort()
	if err := recorder.Download(buffer, 0, out); err != nil {
		t.Fatalf("record download: %v", err)
	}
	if err := recorder.SubmitAndWait(); err != nil {
		t.Fatalf("download: %v", err)
	}
}
