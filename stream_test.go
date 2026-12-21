package jabcode

import (
	"bytes"
	"errors"
	"testing"

	"github.com/srlehn/jabcode/internal/detect"
)

func TestStreamDecodeRoute(t *testing.T) {
	wasDisabled := detect.GPURoutesDisabled()
	detect.SetGPURoutesDisabled(true)
	t.Cleanup(func() { detect.SetGPURoutesDisabled(wasDisabled) })
	payload := []byte("stream route selection")
	img, err := NewEncoder(WithModuleSize(8)).Encode(payload)
	if err != nil {
		t.Fatal(err)
	}
	var stream Stream
	checkCPURead := func() {
		t.Helper()
		msg, err := stream.DecodeMessage(img)
		if err != nil || !bytes.Equal(msg.Data, payload) || stream.LastReadOnGPU() {
			t.Fatalf("host read got %q, %v, on GPU %t", msg.Data, err, stream.LastReadOnGPU())
		}
	}
	checkCPURead()
	if err := stream.SetDecodeRoute(DecodeGPU); err != nil {
		t.Fatal(err)
	}
	if err := stream.SetDecodeRoute(DecodeRoute(255)); err == nil {
		t.Fatal("invalid route accepted")
	}
	stream.Reset()
	if _, err := stream.DecodeMessage(img); !errors.Is(err, ErrGPUUnavailable) {
		t.Fatalf("forced GPU on a host-readable frame returned %v", err)
	}
	if err := stream.SetDecodeRoute(DecodeCPU); err != nil {
		t.Fatal(err)
	}
	detect.SetGPURoutesDisabled(false)
	checkCPURead()
}
