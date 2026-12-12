//go:build !js

package detect

import (
	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
)

// recordGPUUpdate keeps command-buffer updates in the transfer census. Vulkan
// embeds their bytes in the host-built command stream and copies them into the
// device buffer during execution, so omitting them would make a one-upload
// route claim describe the API spelling rather than the traffic.
func recordGPUUpdate(
	recorder *vulki.Recorder,
	label string,
	buffer *vulki.Buffer,
	offset uint64,
	data []byte,
) error {
	phaseprobe.Count(label, len(data))
	return recorder.Update(buffer, offset, data)
}

// submitAndWait runs a one-shot recording to completion, which is how every
// stage here waits for the device before reading its results.
func submitAndWait(recorder *vulki.Recorder) error {
	return submitAndWaitStages(recorder, "one-shot")
}

// submitAndWaitStages is submitAndWait for a recording that may carry stage
// times, published under the given batch label.
func submitAndWaitStages(recorder *vulki.Recorder, format string, args ...any) error {
	recording, err := recorder.Seal()
	if err != nil {
		return err
	}
	defer recording.Close()
	submission, err := recording.Submit()
	if err != nil {
		return err
	}
	if err := submission.Wait(); err != nil {
		return err
	}
	publishGPUStages(submission, recording, format, args...)
	return nil
}
