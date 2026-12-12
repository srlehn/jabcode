//go:build !js

package detect

import (
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
)

// gpuStageTimer splits a recording into consecutive stages timed on the device.
// A nil timer, which is what an ordinary read gets, records nothing: the
// command stream is then the same as without the timer, barriers included.
//
// A recording holds at most vulki.MaxTimestampSpans stages, so only the first
// geometry of a batch is split into the parts of its payload chain.
type gpuStageTimer struct {
	recorder *vulki.Recorder
	open     string
}

// newGPUStageTimer returns nil unless stage times were asked for.
func newGPUStageTimer(recorder *vulki.Recorder) *gpuStageTimer {
	if !phaseprobe.StagesEnabled() {
		return nil
	}
	return &gpuStageTimer{recorder: recorder}
}

// startf ends the running stage and starts the named one.
func (timer *gpuStageTimer) startf(format string, args ...any) error {
	if timer == nil {
		return nil
	}
	if err := timer.end(); err != nil {
		return err
	}
	label := fmt.Sprintf(format, args...)
	if err := timer.recorder.TimestampBegin(label); err != nil {
		return fmt.Errorf("jabcode: start GPU stage %s: %w", label, err)
	}
	timer.open = label
	return nil
}

// startGeometry starts one finder geometry of a family's chain. A split one
// goes on into stages of its own, so its first stage is the sampling alone
// where an unsplit one is the whole read.
func (timer *gpuStageTimer) startGeometry(family string, geometry int, split bool) error {
	if split {
		return timer.startf("%s%d.sample", family, geometry)
	}
	return timer.startf("%s%d.read", family, geometry)
}

// end closes the running stage. A recording cannot be sealed while one runs.
func (timer *gpuStageTimer) end() error {
	if timer == nil || timer.open == "" {
		return nil
	}
	label := timer.open
	timer.open = ""
	if err := timer.recorder.TimestampEnd(label); err != nil {
		return fmt.Errorf("jabcode: end GPU stage %s: %w", label, err)
	}
	return nil
}

// gpuStageStart starts a stage within a chain that several callers record. The
// caller supplies it, since it decides whether the chain is split at all.
type gpuStageStart func(label string) error

// gpuUnsplit leaves a chain inside the stage its caller has running.
func gpuUnsplit(string) error { return nil }

// within starts stages under a prefix.
func (timer *gpuStageTimer) within(format string, args ...any) gpuStageStart {
	if timer == nil {
		return gpuUnsplit
	}
	prefix := fmt.Sprintf(format, args...)
	return func(label string) error { return timer.startf("%s.%s", prefix, label) }
}

// publishGPUStages hands a completed submission's stage times to the probe. A
// failure to read them goes there too and never into the decode's result.
func publishGPUStages(
	submission *vulki.Submission, recording *vulki.Recording, format string, args ...any,
) {
	if !phaseprobe.StagesEnabled() {
		return
	}
	spans, err := submission.Timestamps(recording)
	if len(spans) == 0 && err == nil {
		return
	}
	batch := phaseprobe.Batch{Label: fmt.Sprintf(format, args...), Err: err}
	for _, span := range spans {
		batch.Stages = append(batch.Stages, phaseprobe.Stage{Label: span.Label, Duration: span.Duration})
	}
	phaseprobe.AddBatch(batch)
}
