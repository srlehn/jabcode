package phaseprobe

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

// Stage is the device time one labelled part of a GPU batch took.
type Stage struct {
	Label    string
	Duration time.Duration
}

// Batch is one GPU submission split into its stages, in recording order. Err
// says why a batch recorded with stages reported none, as on a device without
// compute timestamps, so that a profile never mistakes it for one that did not
// run.
type Batch struct {
	Label  string
	Stages []Stage
	Err    error
}

type stageSink struct {
	mu      sync.Mutex
	batches []Batch
}

var stages atomic.Pointer[stageSink]

// EnableStages asks the GPU routes to time every stage of their batches on the
// device. It is separate from Enable because the timestamps lengthen the
// commands they measure: phase marks and transfer counts stay those of an
// ordinary read unless the stages are asked for as well. A recording made
// before the call carries no timestamps and reports nothing.
func EnableStages() {
	stages.Store(new(stageSink))
}

// DisableStages stops the collection and drops what it holds.
func DisableStages() { stages.Store(nil) }

// StagesEnabled reports whether batches are to be recorded with stage times.
func StagesEnabled() bool { return stages.Load() != nil }

// AddBatch records one completed submission. Labels must remain tab-free, as
// for Mark.
func AddBatch(batch Batch) {
	s := stages.Load()
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.batches = append(s.batches, batch)
}

// TakeBatches returns the submissions recorded since the last call, so a
// caller decoding frame after frame can tell whose they are.
func TakeBatches() []Batch {
	s := stages.Load()
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	batches := s.batches
	s.batches = nil
	return batches
}

// WriteStages writes batches one stage a line, numbered by submission because
// several can carry one label.
func WriteStages(w io.Writer, batches []Batch) {
	for index, batch := range batches {
		if batch.Err != nil {
			fmt.Fprintf(w, "STAGE_ERROR\t%d\t%s\t%v\n", index, batch.Label, batch.Err)
		}
		for _, stage := range batch.Stages {
			fmt.Fprintf(w, "STAGE\t%d\t%s\t%s\t%d\n",
				index, batch.Label, stage.Label, stage.Duration.Nanoseconds())
		}
	}
}
