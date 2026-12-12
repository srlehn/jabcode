package phaseprobe

import (
	"bytes"
	"errors"
	"testing"
	"time"
)

func TestStagesStaySeparateFromPhases(t *testing.T) {
	Disable()
	DisableStages()
	t.Cleanup(Disable)
	t.Cleanup(DisableStages)

	Enable()
	if StagesEnabled() {
		t.Fatal("phase timing switched stage times on")
	}
	AddBatch(Batch{Label: "ignored"})
	if got := TakeBatches(); got != nil {
		t.Fatalf("stages off kept %+v", got)
	}
	Disable()

	EnableStages()
	AddBatch(Batch{Label: "first", Stages: []Stage{
		{Label: "binarize", Duration: 3 * time.Microsecond},
		{Label: "pass0", Duration: 5 * time.Nanosecond},
	}})
	AddBatch(Batch{Label: "second", Err: errors.New("no timestamps")})
	var out bytes.Buffer
	WriteStages(&out, TakeBatches())
	want := "STAGE\t0\tfirst\tbinarize\t3000\n" +
		"STAGE\t0\tfirst\tpass0\t5\n" +
		"STAGE_ERROR\t1\tsecond\tno timestamps\n"
	if out.String() != want {
		t.Fatalf("stages = %q, want %q", out.String(), want)
	}
	if got := TakeBatches(); len(got) != 0 {
		t.Fatalf("a batch was handed out twice: %+v", got)
	}
}
