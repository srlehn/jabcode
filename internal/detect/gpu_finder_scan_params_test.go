//go:build !js

package detect

import (
	"regexp"
	"strings"
	"testing"
)

// TestFinderScanParamsOffsetsMatchTheShader holds Go's packed writes to the
// struct they land in.
//
// SPIR-V validation proves the shader compiles, not that the host writes word 14
// where the shader reads region_stride. Getting that wrong is a silently wrong
// region rather than an error, which is how the uniform array-stride bug behaved
// before it was found.
func TestFinderScanParamsOffsetsMatchTheShader(t *testing.T) {
	fields := finderScanParamsFields(t)
	want := []string{
		"width", "height", "channel_mask", "line_length",
		"dx", "dy", "nx", "ny", "q_lo", "q_step", "line_count",
		"run_capacity", "plane_words", "flags",
		"region_stride",
		"channel_region_0", "channel_region_1", "channel_region_2",
		"direction_degrees",
	}
	if len(fields) != len(want) {
		t.Fatalf("Params has %d scalars, the host writes %d", len(fields), len(want))
	}
	for index, name := range want {
		if fields[index] != name {
			t.Errorf("word %d is %s in the shader, %s on the host", index, fields[index], name)
		}
	}
	if got := finderScanParamsWords; got != len(fields) {
		t.Errorf("finderScanParamsWords = %d, the shader declares %d", got, len(fields))
	}
	// The words the two scan controls and the host writer all have to agree on.
	for _, at := range []struct {
		word int
		name string
	}{
		{14, "region_stride"},
		{15, "channel_region_0"},
		{18, "direction_degrees"},
	} {
		if fields[at.word] != at.name {
			t.Errorf("word %d is %s, want %s", at.word, fields[at.word], at.name)
		}
	}
}

// finderScanParamsFields reads the Params struct's scalar names in order. An
// array member would break the packed correspondence this test exists to hold,
// so one fails the read rather than being counted as a word.
func finderScanParamsFields(t *testing.T) []string {
	t.Helper()
	start := strings.Index(finderScanParamsWGSL, "struct Params {")
	if start < 0 {
		t.Fatal("the scan parameter struct is absent")
	}
	body := finderScanParamsWGSL[start:]
	body = body[:strings.Index(body, "\n}")]
	member := regexp.MustCompile(`(?m)^\s{4}(\w+):\s*([\w<>, ]+),`)
	var fields []string
	for _, found := range member.FindAllStringSubmatch(body, -1) {
		if strings.Contains(found[2], "array") {
			t.Fatalf("Params member %s is an array; uniform stride would break the offsets", found[1])
		}
		fields = append(fields, found[1])
	}
	return fields
}
