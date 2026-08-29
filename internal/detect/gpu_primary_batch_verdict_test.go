//go:build !js

package detect

import "testing"

// TestWeighedEveryPassCoversTheRetryGraph pins the verdict that lets a caller
// drop the current family from a level's own locate. It is the only thing
// standing between the resident batch and silently discarding the average,
// pitch, descreen and print retries, so every way of covering less than the
// whole graph has to read as unweighed.
func TestWeighedEveryPassCoversTheRetryGraph(t *testing.T) {
	const every = uint32(gpuFinderDiagnosticPassSet)
	cases := []struct {
		name  string
		state gpuPrimaryBatchState
		want  bool
	}{
		{"every pass admitted", gpuPrimaryBatchState{Admitted: every}, true},
		{
			"early consistent suppression",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1},
			true,
		},
		{
			"partial admission without consistency",
			gpuPrimaryBatchState{Admitted: every >> 1},
			false,
		},
		{"first pass alone", gpuPrimaryBatchState{Admitted: 1}, false},
		{"nothing admitted", gpuPrimaryBatchState{}, false},
		{
			"decline outranks a complete graph",
			gpuPrimaryBatchState{Admitted: every, Decline: gpuFinderDeclineFoldDropped},
			false,
		},
		{
			"decline outranks consistency",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1, Decline: gpuFinderDeclineAssemblyInvalid},
			false,
		},
		{
			"unsupported slots leave the locate work",
			gpuPrimaryBatchState{Admitted: every, Unsupported: 1},
			false,
		},
		{
			"unsupported slots outrank consistency",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1, Unsupported: 2},
			false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.state.weighedEveryPass(); got != tc.want {
				t.Fatalf("weighedEveryPass(%+v) = %v, want %v", tc.state, got, tc.want)
			}
		})
	}
}
