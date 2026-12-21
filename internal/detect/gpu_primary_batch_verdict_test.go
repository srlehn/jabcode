//go:build !js

package detect

import "testing"

// TestWeighedEveryPassCoversTheRetryGraph pins the verdict that lets a caller
// drop the current family from a level's own locate. It is the only thing
// standing between the resident batch and silently discarding the average,
// pitch, descreen and print retries, so every way of covering less than the
// whole graph has to read as unweighed.
func TestWeighedEveryPassCoversTheRetryGraph(t *testing.T) {
	testWeighed(t, gpuFinderDiagnosticPassSet, []weighedCase{
		{
			"partial admission without consistency",
			gpuPrimaryBatchState{Admitted: gpuFinderDiagnosticPassSet >> 1},
			false,
		},
		{"first pass alone", gpuPrimaryBatchState{Admitted: 1}, false},
	})
}

// TestWeighedRawPassCoversAStreamReplay pins the same verdict for a stream's
// replay, which runs the raw pass alone: that pass is its whole graph, unless
// the row consensus settled it before the turned scans ran.
func TestWeighedRawPassCoversAStreamReplay(t *testing.T) {
	testWeighed(t, gpuFinderRawPass, []weighedCase{
		{
			"a row repair stops the turned scans",
			gpuPrimaryBatchState{Consistent: true, RowRepaired: true, Admitted: gpuFinderRawPass},
			false,
		},
	})
}

type weighedCase struct {
	name  string
	state gpuPrimaryBatchState
	want  bool
}

// testWeighed checks the cases every pass set shares, and extra, against
// passes.
func testWeighed(t *testing.T, passes uint32, extra []weighedCase) {
	t.Helper()
	cases := append([]weighedCase{
		{"every asked pass admitted", gpuPrimaryBatchState{Admitted: passes}, true},
		{
			"early consistent suppression",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1},
			true,
		},
		{"nothing admitted", gpuPrimaryBatchState{}, false},
		{
			"decline outranks a complete graph",
			gpuPrimaryBatchState{Admitted: passes, Decline: gpuFinderDeclineFoldDropped},
			false,
		},
		{
			"decline outranks consistency",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1, Decline: gpuFinderDeclineAssemblyInvalid},
			false,
		},
		{
			"unsupported slots leave the locate work",
			gpuPrimaryBatchState{Admitted: passes, Unsupported: 1},
			false,
		},
		{
			"unsupported slots outrank consistency",
			gpuPrimaryBatchState{Consistent: true, Admitted: 1, Unsupported: 2},
			false,
		},
	}, extra...)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.state.weighed(passes); got != tc.want {
				t.Fatalf("weighed(%+v, %#x) = %v, want %v", tc.state, passes, got, tc.want)
			}
		})
	}
}
