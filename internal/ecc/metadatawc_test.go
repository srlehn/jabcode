package ecc

import "testing"

// TestMetadataWeightBoundary pins ISO/IEC 23634 Annex C step 1: the metadata
// LDPC column weight is 2 for a metadata length shorter than 36 bits and 3 from
// 36 up. No metadata part any supported format produces reaches 36 - ISO Part II
// is 19 net and the longest, BSI Part III, is 30 - so this boundary is only
// reachable from here, which is exactly why it is worth pinning: nothing else
// would notice it drifting back to the wrong side.
func TestMetadataWeightBoundary(t *testing.T) {
	for _, tc := range []struct {
		net int
		wc  int
	}{
		{19, 2}, // ISO Part II, the longest metadata part in practice
		{30, 2}, // BSI Part III at its maximum
		{35, 2},
		{36, 3}, // the boundary itself: "shorter than 36" ends here
		{37, 3},
	} {
		// The metadata code doubles its input, so a net length of n arrives as
		// a gross codeword of 2n and wr is zero.
		if got := HardBlockSplit(2*tc.net, 4, 0); got.WC != tc.wc || got.Pn != tc.net {
			t.Errorf("net %d: WC = %d, Pn = %d; want WC %d, Pn %d",
				tc.net, got.WC, got.Pn, tc.wc, tc.net)
		}
		// The hard and soft decoders share one helper precisely so they cannot
		// end up on opposite sides of this boundary; pin the helper too.
		if got := metadataColumnWeight(tc.net); got != tc.wc {
			t.Errorf("net %d: metadataColumnWeight = %d, want %d", tc.net, got, tc.wc)
		}
	}
}
