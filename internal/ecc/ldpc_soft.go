package ecc

import (
	"math"
	"slices"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

const (
	// fullEvidence is the channel evidence of a fully reliable bit. The single
	// image path weighs its bits on this integer scale because the device does:
	// both routes then correct the same evidence the same way.
	fullEvidence = 1<<15 - 1
	// evidenceCap bounds every message. It leaves the sums of one column far
	// from overflow, and it is the evidence of a bit known by structure.
	evidenceCap = 1 << 24
	// softIterations is how often a block's messages go back and forth before
	// the correction gives up.
	softIterations = 25
)

// correctMinSum corrects one sub-block by min-sum decoding: each parity check
// tells each of its bits the sign that satisfies it, as strongly as the weakest
// of its other bits is believed, and each bit tells each of its checks what its
// channel and its other checks say. channel holds the block's signed evidence,
// positive for zero. The update only compares and adds, so the evidence needs
// no particular unit. On success block holds a codeword.
//
// ldpc_soft.wgsl runs the same update; a change to one is a change to both.
func correctMinSum[T int32 | float64](channel []T, block []byte, idx *ldpcIndex, rank int) bool {
	bounded := func(v T) T { return max(-evidenceCap, min(evidenceCap, v)) }
	// The positions behind the observed ones are dependent parity: they are
	// zero by structure, not by observation.
	observed := len(block) - (len(idx.rowCols) - rank)
	clear(block[observed:])
	messages := make([]T, idx.rowOff[len(idx.rowCols)])
	for row, columns := range idx.rowCols {
		for slot, c := range columns {
			messages[int(idx.rowOff[row])+slot] = evidenceCap
			if int(c) < observed {
				messages[int(idx.rowOff[row])+slot] = channel[c]
			}
		}
	}
	for range softIterations {
		for row := range idx.rowCols {
			check := messages[idx.rowOff[row]:idx.rowOff[row+1]]
			odd, weakest, second := false, T(evidenceCap), T(evidenceCap)
			for _, m := range check {
				odd = odd != (m < 0)
				if m = max(m, -m); m < weakest {
					weakest, second = m, weakest
				} else if m < second {
					second = m
				}
			}
			for slot, m := range check {
				others := weakest
				if max(m, -m) == weakest {
					others = second
				}
				if odd != (m < 0) {
					others = -others
				}
				check[slot] = others
			}
		}
		for c, rows := range idx.colRows {
			slots := idx.colSlots[c]
			if c >= observed {
				for i, row := range rows {
					messages[idx.rowOff[row]+slots[i]] = evidenceCap
				}
				continue
			}
			belief := channel[c]
			for i, row := range rows {
				belief = bounded(belief + messages[idx.rowOff[row]+slots[i]])
			}
			block[c] = 0
			if belief < 0 {
				block[c] = 1
			}
			for i, row := range rows {
				m := &messages[idx.rowOff[row]+slots[i]]
				*m = bounded(belief - *m)
			}
		}
		if !slices.ContainsFunc(idx.rowCols[:rank], func(columns []int32) bool {
			parity := byte(0)
			for _, c := range columns {
				parity ^= block[c]
			}
			return parity != 0
		}) {
			return true
		}
	}
	return false
}

// decodeLDPCEvidence corrects every sub-block of hard that hard correction
// cannot repair from the signed evidence in channel, and gathers the message
// bits at the front of hard. Min-sum does not read every block that hard
// correction does, so the device too keeps the blocks that one repaired. ok is
// false when a block stays uncorrected, or has no evidence at all: every parity
// check accepts the all-zero word.
func decodeLDPCEvidence[T int32 | float64](channel []T, hard []byte, wc, wr int, variant wire.Variant) (dec []byte, ok bool) {
	// Ports decodeLDPC in ldpc.c, with min-sum in place of its sum-product.
	layout := HardBlockSplit(len(hard), wc, wr)
	if layout.Blocks == 0 {
		return nil, false
	}
	for it := range layout.Blocks {
		length, net := layout.GrossSub, layout.NetSub
		if it == layout.trailingBlocks {
			length = layout.TrailingGrossSub()
			net = length * (wr - wc) / wr
		}
		A, rank, idx := systematicParityCheckIndexedVariant(layout.WC, wr, length, variant)
		start := it * layout.GrossSub
		block, evidence := hard[start:start+length], channel[start:start+length]
		if !correctHard(block, A, idx, rank, true) &&
			(!slices.ContainsFunc(evidence, func(v T) bool { return v != 0 }) ||
				!correctMinSum(evidence, block, idx, rank)) {
			return nil, false
		}
		copy(hard[it*layout.NetSub:], block[rank:rank+net])
	}
	return hard[:layout.Pn], true
}

// DecodeLDPCSoft runs soft-decision decoding of a gross codeword: hard holds
// the initial hard bit decisions (one bit per byte) and rel how reliable each
// of them is, from 0 for undecided to 1. It returns the recovered net message
// (written to the front of hard) and whether every sub-block satisfied its
// parity checks afterwards. rel and hard must share the gross length; hard is
// modified in place.
//
// The data path calls this only after hard-decision decoding gives up, so a
// clean capture never reaches it.
func DecodeLDPCSoft(rel []float64, hard []byte, wc, wr int) (dec []byte, ok bool) {
	return DecodeLDPCSoftVariant(rel, hard, wc, wr, wire.ISO23634)
}

// DecodeLDPCSoftVariant is DecodeLDPCSoft under the selected wire-format
// variant.
func DecodeLDPCSoftVariant(rel []float64, hard []byte, wc, wr int, variant wire.Variant) (dec []byte, ok bool) {
	if len(rel) != len(hard) {
		return nil, false
	}
	channel := make([]int32, len(rel))
	for i, r := range rel {
		channel[i] = int32(math.RoundToEven(max(0, min(1, r)) * fullEvidence))
		if hard[i] != 0 {
			channel[i] = -channel[i]
		}
	}
	return decodeLDPCEvidence(channel, hard, wc, wr, variant)
}

// DecodeLDPCSigned decodes a gross codeword from additive signed channel
// evidence, positive for bit zero and negative for bit one, in any unit that
// keeps it well below evidenceCap. The input is retained evidence and is never
// modified; hard decisions and all decoder work buffers are private copies.
func DecodeLDPCSigned(llr []float64, wc, wr int) (dec []byte, ok bool) {
	if len(llr) == 0 || wc < spec.MinColWeight || wc >= wr || wr > spec.MaxRowWeight || len(llr)%wr != 0 {
		return nil, false
	}
	hard := make([]byte, len(llr))
	for i, v := range llr {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, false
		}
		if v < 0 {
			hard[i] = 1
		}
	}
	return decodeLDPCEvidence(llr, hard, wc, wr, wire.ISO23634)
}
