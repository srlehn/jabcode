package ecc

import (
	"math/rand"
	"slices"
	"testing"
)

// The iterative decoders were rewritten from dense (row x column) matrix
// probing to edge-adjacency walks. These tests pin the equivalence: the dense
// bodies below are verbatim copies of the pre-rewrite implementations, and
// both variants must produce bit-identical outputs across code families
// (Gallager data codes, metadata codes, sub-36-bit tie-break codes), across
// error patterns (garbage, all-zero, near-valid with few flips), including
// the non-converging paths.

// denseDecodeMessage is the pre-rewrite decodeMessage.
func denseDecodeMessage(data []byte, matrix *bitMatrix, length, height, maxIter, startPos int) {
	maxVal := make([]int, length)
	var prevIndex []int

	for range maxIter {
		for j := range height {
			ones := 0
			for i := range length {
				if matrix.get(j, i) && data[startPos+i]&1 == 1 {
					ones++
				}
			}
			if ones%2 == 1 {
				for k := range length {
					if matrix.get(j, k) {
						maxVal[k]++
					}
				}
			}
		}

		best := 0
		var candidates []int
		for j := range length {
			used := slices.Contains(prevIndex, j)
			if maxVal[j] >= best && !used {
				if maxVal[j] != best {
					candidates = candidates[:0]
				}
				best = maxVal[j]
				candidates = append(candidates, j)
			}
			maxVal[j] = 0
		}

		if best == 0 {
			break
		}
		prevIndex = prevIndex[:0]
		if length < 36 {
			idx := candidates[0]
			prevIndex = append(prevIndex, idx)
			data[startPos+idx] ^= 1
		} else {
			for _, idx := range candidates {
				prevIndex = append(prevIndex, idx)
				data[startPos+idx] ^= 1
			}
		}
	}
}

// equivCode names one (wc, wr, capacity) family under test.
type equivCode struct {
	name             string
	wc, wr, capacity int
}

var equivCodes = []equivCode{
	{"short-metadata", 2, 0, 24}, // length < 36: single-flip tie-break branch
	{"metadata", 3, 0, 60},
	{"data-small", 6, 7, 700},
	{"data-large", 6, 7, 2100},
}

// equivVectors yields deterministic test vectors per code: garbage, all-zero
// (valid codeword of any linear code), and all-zero with 1..8 flips.
func equivVectors(rng *rand.Rand, capacity int) [][]byte {
	var out [][]byte
	garbage := make([]byte, capacity)
	for i := range garbage {
		garbage[i] = byte(rng.Intn(2))
	}
	out = append(out, garbage)
	out = append(out, make([]byte, capacity))
	for _, flips := range []int{1, 3, 8} {
		v := make([]byte, capacity)
		for range flips {
			v[rng.Intn(capacity)] = 1
		}
		out = append(out, v)
	}
	return out
}

func TestDecodeMessageSparseEquivalence(t *testing.T) {
	for _, c := range equivCodes {
		rng := rand.New(rand.NewSource(1))
		A, rank, idx := systematicParityCheckIndexed(c.wc, c.wr, c.capacity)
		for vi, vec := range equivVectors(rng, c.capacity) {
			const maxIter = 25
			dense := slices.Clone(vec)
			sparse := slices.Clone(vec)
			denseDecodeMessage(dense, A, c.capacity, rank, maxIter, 0)
			decodeMessage(sparse, idx, c.capacity, rank, maxIter, 0)
			if !slices.Equal(dense, sparse) {
				t.Errorf("%s vector %d: hard decode diverges", c.name, vi)
			}
		}
	}
}
