package ecc

import (
	"iter"
	"math"
	"math/bits"
	"slices"

	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// LDPC error-correction seeds (ldpc.h).
const (
	ldpcMetadataSeed = 38545
	ldpcMessageSeed  = 785465
)

// ceilF32 returns ceil(x) as an int. The argument is computed in float32 so the
// rounding matches the reference's jab_float (float) arithmetic.
func ceilF32(x float32) int { return int(math.Ceil(float64(x))) }

// parityCheckRows returns the number of parity-check rows for a code of the
// given width and column/row weights (the nb_pcb quantity in ldpc.c).
func parityCheckRows(wc, wr, capacity int) int {
	if wr < 4 {
		return capacity / 2
	}
	return capacity / wr * wc
}

// messageMatrix builds the LDPC parity-check matrix for message data using
// Gallager's construction: a block of consecutive-ones rows followed by wc-1
// pseudo-randomly column-permuted copies of it.
func messageMatrix(variant wire.Variant, wc, wr, capacity int) *bitMatrix {
	// Ports createMatrixA in ldpc.c.
	rows := parityCheckRows(wc, wr, capacity)
	blocks := capacity / wr // rows per consecutive-ones block
	A := newBitMatrix(rows, capacity)

	for i := range blocks {
		for j := range wr {
			A.set(i, i*wr+j)
		}
	}

	perm := newIdentityPerm(capacity)
	next, stop := iter.Pull(randomValues(variant, ldpcMessageSeed))
	defer stop()
	for i := 1; i < wc; i++ {
		dstBlock := i * blocks
		for j := range capacity {
			x, _ := next()
			pos := variantRandIndex(variant, x, capacity-j)
			for k := range blocks {
				if A.get(k, perm[pos]) {
					A.set(dstBlock+k, j)
				}
			}
			perm.swap(capacity-1-j, pos)
		}
	}
	return A
}

// metadataMatrix builds the LDPC parity-check matrix for metadata, used for the
// wr == 0 code rate.
func metadataMatrix(variant wire.Variant, wc, capacity int) *bitMatrix {
	// Ports createMetadataMatrixA in ldpc.c.
	rows := capacity / 2
	A := newBitMatrix(rows, capacity)

	perm := newIdentityPerm(capacity)
	next, stop := iter.Pull(randomValues(variant, ldpcMetadataSeed))
	defer stop()

	onesPerRow := int(float32(capacity*rows)/float32(wc)+3) / rows
	for i := range rows {
		for j := range onesPerRow {
			x, _ := next()
			pos := variantRandIndex(variant, x, capacity-j)
			A.set(i, perm[pos])
			perm.swap(capacity-1-j, pos)
		}
	}
	return A
}

// parityCheckMatrix selects the message or metadata builder (the wr>0 branch in
// the reference encoder/decoder).
func parityCheckMatrix(variant wire.Variant, wc, wr, capacity int) *bitMatrix {
	if wr > 0 {
		return messageMatrix(variant, wc, wr, capacity)
	}
	return metadataMatrix(variant, wc, capacity)
}

// perm is a column permutation used while building Gallager matrices.
type perm []int

func newIdentityPerm(n int) perm {
	p := make(perm, n)
	for i := range p {
		p[i] = i
	}
	return p
}

func (p perm) swap(i, j int) { p[i], p[j] = p[j], p[i] }

// gaussJordan reduces parity-check matrix A to systematic form over GF(2) and
// returns its rank. A is replaced in place by the rearranged systematic matrix.
// encode selects the encoder path (rearrange the reduced matrix) versus the
// decoder path (rearrange the original matrix); the distinction matters because
// the two callers need different but related systematic forms.
func (m *bitMatrix) gaussJordan(encode bool) int {
	// Ports GaussJordan in ldpc.c.
	pivots, reduced := m.pivotSweep()
	source := m
	if encode {
		source = reduced
	}
	return m.arrange(pivots, source)
}

// PivotNone marks a parity row the sweep found dependent on earlier rows. It is
// outside the column range any supported code can reach, so a transcript can
// carry it in the same field as a real pivot column.
const PivotNone = 0xFFFF

// pivotSweep runs the forward elimination and reports only what it discovered:
// the pivot column each row took, or PivotNone for a dependent row. Everything
// gaussJordan does afterwards is a function of that sequence, which is why it is
// separated - a precomputed sweep can drive arrange without repeating the
// elimination, and the two paths then share one resolution rather than two.
func (m *bitMatrix) pivotSweep() ([]uint16, *bitMatrix) {
	rows := m.rows
	reduced := m.clone()
	pivots := make([]uint16, rows)
	for i := range rows {
		pivot := reduced.firstSetCol(i)
		if pivot < 0 {
			pivots[i] = PivotNone
			continue
		}
		pivots[i] = uint16(pivot)
		for j := range rows {
			if j != i && reduced.get(j, pivot) {
				reduced.xorRow(j, i)
			}
		}
	}
	return pivots, reduced
}

// arrange resolves the column arrangement a sweep implies and rewrites m as the
// rearranged systematic form of source, returning the rank.
func (m *bitMatrix) arrange(pivots []uint16, source *bitMatrix) int {
	rows, cols := m.rows, m.cols

	arrangement := make([]int, cols)
	processed := make([]bool, cols)
	var zeroLines []int
	swaps := make([][2]int, 0, cols)

	// Replay the sweep's findings: a pivot claims its column, and pivots beyond
	// the parity-check region are recorded so their columns can be swapped into
	// place afterwards.
	for i := range rows {
		pivot := int(pivots[i])
		if pivot == PivotNone {
			zeroLines = append(zeroLines, i)
			continue
		}
		processed[pivot] = true
		arrangement[pivot] = i
		if pivot >= rows {
			swaps = append(swaps, [2]int{pivot, 0})
		}
	}
	rank := rows - len(zeroLines)

	// Move pivots that landed past the rank back into the identity region.
	relocated := 0
	for i := rank; i < rows; i++ {
		if arrangement[i] > 0 {
			for j := range rows {
				if !processed[j] {
					arrangement[j] = arrangement[i]
					processed[j] = true
					processed[i] = false
					swaps = append(swaps, [2]int{i, j})
					arrangement[i] = j
					relocated++
					break
				}
			}
		}
	}

	// Pair the out-of-region pivots recorded above with free columns.
	free := 0
	for c := 0; c < rows && free < len(swaps)-relocated; c++ {
		if !processed[c] {
			arrangement[c] = arrangement[swaps[free][0]]
			processed[c] = true
			swaps[free][1] = c
			free++
		}
	}

	// Assign the remaining columns to the zero (dependent) rows.
	z := 0
	for c := range rows {
		if !processed[c] {
			arrangement[c] = zeroLines[z]
			z++
		}
	}

	// Rearrange rows then apply the recorded column swaps. The encoder works
	// from the reduced matrix; the decoder from the original.
	out := newBitMatrix(rows, cols)
	for i := range rows {
		out.copyRowFrom(i, source, arrangement[i])
	}
	for _, s := range swaps {
		out.swapCols(s[0], s[1])
	}
	*m = *out
	return rank
}

// generatorMatrix derives the systematic generator G = [Cᵀ ; I] from the
// systematic parity-check matrix A, where Pn is the number of net message bits.
func (m *bitMatrix) generatorMatrix(capacity, Pn int) *bitMatrix {
	// Ports createGeneratorMatrix in ldpc.c.
	G := newBitMatrix(capacity, Pn)
	for c := range Pn { // identity block (bottom Pn rows)
		G.set(capacity-Pn+c, c)
	}
	for r := 0; r < capacity-Pn; r++ { // Cᵀ block (top rows)
		for c := range Pn {
			if m.get(r, capacity-Pn+c) {
				G.set(r, c)
			}
		}
	}
	return G
}

// SubBlockLimit is the working limit the reference uses to bound matrix sizes:
// a gross length splits into the fewest sub-blocks whose share stays below it.
const SubBlockLimit = 2700

// subBlockCount splits a gross length into encoding sub-blocks, each below
// SubBlockLimit.
func subBlockCount(Pg int) int {
	for i := 1; i < 10000; i++ {
		if Pg/i < SubBlockLimit {
			return i
		}
	}
	return 0
}

// EncodeLDPC applies systematic LDPC encoding to a message of bit-per-byte
// values, returning the gross (parity followed by message) codeword, also as
// bit-per-byte values. wc and wr are the column and row weights of the
// parity-check matrix. Large messages are split into sub-blocks, exactly as the
// reference encoder does.
func EncodeLDPC(data []byte, wc, wr int) []byte {
	return EncodeLDPCVariant(data, wc, wr, wire.ISO23634)
}

// EncodeLDPCVariant is EncodeLDPC under the selected wire-format variant.
func EncodeLDPCVariant(data []byte, wc, wr int, variant wire.Variant) []byte {
	// Ports encodeLDPC in ldpc.c.
	Pn := len(data)
	var Pg int // gross length
	if wr > 0 {
		Pg = ceilF32(float32(Pn*wr) / float32(wr-wc))
		Pg = wr * ceilF32(float32(Pg)/float32(wr)) // round up to a multiple of wr
	} else {
		Pg = Pn * 2
	}

	blocks := subBlockCount(Pg)
	var grossSub, netSub int
	if wr > 0 {
		grossSub = ((Pg / blocks) / wr) * wr
		netSub = grossSub * (wr - wc) / wr
	} else {
		grossSub = Pg
		netSub = Pn
	}
	iterations := Pg / grossSub
	blocks = iterations
	if netSub*blocks < Pn {
		iterations--
	}

	ecc := make([]byte, Pg)
	encodeBlocks(ecc, data, wc, wr, grossSub, netSub, iterations, variant)

	if iterations != blocks {
		// Encode the shorter trailing block separately.
		start := iterations * netSub
		base := iterations * grossSub
		grossSub = Pg - iterations*grossSub
		encodeOneBlock(ecc[base:], data[start:], wc, wr, grossSub, variant)
	}
	return ecc
}

// encodeBlocks encodes the first `iterations` equal-size sub-blocks in place.
func encodeBlocks(ecc, data []byte, wc, wr, grossSub, netSub, iterations int, variant wire.Variant) {
	G := generator(wc, wr, grossSub, variant)
	for it := range iterations {
		multiplyBlock(ecc[it*grossSub:], data[it*netSub:(it+1)*netSub], G, grossSub)
	}
}

// encodeOneBlock encodes a single sub-block of the given gross size, consuming
// all of msg as the message bits.
func encodeOneBlock(ecc, msg []byte, wc, wr, grossSub int, variant wire.Variant) {
	multiplyBlock(ecc, msg, generator(wc, wr, grossSub, variant), grossSub)
}

// multiplyBlock computes ecc[0:grossSub] = G · msg over GF(2), writing one gross
// codeword bit per row of G. The message is packed like G's rows, so each
// output bit is the parity of a row ANDed with it word by word.
func multiplyBlock(ecc, msg []byte, G *bitMatrix, grossSub int) {
	packed := make([]uint64, G.stride)
	for j, bit := range msg[:min(len(msg), G.cols)] {
		packed[j/64] |= uint64(bit&1) << (j % 64)
	}
	for i := range grossSub {
		parity := 0
		for k, word := range G.row(i) {
			parity ^= bits.OnesCount64(word & packed[k])
		}
		ecc[i] = byte(parity & 1)
	}
}

// --- Decoding ---

// DecodeLDPCHard decodes a gross LDPC codeword of bit-per-byte values using
// hard-decision decoding and returns the recovered net message. It handles
// sub-blocks the same way as encoding; data is not modified.
//
// A best-effort correction is attempted when a sub-block's syndrome fails; ok
// reports whether every sub-block satisfies its parity checks afterwards.
// When ok is false the message is known to be unreliable - the correction
// gave up, and parsing it can still succeed with a corrupted payload.
func DecodeLDPCHard(data []byte, wc, wr int) (dec []byte, ok bool) {
	return DecodeLDPCHardVariant(data, wc, wr, wire.ISO23634, true)
}

// MetadataRepair reports whether the hard decode of one metadata part may use
// the single-error repair. part counts a symbol's metadata parts from zero in
// reading order, gross is the part's codeword length, and metadataColors is the
// number of colours its modules are read in. A misread module changes every bit
// it carries at once, so the repair is withheld where one misread module can
// make it accept a wrong word, and on the ISO-family and current-C Part I, whose
// minimum distance of two is below the repair's own requirement.
func MetadataRepair(variant wire.Variant, secondary bool, part, gross, metadataColors int) bool {
	switch {
	case variant.UsesISO23634Base() || variant == wire.CurrentC:
		return part != 0
	case variant == wire.PreV2C:
		return part == 0
	case variant == wire.BSI && secondary:
		return part != 1 || gross != 10 || metadataColors < 8
	}
	return true
}

// HardBlockLayout is how one gross codeword splits for hard decoding: Blocks
// sub-blocks of GrossSub bits each, carrying NetSub message bits, correcting
// under the wc/wr the layout resolved.
//
// Uniform reports that every sub-block has the same length, so all of them
// share one parity-check matrix. A non-uniform layout rebuilds the matrix for
// its shorter trailing block, which a batched corrector cannot express.
type HardBlockLayout struct {
	Pg, Pn         int
	Blocks         int
	GrossSub       int
	NetSub         int
	WC, WR         int
	Uniform        bool
	trailingBlocks int
}

// TrailingGrossSub is the length of the trailing sub-block on a layout that did
// not divide evenly: the uniform length rounds down to a multiple of the row
// weight, and the last block absorbs everything the others left.
func (layout HardBlockLayout) TrailingGrossSub() int {
	if layout.Uniform {
		return layout.GrossSub
	}
	return layout.Pg - layout.trailingBlocks*layout.GrossSub
}

// metadataColumnWeight is ISO/IEC 23634 Annex C step 1: the metadata LDPC
// column weight is 2 for a metadata length shorter than 36 bits and 3 from 36
// up. No metadata part any supported format produces reaches 36 - ISO Part II
// is 19 net and the longest, BSI Part III, is 30 - so the boundary itself is
// unreachable. It is written the way the annex writes it so it cannot be read
// as the other rule.
func metadataColumnWeight(netLength int) int {
	if netLength >= 36 {
		return 3
	}
	return 2
}

// HardBlockSplit resolves the sub-block layout a gross codeword of the given
// bit length decodes under. It is the one place the split is derived, so a
// corrector that batches the blocks elsewhere cannot drift from the decoder.
func HardBlockSplit(length, wc, wr int) HardBlockLayout {
	layout := HardBlockLayout{WC: wc, WR: wr}
	if wr > 3 {
		layout.Pg = wr * (length / wr)
		layout.Pn = layout.Pg * (wr - wc) / wr
	} else {
		layout.Pg = length
		layout.Pn = length / 2
		layout.WC = metadataColumnWeight(layout.Pn)
	}
	if layout.Pg == 0 {
		return layout
	}
	blocks := subBlockCount(layout.Pg)
	if blocks == 0 {
		return layout
	}
	if wr > 3 {
		layout.GrossSub = ((layout.Pg / blocks) / wr) * wr
		layout.NetSub = layout.GrossSub * (wr - layout.WC) / wr
	} else {
		layout.GrossSub = layout.Pg
		layout.NetSub = layout.Pn
	}
	if layout.GrossSub == 0 {
		return layout
	}
	layout.Blocks = layout.Pg / layout.GrossSub
	layout.trailingBlocks = layout.Blocks
	if layout.NetSub*layout.Blocks < layout.Pn {
		layout.trailingBlocks--
	}
	layout.Uniform = layout.trailingBlocks == layout.Blocks
	return layout
}

// DecodeLDPCHardVariant is DecodeLDPCHard under the selected wire-format
// variant. repair permits the single-error repair of a sub-block bit-flipping
// gave up on; a metadata caller takes it from MetadataRepair.
func DecodeLDPCHardVariant(data []byte, wc, wr int, variant wire.Variant, repair bool) (dec []byte, ok bool) {
	// Ports decodeLDPChd in ldpc.c; the post-correction syndrome re-check and
	// the single-error repair are additions (the reference never verifies what
	// decodeMessage produced).
	length := len(data)

	layout := HardBlockSplit(length, wc, wr)
	Pg, Pn, wc := layout.Pg, layout.Pn, layout.WC
	decodedLen := Pn
	ok = true

	work := make([]byte, length)
	copy(work, data)

	grossSub, netSub := layout.GrossSub, layout.NetSub
	blocks := layout.Blocks
	iterations := layout.trailingBlocks
	if blocks == 0 {
		// Too few bits to fill one sub-block: there is nothing to correct and
		// no parity-check matrix to build for a zero-length block.
		return work[:decodedLen], ok
	}

	A, rank, idx := systematicParityCheckIndexedVariant(wc, wr, grossSub, variant)
	oldGrossSub, oldNetSub := grossSub, netSub

	for it := 0; it < blocks; it++ {
		if iterations != blocks && it == iterations {
			// Trailing block is shorter: rebuild its parity-check matrix.
			grossSub = Pg - iterations*grossSub
			netSub = grossSub * (wr - wc) / wr
			A, rank, idx = systematicParityCheckIndexedVariant(wc, wr, grossSub, variant)
		}
		start := it * oldGrossSub
		if !correctHard(work[start:start+grossSub], A, idx, rank, repair) {
			ok = false
		}
		// Compact the systematic message bits to the front of work.
		for loop := 0; loop < netSub; loop++ {
			work[it*oldNetSub+loop] = work[start+rank+loop]
		}
	}
	return work[:decodedLen], ok
}

// correctHard corrects one sub-block from its hard decisions alone and reports
// whether it ends as a codeword.
func correctHard(block []byte, A *bitMatrix, idx *ldpcIndex, rank int, repair bool) bool {
	const maxIter = 25
	if syndromeOK(block, A, len(block), rank, 0) {
		return true
	}
	received := slices.Clone(block)
	decodeMessage(block, idx, len(block), rank, maxIter, 0)
	return syndromeOK(block, A, len(block), rank, 0) ||
		repair && repairSingleError(block, received, idx, rank)
}

// syndromeOK reports whether the first rank parity checks of A are satisfied by
// the sub-block at data[startPos:startPos+length]. The sub-block is packed into
// words once so each parity row is popcount(AND) over A's packed rows instead
// of a bit-at-a-time walk; length always equals A.cols at the call sites, so
// the packed widths line up.
func syndromeOK(data []byte, A *bitMatrix, length, rank, startPos int) bool {
	return syndromeWeight(data, A, length, rank, startPos) == 0
}

// repairSingleError corrects a received sub-block that bit-flipping could not,
// when exactly one bit explains its syndrome: every failing check contains the
// bit and no passing check does. Bit-flipping is a heuristic and can give up on
// a word one flip away from a codeword. Whenever the code's minimum distance is
// at least three, a single error is the unique explanation; a syndrome two bits
// explain alike stays uncorrected. On
// success block is the received word with that bit flipped; otherwise block is
// left as bit-flipping left it. ldpc_hard.wgsl applies the same rule.
func repairSingleError(block, received []byte, idx *ldpcIndex, rank int) bool {
	failing := make([]bool, rank)
	failures := 0
	for r := range rank {
		ones := 0
		for _, c := range idx.rowCols[r] {
			ones += int(received[c] & 1)
		}
		if ones&1 == 1 {
			failing[r] = true
			failures++
		}
	}
	if failures == 0 {
		return false
	}
	found := -1
	for c := range received {
		hits := 0
		for _, r := range idx.colRows[c] {
			if int(r) >= rank {
				continue
			}
			if !failing[r] {
				hits = -1
				break
			}
			hits++
		}
		if hits != failures {
			continue
		}
		if found >= 0 {
			return false
		}
		found = c
	}
	if found < 0 {
		return false
	}
	copy(block, received)
	block[found] ^= 1
	return true
}

// syndromeWeight returns how many of the first rank parity checks are
// unsatisfied by one gross sub-block. It is read-only and uses the same packed
// parity walk as syndromeOK.
func syndromeWeight(data []byte, A *bitMatrix, length, rank, startPos int) int {
	packed := make([]uint64, (length+63)/64)
	for j, b := range data[startPos : startPos+length] {
		if b&1 == 1 {
			packed[j/64] |= 1 << (uint(j) % 64)
		}
	}
	unsatisfied := 0
	for i := range rank {
		ones := 0
		for k, w := range A.row(i) {
			ones += bits.OnesCount64(w & packed[k])
		}
		if ones&1 != 0 {
			unsatisfied++
		}
	}
	return unsatisfied
}

// LDPCSyndromeWeight measures a complete gross message codeword without
// correcting or mutating it. It returns the number of unsatisfied independent
// parity checks, the number checked, and whether the code parameters and
// gross length form a legal data codeword.
func LDPCSyndromeWeight(data []byte, wc, wr int) (unsatisfied, checks int, valid bool) {
	if len(data) == 0 || wc < spec.MinColWeight || wc >= wr || wr > spec.MaxRowWeight || len(data)%wr != 0 {
		return 0, 0, false
	}
	pg := len(data)
	blocks := subBlockCount(pg)
	if blocks <= 0 {
		return 0, 0, false
	}
	grossSub := ((pg / blocks) / wr) * wr
	if grossSub <= 0 {
		return 0, 0, false
	}
	netSub := grossSub * (wr - wc) / wr
	pn := pg * (wr - wc) / wr
	iterations := pg / grossSub
	blocks = iterations
	if netSub*blocks < pn {
		iterations--
	}
	A, rank, _ := systematicParityCheckIndexed(wc, wr, grossSub)
	oldGrossSub := grossSub
	for block := 0; block < blocks; block++ {
		if iterations != blocks && block == iterations {
			grossSub = pg - iterations*grossSub
			A, rank, _ = systematicParityCheckIndexed(wc, wr, grossSub)
		}
		start := block * oldGrossSub
		unsatisfied += syndromeWeight(data, A, grossSub, rank, start)
		checks += rank
	}
	return unsatisfied, checks, true
}

// decodeMessage performs iterative hard-decision bit-flipping correction on the
// sub-block at data[startPos:startPos+length], using the first `height` rows of
// the parity-check matrix, given as its edge adjacency. The reference probes
// every (row, column) bit; walking the set-bit lists computes the same syndrome
// parities and implication counts.
//
// NOTE: for length < 36 the reference breaks ties between equally-likely error
// positions with C rand() (non-deterministic); we deterministically pick the
// first candidate. This affects only the correction of actual errors in very
// short codewords; error-free decoding is identical.
func decodeMessage(data []byte, idx *ldpcIndex, length, height, maxIter, startPos int) {
	// Ports decodeMessage in ldpc.c.
	maxVal := make([]int, length)
	used := make([]bool, length) // bits flipped by the previous iteration
	var prevIndex []int

	for range maxIter {
		for j := range height {
			ones := 0
			for _, i := range idx.rowCols[j] {
				ones += int(data[startPos+int(i)] & 1)
			}
			if ones%2 == 1 { // unsatisfied check: implicate its bits
				for _, k := range idx.rowCols[j] {
					maxVal[k]++
				}
			}
		}

		// Collect the most-implicated bit positions not already flipped.
		best := 0
		var candidates []int
		for j := range length {
			if maxVal[j] >= best && !used[j] {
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
		for _, j := range prevIndex {
			used[j] = false
		}
		prevIndex = prevIndex[:0]
		if length < 36 {
			j := candidates[0] // deterministic tie-break (see note)
			prevIndex = append(prevIndex, j)
			used[j] = true
			data[startPos+j] ^= 1
		} else {
			for _, j := range candidates {
				prevIndex = append(prevIndex, j)
				used[j] = true
				data[startPos+j] ^= 1
			}
		}
	}
}
