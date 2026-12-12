//go:build !js

package detect

import (
	"encoding/binary"
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/ecc"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// gpuLDPCPlan is one correction request: the parity rows of the code, and the
// shape of the sub-blocks the codeword splits into.
//
// rows is the flattened parity-check matrix, rowDegree columns per row. It
// depends only on the code parameters and never on the image, so a caller that
// decodes many symbols under one code uploads it once.
type gpuLDPCPlan struct {
	rows      []uint32
	rowDegree int
	length    int
	height    int
	rank      int
	net       int
	blocks    int

	// tail describes the trailing block when the codeword does not divide into
	// equal sub-blocks, which is the ordinary case: the uniform length is
	// rounded down to a multiple of the row weight and the last block absorbs
	// the remainder under a parity-check matrix built for its own length. A
	// zero tailLength means the split came out even.
	tailRows      []uint32
	tailRowDegree int
	tailLength    int
	tailHeight    int
	tailRank      int
	tailNet       int

	noRepair bool
}

func (plan gpuLDPCPlan) valid() bool {
	if plan.rowDegree <= 0 || plan.length <= 0 || plan.length > gpuLDPCMaxSub ||
		plan.height <= 0 || plan.rank < 0 || plan.rank > plan.length ||
		plan.net <= 0 || plan.net > plan.length ||
		plan.blocks <= 0 || plan.blocks > gpuLDPCMaxBlocks ||
		len(plan.rows) > gpuLDPCRowWords ||
		len(plan.rows) < plan.height*plan.rowDegree {
		return false
	}
	if plan.tailLength == 0 {
		return true
	}
	return plan.tailRowDegree > 0 && plan.tailLength <= gpuLDPCMaxSub &&
		plan.tailHeight > 0 && plan.tailRank >= 0 && plan.tailRank <= plan.tailLength &&
		plan.tailNet > 0 && plan.tailNet <= plan.tailLength &&
		len(plan.tailRows) <= gpuLDPCRowWords &&
		len(plan.tailRows) >= plan.tailHeight*plan.tailRowDegree
}

// netWords is how many message-bit words the correction writes. Every block
// starts at its own multiple of the uniform net length, and a longer trailing
// block runs past that stride.
func (plan gpuLDPCPlan) netWords() int {
	last := plan.net
	if plan.tailLength != 0 {
		last = plan.tailNet
	}
	return (plan.blocks-1)*plan.net + last
}

func gpuLDPCParams(plan gpuLDPCPlan) [gpuLDPCParamWords * 4]byte {
	var params [gpuLDPCParamWords * 4]byte
	put := func(index, value int) {
		binary.LittleEndian.PutUint32(params[index*4:], uint32(value))
	}
	put(gpuLDPCParamLength, plan.length)
	put(gpuLDPCParamHeight, plan.height)
	put(gpuLDPCParamRank, plan.rank)
	put(gpuLDPCParamNet, plan.net)
	put(gpuLDPCParamBlocks, plan.blocks)
	put(gpuLDPCParamRowDegree, plan.rowDegree)
	if plan.noRepair {
		put(gpuLDPCParamNoRepair, 1)
	}
	// An even split has no trailing block, which the kernel reads as a block
	// index no workgroup can hold.
	put(gpuLDPCParamTailBlock, plan.blocks)
	if plan.tailLength != 0 {
		put(gpuLDPCParamTailBlock, plan.blocks-1)
		put(gpuLDPCParamTailLength, plan.tailLength)
		put(gpuLDPCParamTailHeight, plan.tailHeight)
		put(gpuLDPCParamTailRank, plan.tailRank)
		put(gpuLDPCParamTailNet, plan.tailNet)
		put(gpuLDPCParamTailRowDegree, plan.tailRowDegree)
		put(gpuLDPCParamTailRowBase, gpuLDPCRowWords)
	}
	return params
}

// CorrectLDPCHard runs hard-decision correction over every sub-block of a
// codeword, one bit per byte, under the parity rows the plan carries. ok is
// false when any block's syndrome is still unsatisfied.
func (resident *gpuResidentBinarizer) CorrectLDPCHard(
	plan gpuLDPCPlan,
	codeword []byte,
) (dec []byte, ok bool, err error) {
	if !plan.valid() || len(codeword) < plan.blocks*plan.length {
		return nil, false, fmt.Errorf("GPU LDPC plan is out of range")
	}
	recorder, err := resident.device.NewRecorder()
	if err != nil {
		return nil, false, err
	}
	defer recorder.Close()
	words := func(values []uint32) []byte {
		out := make([]byte, len(values)*4)
		for at, value := range values {
			binary.LittleEndian.PutUint32(out[at*4:], value)
		}
		return out
	}
	bits := make([]uint32, plan.blocks*plan.length)
	for at := range bits {
		bits[at] = uint32(codeword[at])
	}
	params := gpuLDPCParams(plan)
	for _, upload := range []struct {
		buffer *vulki.Buffer
		offset uint64
		data   []byte
	}{
		{resident.ldpcRows, 0, words(plan.rows)},
		{resident.ldpcRows, gpuLDPCRowWords * 4, words(plan.tailRows)},
		{resident.ldpcBits, 0, words(bits)},
		{resident.ldpcParams, 0, params[:]},
	} {
		if len(upload.data) == 0 {
			continue
		}
		if err := recordGPUUpdate(
			recorder, "upload.ldpc_stage", upload.buffer, upload.offset, upload.data,
		); err != nil {
			return nil, false, err
		}
	}
	if err := recorder.Barrier(resident.ldpcRows, resident.ldpcBits, resident.ldpcParams); err != nil {
		return nil, false, err
	}
	if err := resident.clearLDPCEvidence(recorder); err != nil {
		return nil, false, err
	}
	if err := recorder.Dispatch(
		resident.ldpcKernel, resident.ldpcBindings,
		vulki.Workgroups{X: uint32(plan.blocks), Y: 1, Z: 1},
	); err != nil {
		return nil, false, err
	}
	if err := recorder.Barrier(resident.ldpcNet); err != nil {
		return nil, false, err
	}
	out := make([]byte, (plan.blocks+plan.netWords())*4)
	if err := recorder.Download(resident.ldpcNet, 0, out); err != nil {
		return nil, false, err
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, false, err
	}
	// The uploaded rows replaced whatever the resident matrix cache names.
	resident.ldpcMatrixCacheDirty = true
	ok = true
	for block := range plan.blocks {
		ok = ok && binary.LittleEndian.Uint32(out[block*4:]) == 0
	}
	dec = make([]byte, plan.netWords())
	for at := range dec {
		dec[at] = byte(binary.LittleEndian.Uint32(out[(plan.blocks+at)*4:]) & 1)
	}
	return dec, ok, nil
}

// gpuMetadataLDPCPlan builds the correction plan for one metadata part.
//
// The metadata codes take HardBlockSplit's short-code branch, which discards the
// caller's wc: it sets WC to 2 below a net length of 36, and the host
// decoder builds its parity-check matrix from that rebound value. A plan built
// from the wc the caller passed solves a different system and returns a
// plausible wrong answer with no error to distinguish it.
func gpuMetadataLDPCPlan(length, wc int, variant wire.Variant) (gpuLDPCPlan, error) {
	split := ecc.HardBlockSplit(length, wc, 0)
	rows, ok := ecc.ParityRows(split.WC, 0, split.GrossSub, variant)
	if !ok {
		return gpuLDPCPlan{}, fmt.Errorf(
			"no metadata parity rows for wc=%d gross=%d", split.WC, split.GrossSub)
	}
	plan := gpuLDPCPlan{
		rows:      rows.Rows,
		rowDegree: rows.Degree,
		length:    split.GrossSub,
		height:    rows.Height,
		rank:      rows.Rank,
		net:       split.NetSub,
		blocks:    split.Blocks,
	}
	if !plan.valid() {
		return gpuLDPCPlan{}, fmt.Errorf("metadata correction plan is out of range")
	}
	return plan, nil
}

// gpuMetadataPartIPlan is the Part I correction plan. Its wc is the one
// DecodePrimaryMetadataPartI passes, which the split then rebinds.
func gpuMetadataPartIPlan(variant wire.Variant) (gpuLDPCPlan, error) {
	wc := 3
	if spec.PrimaryMetadataPart1Length > 36 {
		wc = 4
	}
	return gpuMetadataLDPCPlan(spec.PrimaryMetadataPart1Length, wc, variant)
}

// gpuMetadataPartIIPlan is the Part II correction plan. Its wc is the one
// DecodePrimaryMetadataPartII passes, which the split then rebinds.
func gpuMetadataPartIIPlan(variant wire.Variant) (gpuLDPCPlan, error) {
	wc := 3
	if spec.PrimaryMetadataPart2Length > 36 {
		wc = 4
	}
	return gpuMetadataLDPCPlan(spec.PrimaryMetadataPart2Length, wc, variant)
}

type gpuLDPCSoftPlan struct {
	edges     int
	tailEdges int
}

func gpuLDPCSoftPlanOf(plan gpuLDPCPlan) (gpuLDPCSoftPlan, error) {
	edges, err := gpuLDPCSoftEdgesOf(
		plan.rows, plan.rowDegree, plan.height, plan.length,
	)
	if err != nil {
		return gpuLDPCSoftPlan{}, err
	}
	soft := gpuLDPCSoftPlan{edges: edges}
	if plan.tailLength != 0 {
		soft.tailEdges, err = gpuLDPCSoftEdgesOf(
			plan.tailRows, plan.tailRowDegree, plan.tailHeight, plan.tailLength,
		)
		if err != nil {
			return gpuLDPCSoftPlan{}, err
		}
	}
	messages := (plan.blocks - 1) * edges
	if plan.tailLength != 0 {
		messages += soft.tailEdges
	} else {
		messages += edges
	}
	if messages > gpuLDPCSoftMessageWords {
		return gpuLDPCSoftPlan{}, fmt.Errorf("GPU soft LDPC messages exceed resident storage")
	}
	return soft, nil
}

func gpuLDPCSoftEdgesOf(rows []uint32, degree, height, length int) (int, error) {
	edges := degree * height
	if degree <= 0 || height <= 0 || length <= 0 || length > gpuLDPCMaxSub ||
		height > length || edges > len(rows) || edges > gpuLDPCSoftMaxEdges {
		return 0, fmt.Errorf("GPU soft LDPC graph shape is out of range")
	}
	columnCounts := make([]uint8, length)
	for _, column := range rows[:edges] {
		if column == ecc.ParityRowPad || column >= uint32(length) {
			return 0, fmt.Errorf("GPU soft LDPC graph is not compact")
		}
		columnCounts[column]++
		if columnCounts[column] > gpuLDPCSoftMaxColumnDegree {
			return 0, fmt.Errorf("GPU soft LDPC column degree exceeds %d", gpuLDPCSoftMaxColumnDegree)
		}
	}
	return edges, nil
}
