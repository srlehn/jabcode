//go:build !js

package detect

import (
	_ "embed"
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/ldpccatalog"
)

//go:embed shaders/ldpc_hard.wgsl
var ldpcHardWGSL string

//go:embed shaders/ldpc_soft.wgsl
var ldpcSoftWGSL string

//go:embed shaders/ldpc_soft_graph.wgsl
var ldpcSoftGraphWGSL string

//go:embed shaders/ldpc_soft_prepare.wgsl
var ldpcSoftPrepareWGSL string

//go:embed shaders/ldpc_matrix.wgsl
var ldpcMatrixWGSL string

// Parameter word indices, matching ldpc_hard.wgsl.
const (
	gpuLDPCParamLength        = 0
	gpuLDPCParamHeight        = 1
	gpuLDPCParamRank          = 2
	gpuLDPCParamNet           = 3
	gpuLDPCParamBlocks        = 4
	gpuLDPCParamRowDegree     = 5
	gpuLDPCParamTailBlock     = 6
	gpuLDPCParamTailLength    = 7
	gpuLDPCParamTailHeight    = 8
	gpuLDPCParamTailRank      = 9
	gpuLDPCParamTailNet       = 10
	gpuLDPCParamTailRowDegree = 11
	gpuLDPCParamTailRowBase   = 12
	gpuLDPCParamAdmission     = 13
	gpuLDPCParamRowBase       = 14
	// Nonzero withholds the single-error repair, as ecc.DecodeLDPCHardVariant's
	// repair argument does on the host. Zero is the payload's setting, so a
	// writer that clears the block permits it.
	gpuLDPCParamNoRepair = 15
	gpuLDPCParamWords    = 16
)

// gpuLDPCRowWords is where the trailing block's parity rows start in the shared
// rows buffer. Each set needs at most one row per bit of its block, and a row
// holds the code's row weight.
const gpuLDPCRowWords = gpuLDPCMaxSub * ldpccatalog.MaxRowWeight

// The matrix workspace, matching ldpc_matrix.wgsl: the sparse Gallager source,
// the arrangement, the processed-column bits, the dependent rows, the swap
// pairs, the per-row fill counters and the permutation. There is no dense copy
// of the matrix, because the transcript removed the elimination that needed one.
const (
	gpuLDPCMatrixMaxStride    = (gpuLDPCMaxSub + 31) / 32
	gpuLDPCMatrixSourceWords  = gpuLDPCRowWords
	gpuLDPCMatrixScratchWords = gpuLDPCMatrixSourceWords +
		gpuLDPCMaxSub + gpuLDPCMatrixMaxStride + gpuLDPCMaxSub +
		2*gpuLDPCMaxSub + gpuLDPCMaxSub + gpuLDPCMaxSub
	gpuLDPCMatrixCacheWords = 2 * 8
)

// gpuLDPCMatrixSource is the matrix builder compiled for one slot. The selector
// is prepended rather than uploaded because it decides which control words the
// build reads and which branches compile away entirely.
func gpuLDPCMatrixSource(slot uint32) string {
	return fmt.Sprintf("const MATRIX_SLOT: u32 = %du;\n", slot) + ldpcMatrixWGSL
}

// gpuLDPCMaxSub bounds one gross sub-block, the trailing one included, and is
// the catalog's key space.
const gpuLDPCMaxSub = ldpccatalog.MaxCapacity

// gpuLDPCMaxBlocks bounds how many sub-blocks one correction may hold: the
// split of the longest codeword.
const gpuLDPCMaxBlocks = ldpccatalog.MaxSubBlocks

// The correction buffer keeps compact message bits at its front and a fixed
// evidence tail beyond every legal message location. Hard and soft workgroups
// reduce into these atomics without another result buffer or host crossing.
const (
	gpuLDPCEvidenceInitial = iota
	gpuLDPCEvidenceHardResidual
	gpuLDPCEvidenceCorrections
	gpuLDPCEvidenceSoftUsed
	gpuLDPCEvidenceSoftResidual
	gpuLDPCEvidenceSoftIterations
	gpuLDPCEvidenceWords

	gpuLDPCEvidenceBase = gpuLDPCMaxBlocks + gpuLDPCMaxBlocks*gpuLDPCMaxSub
)

// gpuLDPCRetainedBytes is what the corrector holds on the device: the parity
// rows, the codeword, its output, the parameter block, and the sparse
// soft-retry state that is used only after a hard syndrome failure.
const gpuLDPCRetainedBytes = 2*gpuLDPCRowWords*4 +
	gpuLDPCMaxBlocks*gpuLDPCMaxSub*4 +
	(gpuLDPCEvidenceBase+gpuLDPCEvidenceWords)*4 +
	gpuLDPCParamWords*4 + gpuLDPCMatrixScratchWords*4 +
	gpuLDPCMatrixCacheWords*4 + gpuLDPCSoftRetainedBytes

// initializeLDPC allocates the correction buffers and compiles the kernel with
// the rest of the resident stage set, so the compile lands in warm-up rather
// than on the decode call.
func (resident *gpuResidentBinarizer) initializeLDPC() error {
	var err error
	resident.ldpcParams, err = resident.device.NewBuffer(gpuLDPCParamWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC parameters: %w", err)
	}
	resident.ldpcBits, err = resident.device.NewBuffer(gpuLDPCMaxBlocks * gpuLDPCMaxSub * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC codeword: %w", err)
	}
	resident.ldpcNet, err = resident.device.NewBuffer(
		(gpuLDPCEvidenceBase + gpuLDPCEvidenceWords) * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC output: %w", err)
	}
	resident.ldpcRows, err = resident.device.NewBuffer(2 * gpuLDPCRowWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC parity rows: %w", err)
	}
	resident.ldpcReliability, err = resident.device.NewBuffer(gpuLDPCMaxBlocks * gpuLDPCMaxSub * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC reliability: %w", err)
	}
	resident.ldpcSoftGraph, err = resident.device.NewBuffer(gpuLDPCSoftColumnBufferWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU soft LDPC graph: %w", err)
	}
	resident.ldpcMessages, err = resident.device.NewBuffer(gpuLDPCSoftMessageWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU soft LDPC messages: %w", err)
	}
	resident.ldpcSoftIndirect, err = resident.device.NewBuffer(gpuLDPCSoftIndirectWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU soft LDPC indirect dispatches: %w", err)
	}
	resident.ldpcKernel, err = resident.kernels.ldpcHard()
	if err != nil {
		return err
	}
	resident.ldpcSoftKernel, err = resident.kernels.ldpcSoft()
	if err != nil {
		return err
	}
	resident.ldpcSoftGraphKernel, err = resident.kernels.ldpcSoftGraph()
	if err != nil {
		return err
	}
	resident.ldpcSoftPrepareKernel, err = resident.kernels.ldpcSoftPrepare()
	if err != nil {
		return err
	}
	resident.ldpcBindings, err = resident.ldpcKernel.NewBindings(
		vulki.BindBuffer(0, resident.ldpcRows),
		vulki.BindBuffer(1, resident.ldpcBits),
		vulki.BindBuffer(2, resident.ldpcParams),
		vulki.BindBuffer(3, resident.ldpcNet),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU LDPC correction: %w", err)
	}
	resident.ldpcSoftBindings, err = resident.ldpcSoftKernel.NewBindings(
		vulki.BindBuffer(0, resident.ldpcRows),
		vulki.BindBuffer(1, resident.ldpcSoftGraph),
		vulki.BindBuffer(2, resident.ldpcBits),
		vulki.BindBuffer(3, resident.ldpcReliability),
		vulki.BindBuffer(4, resident.ldpcParams),
		vulki.BindBuffer(5, resident.ldpcMessages),
		vulki.BindBuffer(6, resident.ldpcNet),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU soft LDPC correction: %w", err)
	}
	resident.ldpcSoftGraphBindings, err = resident.ldpcSoftGraphKernel.NewBindings(
		vulki.BindBuffer(0, resident.ldpcRows),
		vulki.BindBuffer(1, resident.ldpcParams),
		vulki.BindBuffer(2, resident.ldpcNet),
		vulki.BindBuffer(3, resident.ldpcSoftGraph),
	)
	if err != nil {
		return fmt.Errorf("jabcode: bind resident GPU soft LDPC graph: %w", err)
	}
	return nil
}

// initializeLDPCMatrix gives the payload route one packed elimination
// workspace shared by its regular and optional trailing matrices. The two
// fixed pipelines select those slots without a per-frame selector upload.
func (resident *gpuResidentBinarizer) initializeLDPCMatrix() error {
	var err error
	resident.ldpcMatrixScratch, err = resident.device.NewBuffer(gpuLDPCMatrixScratchWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC matrix workspace: %w", err)
	}
	resident.ldpcMatrixCache, err = resident.device.NewBuffer(gpuLDPCMatrixCacheWords * 4)
	if err != nil {
		return fmt.Errorf("jabcode: allocate resident GPU LDPC matrix cache: %w", err)
	}
	// The catalog belongs to the device, not to this context: it is read-only
	// and identical for every route, so binding the shared buffer is what keeps
	// one upload from becoming one per pyramid level per image.
	resident.ldpcCatalog, err = resident.kernels.ldpcCatalog()
	if err != nil {
		return err
	}
	for _, built := range []struct {
		slot   uint32
		kernel **vulki.Kernel
		set    **vulki.BindingSet
		what   string
	}{
		{0, &resident.ldpcMatrixKernel, &resident.ldpcMatrixBindings, "LDPC matrix"},
		{1, &resident.ldpcTailMatrixKernel, &resident.ldpcTailMatrixBindings, "trailing LDPC matrix"},
	} {
		kernel, err := resident.kernels.ldpcMatrix(built.slot)
		if err != nil {
			return err
		}
		bound, err := kernel.NewBindings(
			vulki.BindBuffer(0, resident.payloadParams),
			vulki.BindBuffer(1, resident.ldpcParams),
			vulki.BindBuffer(2, resident.ldpcRows),
			vulki.BindBuffer(3, resident.ldpcMatrixScratch),
			vulki.BindBuffer(4, resident.ldpcMatrixCache),
			vulki.BindBuffer(5, resident.ldpcCatalog),
		)
		if err != nil {
			return fmt.Errorf("jabcode: bind resident GPU %s: %w", built.what, err)
		}
		*built.kernel = kernel
		*built.set = bound
	}
	resident.ldpcMatrixCacheDirty = true
	return nil
}

// recordGPULDPCMatrix records one matrix build for a slot: a single dispatch and
// a single barrier.
//
// The command count matters as much as the work does. A speculative payload slot
// records both builders whether or not its shape turns out to be active, so an
// inactive shape used to pay for the whole recorded elimination in dispatch and
// barrier commands even with every indirect grid zeroed.
func recordGPULDPCMatrix(
	recorder *vulki.Recorder,
	resident *gpuResidentBinarizer,
	build *vulki.Kernel,
	bindings *vulki.BindingSet,
	active *vulki.Buffer,
	what string,
) error {
	if err := recordGPUOneWorkgroup(recorder, build, bindings, active); err != nil {
		return fmt.Errorf("jabcode: dispatch GPU %s: %w", what, err)
	}
	if err := recorder.Barrier(
		resident.ldpcRows, resident.ldpcParams,
		resident.ldpcMatrixScratch, resident.ldpcMatrixCache,
	); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU %s: %w", what, err)
	}
	return nil
}

func (resident *gpuResidentBinarizer) clearLDPCEvidence(recorder *vulki.Recorder) error {
	if err := recorder.Fill(
		resident.ldpcNet,
		uint64(gpuLDPCEvidenceBase*4),
		uint64(gpuLDPCEvidenceWords*4),
		0,
	); err != nil {
		return fmt.Errorf("jabcode: clear GPU LDPC evidence: %w", err)
	}
	if err := recorder.Barrier(resident.ldpcNet); err != nil {
		return fmt.Errorf("jabcode: synchronize GPU LDPC evidence: %w", err)
	}
	return nil
}
